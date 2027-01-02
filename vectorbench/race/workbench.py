"""Bounded paired evaluation for the local release workbench."""

import hashlib
import json
import random
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from .cli import json_text, render
from .data import parse, text, unique_keys
from .diff import diff_reports
from .diff_html import render_diff
from .engine import Config, evaluate


MAX_BODY = 16 * 1024 * 1024
MAX_DOCUMENTS = 4096
MAX_TEXT_DOCUMENTS = 1024
MAX_QUERIES = 128
MAX_DIMENSIONS = 1536
MAX_WORK = 500_000_000
MODEL_ID = "minilm"
ARTIFACTS = {
    "baseline.html": "Baseline routing inspector",
    "candidate.html": "Candidate routing inspector",
    "diff.html": "Offline release diff",
    "baseline-report.json": "Baseline report JSON",
    "candidate-report.json": "Candidate report JSON",
    "baseline-recipe.json": "Baseline native recipe",
    "candidate-recipe.json": "Candidate native recipe",
    "release-recipe.json": "Paired release recipe",
    "diff.json": "Diff JSON",
}


def _object(value, allowed, required=()):
    if not isinstance(value, dict) or not value.keys() <= allowed or not set(required) <= value.keys():
        raise ValueError("missing or unknown request fields")
    return value


def _integer(value, low, high, field):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{field} must be an integer from {low} through {high}")
    return value


def _strings(value, size, field):
    if not isinstance(value, list) or len(value) > size:
        raise ValueError(f"{field} must be a list of at most {size} IDs")
    for item in value:
        _name(item, field)
    if len(set(value)) != len(value):
        raise ValueError(f"{field} contains duplicate IDs")
    return value


def _name(value, field):
    result = text(value, field)
    if len(result) > 240:
        raise ValueError(f"{field} exceeds 240 characters")
    return result


def configuration(raw):
    raw = _object(raw, {"metric", "k", "lists", "probes", "repeats", "base_probes",
                        "candidate_probes", "min_mean", "min_worst", "max_relative_mean_drop",
                        "critical"})
    lists = _integer(raw.get("lists", 4), 1, 64, "lists")
    probes = raw.get("probes", sorted({1, min(2, lists), lists}))
    if not isinstance(probes, list) or not 1 <= len(probes) <= 8:
        raise ValueError("provide 1 through 8 measured probe counts")
    for probe in probes:
        _integer(probe, 1, lists, "probe")
    cfg = Config(metric=raw.get("metric", "cosine"), k=_integer(raw.get("k", 3), 1, 32, "k"),
                 lists=lists, probes=tuple(probes),
                 repeats=_integer(raw.get("repeats", 5), 1, 31, "repeats"),
                 trace_limit=40, memory_mib=96)
    cfg.validate(MAX_DOCUMENTS)
    policy = {}
    for field in ("base_probes", "candidate_probes"):
        probe = _integer(raw.get(field, probes[0]), 1, lists, field)
        if probe not in probes:
            raise ValueError("selected probe counts must occur in the sweep")
        policy[field] = probe
    for field in ("min_mean", "min_worst", "max_relative_mean_drop"):
        value = raw.get(field)
        if value is not None:
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{field} must be from 0 through 1")
            policy[field] = value
    policy["critical"] = _strings(raw.get("critical", []), MAX_QUERIES, "critical")
    return cfg, policy


def prepare(body, models):
    _object(body, {"mode", "config", "qrels", "baseline", "candidate", "documents", "queries", "model"},
            ("mode", "config"))
    mode = body["mode"]
    common = {"mode", "config", "qrels"}
    if mode == "vectors":
        _object(body, common | {"baseline", "candidate"}, ("baseline", "candidate"))
        for side in ("baseline", "candidate"):
            _object(body[side], {"documents", "queries"}, ("documents", "queries"))
            _require_files(body[side])
    elif mode == "text":
        _object(body, common | {"documents", "queries", "model"}, ("documents", "queries", "model"))
        if body["model"] != MODEL_ID or MODEL_ID not in models:
            raise ValueError("select a registered local encoder")
        _require_files(body)
    elif mode == "demo":
        _object(body, common)
    else:
        raise ValueError("choose vectors, text, or demo")
    if "qrels" in body:
        qrels = body["qrels"]
        if not isinstance(qrels, dict) or not 1 <= len(qrels) <= MAX_QUERIES:
            raise ValueError("qrels must map query IDs to relevant document IDs")
        for key, items in qrels.items():
            _name(key, "query ID")
            _strings(items, MAX_QUERIES, "qrels")
    return configuration(body["config"])


def _require_files(body):
    for field in ("documents", "queries"):
        value = body[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must contain JSONL")


def _lines(value, limit):
    rows = []
    for index, line in enumerate(value.split("\n"), 1):
        if not line.strip():
            continue
        if len(line) > 96_000 or len(rows) >= limit:
            raise ValueError("input exceeds the JSONL row or row-count limit")
        rows.append((index, line))
    if not rows:
        raise ValueError("provide nonempty JSONL")
    return rows


def _text_rows(value, query):
    rows, seen = [], set()
    allowed = {"id", "label", "text"} | ({"split", "expected"} if query else set())
    for index, line in _lines(value, MAX_QUERIES if query else MAX_TEXT_DOCUMENTS):
        try:
            row = _object(json.loads(line, object_pairs_hook=unique_keys), allowed, ("id", "text"))
            key = _name(row["id"], "id")
            content = row["text"]
            if (not isinstance(content, str) or not content.strip() or len(content) > 4096
                    or any(not (c.isprintable() or c in "\t\r\n") for c in content)):
                raise ValueError("text must have 1 through 4,096 characters")
            if key in seen:
                raise ValueError("duplicate ID")
            seen.add(key)
            record = {"id": key, "label": _name(row.get("label", key), "label"), "text": content}
            if query:
                split = row.get("split", "test")
                if split not in ("tune", "test"):
                    raise ValueError("split must be tune or test")
                record["split"] = split
                if "expected" in row:
                    expected = _strings(row["expected"], MAX_QUERIES, "expected")
                    if not expected:
                        raise ValueError("omit expected when there are no judgments")
                    record["expected"] = sorted(expected)
            rows.append(record)
        except (ValueError, RecursionError, UnicodeError) as exc:
            raise ValueError(f"{'queries' if query else 'documents'} line {index}: invalid text row") from exc
    return sorted(rows, key=lambda row: row["id"])


def _load_vectors(payload, metric, side):
    output = []
    for key, is_query, limit in (("documents", False, MAX_DOCUMENTS), ("queries", True, MAX_QUERIES)):
        rows = []
        seen = set()
        for index, line in _lines(payload[key], limit):
            try:
                row = parse(line.encode("utf8"), is_query, metric)
                for field in (row.key, row.label, row.model or "unspecified", *row.expected):
                    _name(field, "row metadata")
                if len(row.expected) > MAX_QUERIES or len(row.vector) > MAX_DIMENSIONS:
                    raise ValueError("row exceeds workload limits")
                if row.key in seen:
                    raise ValueError("duplicate ID")
                seen.add(row.key)
                if rows and (len(rows[0].vector) != len(row.vector) or rows[0].model != row.model):
                    raise ValueError("dimension or model differs within input")
                rows.append(row)
            except (ValueError, OverflowError, UnicodeError, RecursionError, TypeError) as exc:
                raise ValueError(f"{side} {key} line {index}: invalid vector row") from exc
        output.append(rows)
    docs, queries = output
    if len(docs[0].vector) != len(queries[0].vector) or docs[0].model != queries[0].model:
        raise ValueError(f"{side} document and query model and dimensions must match")
    return docs, queries


def _budget(cfg, documents, queries, dimensions):
    cfg.validate(documents)
    work = documents * dimensions * (cfg.lists * cfg.iterations + queries *
                                      (1 + len(cfg.probes)) * (cfg.repeats + 2))
    if work > MAX_WORK:
        raise ValueError("estimated native work exceeds the local limit; reduce rows, lists, or repeats")


def lexical(texts):
    """A fixed, corpus-independent hashed word-count baseline."""
    vectors = []
    for content in texts:
        words = re.findall(r"\w+", content.casefold()) or [content.strip()]
        vector = [0] * 128
        for word in words:
            bucket = int.from_bytes(hashlib.sha256(word.encode()).digest()[:2], "little") % 128
            vector[bucket] += 1
        vectors.append(vector)
    return vectors


def _records(rows, embeddings, model):
    return "\n".join(json_text({**{k: v for k, v in row.items() if k != "text"},
                               "model": model, "vector": list(map(float, vector))})
                     for row, vector in zip(rows, embeddings, strict=True)) + "\n"


def _demo():
    rng = random.Random(71)
    docs = [{"id": f"d{i:02}", "label": f"Synthetic item {i + 1}"} for i in range(48)]
    queries = [{"id": f"q{i:02}", "label": f"Find item {i * 4 + 1}", "split": "tune" if i < 3 else "test",
                "expected": [docs[i * 4]["id"]]} for i in range(12)]
    data = []
    for side, noise in (("baseline", .38), ("candidate", .15)):
        vectors = [[rng.uniform(-1, 1) for _ in range(24)] for _ in docs]
        queries_vectors = [[v + rng.uniform(-noise, noise) for v in vectors[i * 4]] for i in range(12)]
        data.append({"documents": _records(docs, vectors, f"synthetic-{side}"),
                     "queries": _records(queries, queries_vectors, f"synthetic-{side}")})
    return data


def _pair_inputs(body, models, cfg, stage):
    mode = body["mode"]
    if mode == "vectors":
        note = "Document IDs, labels, and query metadata are checked. Source text identity is unverified."
        return (body["baseline"], body["candidate"]), {"verified": False, "note": note}
    if mode == "demo":
        return _demo(), {"verified": False, "note": "Synthetic paired vectors with generated judgments."}

    documents = _text_rows(body["documents"], False)
    queries = _text_rows(body["queries"], True)
    _budget(cfg, len(documents), len(queries), 384)
    train = {q["text"] for q in queries if q["split"] == "tune"}
    held_out = {q["text"] for q in queries if q["split"] == "test"}
    if not held_out or train & held_out:
        raise ValueError("provide held-out queries and avoid duplicate text across splits")
    stage("Encoding shared text with local MiniLM")
    rows = documents + queries
    texts = [row["text"] for row in rows]
    neural, truncated = models[MODEL_ID].encode(texts)
    hashed = lexical(texts)
    sizes = len(documents)
    from .minilm import FILES, MODEL
    payloads = tuple({"documents": _records(documents, array[:sizes], model),
                      "queries": _records(queries, array[sizes:], model)}
                     for array, model in ((hashed, "vectorrace-hashed-bow-128-v1"), (neural, MODEL)))
    digest = hashlib.sha256(json_text([documents, queries]).encode()).hexdigest()
    return payloads, {"verified": True, "note": "Both encoders used the same captured document and query text.",
                      "sha256": digest, "model_assets": FILES, "neural_truncated_rows": truncated}


def _metadata(rows):
    docs, queries = rows
    return ({r.key: r.label for r in docs},
            {r.key: (r.label, r.split, tuple(sorted(r.expected))) for r in queries})


def run_pair(body, models, output, stage=lambda _: None):
    cfg, policy = prepare(body, models)
    start = time.monotonic()
    pairs, identity = _pair_inputs(body, models, cfg, stage)
    check = [_load_vectors(pair, cfg.metric, side)
             for side, pair in zip(("baseline", "candidate"), pairs, strict=True)]
    if _metadata(check[0]) != _metadata(check[1]):
        raise ValueError("baseline and candidate need identical IDs, labels, query splits and expected IDs")
    for documents, queries in check:
        _budget(cfg, len(documents), len(queries), len(documents[0].vector))
    del check
    reports = {}
    with TemporaryDirectory(prefix="inputs-", dir=output.parent) as location:
        root = Path(location)
        for side, pair in zip(("baseline", "candidate"), pairs, strict=True):
            stage(f"Measuring {side} exact search and IVF sweep")
            docs, queries = root / "documents.jsonl", root / "queries.jsonl"
            docs.write_text(pair["documents"], encoding="utf8")
            queries.write_text(pair["queries"], encoding="utf8")
            reports[side] = json.loads(json_text(evaluate(docs, queries, cfg)))
    stage("Comparing measured results and building exports")
    baseline, candidate = reports["baseline"], reports["candidate"]
    diff = diff_reports(baseline, candidate, qrels=body.get("qrels"), **policy)
    diff["content_identity_verified"] = identity["verified"]
    diff["identity_note"] = identity["note"]
    diff["source_identity"] = identity
    exit_code = 3 if diff["gate"]["pass"] is False else 0
    recipe = {"schema": "vectorrace/release-recipe/1", "mode": body["mode"], "identity": identity,
              "policy": policy, "qrels": body.get("qrels"), "exit_code": exit_code,
              "reports": {side: {"model": report["model"], "hashes": report["hashes"],
                                 "config": report["config"]} for side, report in reports.items()}}
    output.mkdir()
    for side, report in reports.items():
        report["source_identity"] = identity
        (output / f"{side}.html").write_text(render(report), encoding="utf8")
        (output / f"{side}-report.json").write_text(json_text(report), encoding="utf8")
        (output / f"{side}-recipe.json").write_text(
            json_text({key: report[key] for key in ("schema", "hashes", "config")}), encoding="utf8")
    for name, content in (("diff.json", json_text(diff)), ("diff.html", render_diff(diff)),
                          ("release-recipe.json", json_text(recipe))):
        (output / name).write_text(content, encoding="utf8")
    return {"diff": diff, "identity": identity, "exit_code": exit_code,
            "elapsed_seconds": round(time.monotonic() - start, 3),
            "sweeps": {side: [{**point, "pareto": point["frontier"]}
                              for point in report["tables"]["test"]["settings"]]
                       for side, report in reports.items()}}
