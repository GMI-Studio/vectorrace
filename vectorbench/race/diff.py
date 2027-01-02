"""Compare saved retrieval evidence without conflating ANN recall and relevance."""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .data import finite, unique_keys

SCHEMA = "vectorrace/diff/1"
IDENTITY_NOTE = (
    "Legacy report: IDs, labels, and query metadata match; source text/content identity "
    "is unverified. Input hashes cover embedding files, not independent content identities."
)


def load_json(path):
    """Reject duplicate keys and nonfinite JSON numeric literals."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("select a regular JSON file up to 64 MiB")
    return json.loads(
        path.read_text(encoding="utf8"),
        object_pairs_hook=unique_keys,
        parse_float=finite,
        parse_constant=finite,
    )


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _int(x):
    return type(x) is int and x > 0


def _text(x):
    return isinstance(x, str) and bool(x.strip()) and x.isprintable()


def _numeric(x):
    return type(x) in (int, float) and math.isfinite(x)


def _near(a, b):
    return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7)


def _measurement(part, ids, k, lists, metric, scores, exact=False):
    _require(isinstance(part, dict), "invalid measurement")
    hits, samples = part.get("hits"), part.get("us")
    _require(isinstance(hits, list) and len(hits) <= k and (not exact or len(hits) == k),
             "invalid result length")
    _require(isinstance(samples, list) and samples and
             all(_numeric(x) and x >= 0 for x in samples), "invalid latency samples")
    result, seen, prev = [], set(), None
    for hit in hits:
        _require(isinstance(hit, dict), "invalid ranked hit")
        id_, score, list_ = hit.get("id"), hit.get("score"), hit.get("list")
        _require(isinstance(id_, str) and id_ in ids and id_ not in seen, "invalid or duplicate hit ID")
        _require(_numeric(score), "invalid hit score")
        _require(metric != "cosine" or -1.0000001 <= score <= 1.0000001, "invalid cosine score")
        _require(metric != "l2" or score >= 0, "negative l2 distance")
        _require(type(list_) is int and 0 <= list_ < lists, "invalid hit list")
        if prev is not None and not _near(prev, score):
            _require(prev <= score if metric == "l2" else prev >= score, "misordered hit scores")
        if id_ in scores:
            old_score, old_list = scores[id_]
            _require(_near(old_score, score) and old_list == list_, "inconsistent score/list for document within query")
        else:
            scores[id_] = (score, list_)
        prev = score
        seen.add(id_)
        result.append(id_)
    return {"ids": result, "median_us": median(samples)}


def _report(r, selected):
    _require(isinstance(r, dict) and r.get("schema") == "vectorrace/1", "expected vectorrace/1 report")
    cfg = r.get("config")
    _require(isinstance(cfg, dict), "missing configuration")
    k, lists, probes, metric, count = (cfg.get("k"), cfg.get("lists"), cfg.get("probes"), cfg.get("metric"), r.get("count"))
    _require(_int(count) and _int(k) and k <= count and _int(lists) and lists <= count and
             metric in ("cosine", "ip", "l2"), "invalid retrieval configuration")
    _require(isinstance(probes, list) and probes and all(_int(p) and p <= lists for p in probes)
             and probes == sorted(set(probes)), "invalid probe counts")
    _require(type(selected) is int and selected in probes, "selected probe count was not measured")
    labels = r.get("labels")
    _require(isinstance(labels, list) and len(labels) == count, "incomplete snapshot membership")
    docs = {}
    for pair in labels:
        _require(isinstance(pair, list) and len(pair) == 2 and all(_text(x) for x in pair),
                 "invalid document metadata")
        _require(pair[0] not in docs, "duplicate document ID")
        docs[pair[0]] = pair[1]
    entries = r.get("entries")
    _require(isinstance(entries, list) and entries, "no query evidence")
    queries = {}
    for row in entries:
        _require(isinstance(row, dict), "invalid query evidence")
        id_, label, split, expected = (row.get("id"), row.get("label"), row.get("split"), row.get("expected"))
        _require(_text(id_) and id_ not in queries and _text(label) and split in ("tune", "test"),
                 "invalid or duplicate query metadata")
        _require(isinstance(expected, list) and all(isinstance(x, str) and x in docs for x in expected)
                 and len(set(expected)) == len(expected), "invalid expected document ID")
        ivf = row.get("ivf")
        _require(isinstance(ivf, dict) and set(ivf) == {str(p) for p in probes}, "incomplete probe measurements")
        scores = {}
        exact = _measurement(row.get("exact"), docs, k, lists, metric, scores, True)
        ann = {p: _measurement(ivf[str(p)], docs, k, lists, metric, scores) for p in probes}
        # Visiting every list must return k, and any different IDs must tie at exact cutoff.
        if lists in ann:
            full = ann[lists]["ids"]
            _require(len(full) == k, "full-probe results are incomplete")
            cutoff = scores[exact["ids"][-1]][0]
            _require(all(_near(scores[x][0], cutoff) for x in set(full) ^ set(exact["ids"])),
                     "full-probe results contradict exact top-k away from cutoff")
        # Any ANN-only item outside the exact set cannot outrank the exact cutoff.
        cutoff = scores[exact["ids"][-1]][0]
        for x in set(scores) - set(exact["ids"]):
            value = scores[x][0]
            _require(_near(value, cutoff) or (value >= cutoff if metric == "l2" else value <= cutoff),
                     "ANN result outranks exact cutoff")
        queries[id_] = {"label": label, "split": split, "expected": sorted(expected), "exact": exact, "ann": ann}
    hashes = r.get("hashes", {})
    _require(isinstance(hashes, dict) and all(isinstance(k_, str) and isinstance(v, str) for k_, v in hashes.items()),
             "invalid hash provenance")
    _require(r.get("model") is None or _text(r["model"]), "invalid model metadata")
    _require(r.get("dimensions") is None or _int(r["dimensions"]), "invalid dimensions metadata")
    return {"docs": docs, "queries": queries, "k": k, "metric": metric,
            "model": r.get("model"), "dimensions": r.get("dimensions"), "probes": probes, "selected": selected,
            "hashes": hashes, "report_id": r.get("id") if _text(r.get("id")) else None}


def _qrels(raw, docs, queries):
    if raw is None:
        return {}
    _require(isinstance(raw, dict) and raw, "qrels must be a nonempty object of query IDs to document lists")
    by_label = defaultdict(set)
    for id_, label in docs.items():
        by_label[label].add(id_)
    result = {}
    for query, labels in raw.items():
        _require(query in queries and isinstance(labels, list) and labels and all(_text(x) for x in labels),
                 "invalid qrels query or empty relevant document list")
        relevant = set()
        for value in labels:
            matches = by_label.get(value, set()) | ({value} if value in docs else set())
            _require(len(matches) == 1, "unknown or ambiguous qrels document ID/label")
            id_ = next(iter(matches))
            _require(id_ not in relevant, "duplicate qrels document")
            relevant.add(id_)
        result[query] = relevant
    return result


def _recall(hits, refs):
    return len(set(hits) & set(refs)) / len(refs)


def _side(q, p, k):
    exact, ann = q["exact"]["ids"], q["ann"][p]["ids"]
    recovered = len(set(ann).intersection(exact))
    return recovered, {
        "own_exact_ann_recall": recovered / k,
        "exact_ids": exact, "ann_ids": ann,
        "exact_median_us": q["exact"]["median_us"],
        "ann_median_us": q["ann"][p]["median_us"],
    }


def _recovery(q, probes, selected, relevant):
    recovered = []
    base = set(q["ann"][selected]["ids"])
    for target in sorted(relevant - base):
        # A measured recovery is a later observed ANN hit, not a prediction.
        for p in probes:
            if p <= selected:
                continue
            obs = q["ann"][p]
            if target in obs["ids"]:
                recovered.append({"document_id": target, "probes": p,
                                  "ann_rank": obs["ids"].index(target) + 1,
                                  "median_us": obs["median_us"]})
                break
    return recovered


def _target_evidence(q, target, probes, selected):
    def rank(ids):
        return ids.index(target) + 1 if target in ids else None
    selected_observation = q["ann"][selected]
    higher = [p for p in probes if p > selected]
    observations = [{"probes": p, "ann_rank": rank(q["ann"][p]["ids"]),
                     "median_us": q["ann"][p]["median_us"]} for p in probes]
    recovery = next((o for o in observations if o["probes"] > selected and o["ann_rank"] is not None), None)
    status = (
        "present_at_selected_probe" if rank(selected_observation["ids"]) is not None else
        "recovered" if recovery else "measured_no_recovery" if higher else "no_higher_probe_measured"
    )
    return {"exact_rank": rank(q["exact"]["ids"]), "selected_ann_rank": rank(selected_observation["ids"]),
            "recovery_status": status, "probe_observations": observations}


def diff_reports(baseline, candidate, *, base_probes, candidate_probes, split="test",
                 qrels=None, min_mean=None, min_worst=None, max_relative_mean_drop=None, critical=()):
    """Produce one paired row per query plus explicit own-exact and relevance summaries."""
    b, c = _report(baseline, base_probes), _report(candidate, candidate_probes)
    _require(b["metric"] == c["metric"] and b["k"] == c["k"], "metric or k mismatch")
    _require(b["docs"] == c["docs"], "document IDs or labels mismatch")
    _require(set(b["queries"]) == set(c["queries"]), "query IDs mismatch")
    for id_, bq in b["queries"].items():
        cq = c["queries"][id_]
        _require(all(bq[key] == cq[key] for key in ("label", "split", "expected")), "query metadata mismatch")
    _require(split in ("test", "tune"), "split must be test or tune")
    match = [q for q in sorted(b["queries"]) if b["queries"][q]["split"] == split]
    _require(match, "selected split has no queries")
    external = _qrels(qrels, b["docs"], b["queries"])
    _require(qrels is None or any(q in external for q in match), "qrels do not cover the selected split")
    # External labels supplement, never erase, the report's matching expected IDs.
    relevant = {q: set(b["queries"][q]["expected"]) | external.get(q, set()) for q in match}
    relevant = {q: refs for q, refs in relevant.items() if refs}
    for limit in (min_mean, min_worst, max_relative_mean_drop):
        _require(limit is None or (_numeric(limit) and 0 <= limit <= 1), "gate thresholds must be between 0 and 1")
    _require(len(set(critical)) == len(critical) and all(q in match for q in critical),
             "critical query IDs must be distinct and present in selected split")
    rows = []
    baseline_total = candidate_total = 0
    k = b["k"]
    for id_ in match:
        bq, cq = b["queries"][id_], c["queries"][id_]
        baseline_hits, bs = _side(bq, base_probes, k)
        candidate_hits, cs = _side(cq, candidate_probes, k)
        baseline_total += baseline_hits
        candidate_total += candidate_hits
        expected = set(bq["expected"]) | relevant.get(id_, set())
        newly_missed = sorted((set(bs["ann_ids"]) & expected) - set(cs["ann_ids"]))
        # Report recovery for candidate exact misses and explicitly expected IDs.
        candidate_targets = set(cs["exact_ids"]) | expected
        row = {
            "query_id": id_, "query_label": bq["label"], "baseline": bs, "candidate": cs,
            "own_exact_ann_recall_delta": cs["own_exact_ann_recall"] - bs["own_exact_ann_recall"],
            "exact_top_k_overlap": len(set(bs["exact_ids"]) & set(cs["exact_ids"])) / k,
            "expected_ids": sorted(expected), "newly_missed_expected_ids": newly_missed,
            "candidate_measured_recovery": _recovery(cq, c["probes"], candidate_probes, candidate_targets),
            "targets": [
                {"document_id": target, "document_label": b["docs"][target], "expected": target in expected,
                 "baseline": _target_evidence(bq, target, b["probes"], base_probes),
                 "candidate": _target_evidence(cq, target, c["probes"], candidate_probes)}
                for target in sorted(set(bs["exact_ids"]) | set(bs["ann_ids"]) |
                                     set(cs["ann_ids"]) | candidate_targets)
            ],
        }
        if id_ in relevant:
            refs = relevant[id_]
            be, ba, ce, ca = (_recall(bs["exact_ids"], refs), _recall(bs["ann_ids"], refs),
                              _recall(cs["exact_ids"], refs), _recall(cs["ann_ids"], refs))
            row["relevance"] = {
                "relevant_document_ids": sorted(refs),
                "judgment_sources": [source for source, present in
                                     (("report_expected", bool(bq["expected"])), ("external_qrels", id_ in external))
                                     if present],
                "baseline_exact_recall": be, "baseline_ann_recall": ba,
                "candidate_exact_recall": ce, "candidate_ann_recall": ca,
                "exact_ranking_effect": ce - be,
                "ann_approximation_effect": (ca - ce) - (ba - be),
                "observed_ann_relevance_delta": ca - ba,
            }
        rows.append(row)
    # Every query shares k, so total hits give the mean with one division.
    opportunities = len(rows) * k
    summary = {
        "queries": len(rows), "baseline_mean_own_exact_ann_recall": baseline_total / opportunities,
        "candidate_mean_own_exact_ann_recall": candidate_total / opportunities,
        "baseline_worst_own_exact_ann_recall": min(r["baseline"]["own_exact_ann_recall"] for r in rows),
        "candidate_worst_own_exact_ann_recall": min(r["candidate"]["own_exact_ann_recall"] for r in rows),
        "mean_exact_top_k_overlap": mean(r["exact_top_k_overlap"] for r in rows),
        "regressed_queries": [r["query_id"] for r in rows if r["own_exact_ann_recall_delta"] < 0],
        "queries_with_newly_missed_expected": [r["query_id"] for r in rows if r["newly_missed_expected_ids"]],
    }
    rel = [r["relevance"] for r in rows if "relevance" in r]
    if rel:
        summary["relevance"] = {"labeled_queries": len(rel), "unlabeled_queries": len(rows) - len(rel)}
        for key in ("baseline_exact_recall", "baseline_ann_recall", "candidate_exact_recall",
                    "candidate_ann_recall", "exact_ranking_effect", "ann_approximation_effect",
                    "observed_ann_relevance_delta"):
            summary["relevance"][key] = mean(r[key] for r in rel)
    failures = []
    for name, limit, observed in (
        ("min_mean", min_mean, summary["candidate_mean_own_exact_ann_recall"]),
        ("min_worst", min_worst, summary["candidate_worst_own_exact_ann_recall"]),
    ):
        if limit is not None and observed < limit:
            failures.append({"gate": name, "minimum": limit, "observed": observed})
    relative_drop = max(0, baseline_total - candidate_total) / baseline_total if baseline_total else 0.0
    summary["relative_mean_ann_recall_drop"] = relative_drop
    if max_relative_mean_drop is not None and relative_drop > max_relative_mean_drop:
        failures.append({"gate": "max_relative_mean_drop", "maximum": max_relative_mean_drop, "observed": relative_drop})
    for row in rows:
        if row["query_id"] in critical and (row["own_exact_ann_recall_delta"] < 0 or row["newly_missed_expected_ids"]):
            failures.append({"gate": "critical", "query_id": row["query_id"],
                             "own_exact_ann_recall_delta": row["own_exact_ann_recall_delta"],
                             "newly_missed_expected_ids": row["newly_missed_expected_ids"]})
    requested = min_mean is not None or min_worst is not None or max_relative_mean_drop is not None or bool(critical)
    return {
        "schema": SCHEMA, "content_identity_verified": False, "identity_note": IDENTITY_NOTE,
        "split": split, "metric": b["metric"], "k": k,
        "baseline": {"model": b["model"], "dimensions": b["dimensions"], "probes": base_probes,
                     "report_id": b["report_id"], "hashes": b["hashes"]},
        "candidate": {"model": c["model"], "dimensions": c["dimensions"], "probes": candidate_probes,
                      "report_id": c["report_id"], "hashes": c["hashes"]},
        "summary": summary, "queries": rows,
        "relevance_note": ("Relevance uses report expected IDs plus external qrels (union; labeled queries only). "
                           "Decomposition is algebraic, not causal proof." if rel else
                           "No relevance judgments supplied. Own-exact ANN recall is approximation fidelity, not semantic quality."),
        "gate": {"requested": requested, "pass": not failures if requested else None,
                 "minimum_mean": min_mean, "minimum_worst": min_worst,
                 "maximum_relative_mean_drop": max_relative_mean_drop, "critical_queries": list(critical),
                 "failures": failures},
    }


def print_diff(report):
    s = report["summary"]
    print(f"VectorRace Diff · {report['split']} · {s['queries']} paired queries · k={report['k']}")
    print(report["identity_note"])
    print("Own-exact ANN recall: "
          f"{s['baseline_mean_own_exact_ann_recall']:.1%} → {s['candidate_mean_own_exact_ann_recall']:.1%} "
          f"(worst {s['baseline_worst_own_exact_ann_recall']:.1%} → {s['candidate_worst_own_exact_ann_recall']:.1%})")
    print(f"Mean exact top-k overlap: {s['mean_exact_top_k_overlap']:.1%}")
    print("Query          base     candidate    delta     exact overlap")
    for row in report["queries"]:
        print(f"{row['query_id']:<14} {row['baseline']['own_exact_ann_recall']:>7.1%} "
              f"{row['candidate']['own_exact_ann_recall']:>12.1%} "
              f"{row['own_exact_ann_recall_delta']:>+8.1%} {row['exact_top_k_overlap']:>12.1%}")
    print(report["relevance_note"])
    if "relevance" in s:
        rel = s["relevance"]
        print(f"{rel['labeled_queries']} labeled queries: ANN relevance {rel['baseline_ann_recall']:.1%} → "
              f"{rel['candidate_ann_recall']:.1%}; ranking effect {rel['exact_ranking_effect']:+.1%}, "
              f"approximation effect {rel['ann_approximation_effect']:+.1%}")
    if report["gate"]["requested"]:
        print("Gate", "PASS" if report["gate"]["pass"] else "FAIL")
        for reason in report["gate"]["failures"]:
            print(json.dumps(reason, ensure_ascii=True))
