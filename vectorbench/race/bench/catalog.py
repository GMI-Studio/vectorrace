"""Versioned local experiment database. Browser imports are validated data only."""

from contextlib import contextmanager, nullcontext
import json
import math
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile
import time

import numpy as np

from .datasets import canonical, digest
from .measure import K, PROTOCOL, host, scores, vector_key

from .models import TOKEN_LIMIT

ID = re.compile(r"[0-9a-f]{64}")
METRICS = ("p50_us", "p95_us", "qps", "build_ms", "index_bytes")


class Catalog:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = self.root / "catalog.sqlite3"
        self.vectors = self.root / "vectors"
        self.vectors.mkdir(exist_ok=True, mode=0o700)
        with self.connect() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise ValueError("unsupported catalog version")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS workloads(id TEXT PRIMARY KEY, content TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS results(id TEXT PRIMARY KEY, created REAL NOT NULL, row TEXT NOT NULL,
                    evidence TEXT NOT NULL, artifact TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS receipts(id TEXT PRIMARY KEY, workload TEXT NOT NULL);
                PRAGMA user_version=1;
            """)
        self.db.chmod(0o600)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db, timeout=5)
        try:
            with db:
                yield db
        finally:
            db.close()

    def _get(self, table, key, field):
        if not isinstance(key, str) or not ID.fullmatch(key):
            raise ValueError("invalid experiment ID")
        # Table and field come only from the call sites below.
        with self.connect() as db:
            row = db.execute(f"SELECT {field} FROM {table} WHERE id=?", (key,)).fetchone()
        if row is None:
            raise ValueError("experiment not found")
        return json.loads(row[0])

    def workload(self, key):
        return self._get("workloads", key, "content")

    def row(self, key):
        return self._get("results", key, "row")

    def array_path(self, key):
        if not isinstance(key, str) or not ID.fullmatch(key):
            raise ValueError("invalid workload ID")
        return self.vectors / f"{key}.npz"

    def arrays(self, key, meta):
        with np.load(self.array_path(key), allow_pickle=False) as arrays:
            docs, queries = arrays["documents"], arrays["queries"]
        if vector_key(meta, docs, queries) != key:
            raise ValueError("stored vector fingerprint mismatch")
        return docs, queries

    def put_workload(self, key, spec, docs, queries):
        path = self.array_path(key)
        if not path.exists():
            with NamedTemporaryFile(dir=self.vectors, delete=False) as handle:
                temporary = Path(handle.name)
                try:
                    np.savez(handle, documents=docs, queries=queries)
                    handle.close()
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO workloads VALUES (?,?)", (key, canonical(spec)))

    def rows(self):
        with self.connect() as db:
            records = db.execute("SELECT row, created FROM results ORDER BY created DESC, id LIMIT 200").fetchall()
        seen = set()
        rows = []
        for raw, created in records:
            row = json.loads(raw)
            if row["view"] == "model":
                group = (row["cohort"], row["model"])
            else:
                group = (row["cohort"], row["algorithm"], row["setting"], row["source"])
            row["latest"] = group not in seen
            row["recorded_at"] = created
            seen.add(group)
            rows.append(row)
        return rows

    def _validate_artifact(self, artifact):
        fields = {"schema", "workload", "algorithm", "setting", "rankings", "timing", "hardware", "protocol"}
        if (not isinstance(artifact, dict) or set(artifact) != fields
                or artifact.get("schema") != "vectorrace/lab-artifact/1"):
            raise ValueError("unsupported artifact schema or unexpected fields")
        workload = self.workload(artifact["workload"])
        meta = workload["meta"]
        for field in ("algorithm", "setting"):
            value = artifact[field]
            if not isinstance(value, str) or not 1 <= len(value) <= 80 or not value.isprintable():
                raise ValueError(f"invalid {field}")
        rankings = artifact["rankings"]
        if not isinstance(rankings, dict) or set(rankings) != set(meta["query_ids"]):
            raise ValueError("results must cover exactly the held-out query IDs")
        documents = set(meta["doc_ids"])
        for ids in rankings.values():
            if (not isinstance(ids, list) or len(ids) > K
                    or (artifact["algorithm"] == "exact" and len(ids) != K)
                    or any(not isinstance(i, str) or i not in documents for i in ids) or len(set(ids)) != len(ids)):
                raise ValueError("each ranked result can have up to k unique known document IDs")
        timing = artifact["timing"]
        hardware = artifact["hardware"]
        if (not isinstance(timing, dict) or set(timing) != set(METRICS) | {"samples"}
                or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in timing.values())
                or type(timing["index_bytes"]) is not int
                or type(timing["samples"]) is not int or timing["samples"] < 1
                or timing["p95_us"] < timing["p50_us"]):
            raise ValueError("invalid artifact timing")
        if (not isinstance(hardware, dict) or set(hardware) != set(host())
                or any(not isinstance(v, str) or len(v) > 100 or not v.isprintable() for v in hardware.values())
                or artifact["protocol"] != digest(PROTOCOL)):
            raise ValueError("invalid artifact environment")
        return workload

    def receipt(self, artifact, *, transaction=None):
        workload = self._validate_artifact(artifact)
        self.arrays(artifact["workload"], workload["meta"])
        if (artifact["hardware"] != host() or workload["hardware"] != host()
                or artifact["protocol"] != digest(PROTOCOL)
                or artifact["timing"]["samples"] != PROTOCOL["repeats"] * len(workload["meta"]["query_ids"])):
            raise ValueError("measurement does not match the local protocol")
        with (self.connect() if transaction is None else nullcontext(transaction)) as db:
            db.execute("INSERT OR IGNORE INTO receipts VALUES (?,?)", (digest(artifact), artifact["workload"]))

    def import_artifact(self, artifact, view="algorithm", *, transaction=None):
        workload = self._validate_artifact(artifact)
        key = digest(artifact)
        with (self.connect() if transaction is None else nullcontext(transaction)) as db:
            local = db.execute("SELECT 1 FROM receipts WHERE id=? AND workload=?",
                               (key, artifact["workload"])).fetchone() is not None
        if view == "model" and not local:
            raise ValueError("model rows require a locally measured exact run")
        metrics, evidence = scores(artifact["rankings"], workload["grades"], workload["oracle"])
        hardware = workload["hardware"]
        grouping = {"dataset": workload["dataset_digest"], "protocol": digest(PROTOCOL),
                    "hardware": hardware, "view": view}
        if view == "algorithm":
            grouping["workload"] = artifact["workload"]
        ident = digest({"artifact": key, "view": view, "local": local})
        # The same artifact can be rescored on import, but cannot replace measured evidence.
        row = {"id": ident, "dataset": workload["dataset"], "model": workload["model"],
               "algorithm": artifact["algorithm"], "setting": artifact["setting"],
               "cohort": digest(grouping), "view": view, "source": "local" if local else "external",
               "lexical": workload["model"] == "lexical",
               "metrics": {**metrics, **{k: artifact["timing"][k] if local else None for k in METRICS}},
               "manifest": {"schema": "vectorrace/lab-row/1", "dataset_digest": workload["dataset_digest"],
                            "dataset_recipe": workload["dataset_recipe"], "workload": artifact["workload"],
                            "model": workload["model_manifest"], "encoding": {**workload["encoding"],
                                         "max_tokens": None if workload["model"] == "lexical" else TOKEN_LIMIT},
                            "protocol": PROTOCOL, "runtime": workload["meta"]["runtime"],
                            "hardware": artifact["hardware"] if local else None,
                            "timing_source": "local runner receipt" if local else "external claim excluded",
                            "oracle": "FP64 cosine over stored FP32 vectors; boundary ties at 1e-6"}}
        with (self.connect() if transaction is None else nullcontext(transaction)) as db:
            db.execute("INSERT OR IGNORE INTO results VALUES (?,?,?,?,?)",
                       (ident, time.time(), canonical(row), canonical(evidence), canonical(artifact)))
        return row

    def publish(self, artifacts):
        rows = []
        with self.connect() as db:
            for artifact in artifacts:
                self.receipt(artifact, transaction=db)
                if artifact["algorithm"] == "exact":
                    rows.append(self.import_artifact(artifact, "model", transaction=db))
                rows.append(self.import_artifact(artifact, transaction=db))
        return rows

    def compare(self, a, b):
        left, right = self.row(a), self.row(b)
        if left["cohort"] != right["cohort"]:
            raise ValueError("choose two results from the same comparison cohort")
        baseline = self._get("results", a, "evidence")
        candidate = self._get("results", b, "evidence")
        queries = []
        for key, before in baseline.items():
            after = candidate[key]
            change = 0 if before["ndcg"] is None else after["ndcg"] - before["ndcg"]
            queries.append({"query": key, "baseline": before, "candidate": after, "delta": change,
                            "missing": [i for i in before["ids"] if i not in after["ids"]]})
        return {"baseline": left, "candidate": right, "queries": sorted(queries, key=lambda x: (x["delta"], x["query"]))}
