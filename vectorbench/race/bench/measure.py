"""Fair search timing and reference evaluation shared by built-ins and the local SDK."""

from array import array
from functools import lru_cache
import hashlib
import math
import platform
import random
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from .datasets import canonical, digest

K = 10
SEED = 71
PROTOCOL = {"version": 1, "metric": "cosine", "k": K, "seed": SEED, "warmups": 1,
            "repeats": 5, "threads": 1, "timing": "monotonic wall time around ranked-ID callback",
            "qps": "serial queries divided by summed timed seconds", "tie_atol": 1e-6,
            "size": "algorithm-resident vector/index bytes, excluding Python container overhead"}


@lru_cache(maxsize=1)
def host():
    chip = platform.processor()
    if sys.platform == "darwin":
        result = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                text=True, check=False, timeout=2)
        chip = result.stdout.strip() or chip
    return {"cpu": chip, "machine": platform.machine(), "os": platform.system(),
            "release": platform.release(), "python": platform.python_version(),
            "numpy": np.__version__}


def unit(matrix):
    values = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(values.astype(np.float64), axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("vectors must be finite and nonzero")
    return np.ascontiguousarray(values / norms, dtype="<f4")


def vector_key(metadata, docs, queries):
    value = hashlib.sha256(canonical(metadata).encode())
    for matrix in (docs, queries):
        if matrix.dtype != np.dtype("<f4") or matrix.ndim != 2:
            raise ValueError("expected finite FP32 row matrices")
        value.update(canonical(matrix.shape).encode())
        value.update(matrix.tobytes(order="C"))
    return value.hexdigest()


def oracle(doc_ids, query_ids, docs, queries):
    # Re-normalize the actual stored FP32 arrays and score in FP64.
    d, q = docs.astype(np.float64), queries.astype(np.float64)
    matrix = (q @ d.T) / (np.linalg.norm(q, axis=1)[:, None] * np.linalg.norm(d, axis=1)[None, :])
    answer = {}
    for key, scores in zip(query_ids, matrix, strict=True):
        # IDs already sorted. Stable sort makes actual equal scores deterministic.
        order = np.argsort(-scores, kind="stable")[:K]
        cutoff = scores[order[-1]]
        eps = PROTOCOL["tie_atol"]
        answer[key] = {
            "top": [doc_ids[index] for index in order],
            "better": [doc_ids[index] for index in np.flatnonzero(scores > cutoff + eps)],
            "ties": [doc_ids[index] for index in np.flatnonzero(np.abs(scores - cutoff) <= eps)],
        }
    return answer


def fidelity(ids, reference):
    hits = set(ids)
    better = set(reference["better"])
    return (len(hits & better) + min(K - len(better), len(hits & set(reference["ties"])))) / K


def relevance(ids, grades):
    positive = {key for key, grade in grades.items() if grade > 0}
    if not positive:
        return None, None, None
    hits = [i for i, key in enumerate(ids, 1) if key in positive]

    def dcg(gains):
        return sum((2 ** grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(gains, 1))

    actual = dcg(grades.get(key, 0) for key in ids)
    ideal = dcg(sorted(grades.values(), reverse=True)[:K])
    return actual / ideal, len(hits) / len(positive), 1 / hits[0] if hits else 0.0


def scores(rankings, grading, reference):
    evidence = {}
    for key, ids in rankings.items():
        ndcg, recall, mrr = relevance(ids, grading[key])
        evidence[key] = {"ndcg": ndcg, "recall": recall, "mrr": mrr, "ids": ids,
                         "fidelity": fidelity(ids, reference[key]),
                         "strict_fidelity": len(set(ids) & set(reference[key]["top"])) / K,
                         "returned_count": len(ids)}
    result = {}
    for metric in ("ndcg", "recall", "mrr", "fidelity", "strict_fidelity"):
        values = [row[metric] for row in evidence.values() if row[metric] is not None]
        result[metric] = sum(values) / len(values) if values else None
    result |= {"queries": len(evidence), "judged": sum(row["ndcg"] is not None for row in evidence.values()),
               "mean_returned": sum(row["returned_count"] for row in evidence.values()) / len(evidence),
               "underfilled": sum(row["returned_count"] < K for row in evidence.values())}
    return result, evidence


def measure(algorithm, setting, workload, meta, docs, queries, build):
    """Run only trusted local callbacks. Return portable data, never a callback reference."""
    doc_ids = meta["doc_ids"]
    query_ids = meta["query_ids"]
    start = perf_counter_ns()
    search, size = build(docs)
    build_ms = (perf_counter_ns() - start) / 1e6
    if type(size) is not int or size < 0:
        raise ValueError("report a nonnegative index byte count")

    def invoke(index):
        hits = list(search(queries[index], K))
        if (len(hits) > K or (algorithm == "exact" and len(hits) != K)
                or len(set(hits)) != len(hits)
                or any(type(i) not in (int, np.int64, np.int32) or not 0 <= i < len(doc_ids) for i in hits)):
            raise ValueError("search must return up to k unique in-range document offsets")
        return [doc_ids[i] for i in hits]

    expected = {key: invoke(i) for i, key in enumerate(query_ids)}
    samples = []
    rng = random.Random(SEED)
    for _ in range(PROTOCOL["repeats"]):
        order = list(range(len(query_ids)))
        rng.shuffle(order)
        for i in order:
            start = perf_counter_ns()
            ranking = invoke(i)
            samples.append((perf_counter_ns() - start) / 1e3)
            if ranking != expected[query_ids[i]]:
                raise ValueError("search ranking changed between timed repeats")
    p50, p95 = np.percentile(samples, [50, 95])
    return {"schema": "vectorrace/lab-artifact/1", "workload": workload,
            "algorithm": algorithm, "setting": setting, "rankings": expected,
            "timing": {"p50_us": float(p50), "p95_us": float(p95),
                       "qps": len(samples) * 1e6 / sum(samples), "samples": len(samples),
                       "build_ms": build_ms, "index_bytes": size},
            "hardware": host(), "protocol": digest(PROTOCOL)}


def native_builder(probes):
    from .. import _native

    def build(docs):
        lists = 1 if probes == 0 else 16
        index = _native.Index(array("f", docs.ravel()), docs.shape[1], "cosine", lists,
                              1 if probes == 0 else 6, SEED)

        def search(query, k):
            return [int(item[0]) for item in index.search(array("f", query), k, probes).hits]

        return search, index.bytes
    return build
