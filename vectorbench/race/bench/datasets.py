"""Reproducible, bounded benchmark datasets. Only explicitly registered sources run."""

import csv
import hashlib
import io
import json
from zipfile import ZipFile

SCIFACT_SHA = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
# Authored for VectorRace, CC0-1.0. Each record supplies a grade-3 answer,
# a grade-1 related reference and a zero-grade distractor.
TOPICS = """bursts|How can I cap bursts while keeping a steady API quota?|A token bucket replenishes tokens at a fixed rate. Requests spend tokens and the bucket capacity caps a burst.|A fixed window counter rejects requests beyond its quota but can admit bursts at window boundaries.|An object bucket groups blobs in a storage account.
retry|How do I spread retry traffic after the server comes back?|Add random jitter to exponential backoff so clients do not retry at the same moment.|A Retry-After response can tell clients how long to wait before sending another request.|An undo step restores the previous edit in a text buffer.
dedupe|How can a retried payment avoid being charged twice?|Use an idempotency key to return the result of the first payment for later requests with the same key.|A unique database constraint can protect a one-payment-per-order invariant.|A discounted payment applies a coupon to the subtotal.
snapshot|How do repeated reads keep seeing the same committed rows during a transaction?|Repeatable-read snapshot isolation fixes the visible snapshot across statements in a transaction.|Read committed chooses a fresh committed snapshot for each statement.|A source-control snapshot records the files in a revision.
tenant|How can I prevent a query from returning another customer's records?|Enforce a tenant predicate or row-level policy on every read and bind it to the caller's authenticated tenant.|Isolated tenant databases can narrow the data reachable by each connection.|A foreign key requires the referenced customer record to exist.
bitmap|How do I represent a dense set of small nonnegative numbers compactly?|Use a bitset with one bit per possible integer and test membership with a bit mask.|A sorted integer array supports membership by binary search but stores each value separately.|A bitmap image stores pixels in a rectangular raster.
queue|Where should jobs go after they exhaust their permitted failures?|Move an exhausted message to a dead-letter queue with failure metadata for inspection.|A retry queue schedules failed jobs for additional attempts.|A bounded ring buffer drops or overwrites old entries when full.
cursor|How do I page through a large ordered table without scanning earlier pages each time?|Use keyset pagination with a stable sort key and a unique tie breaker in the cursor.|Offset pagination is simple but the database may scan earlier rows on deep pages.|A text cursor shows where the next character will be inserted.
lease|How can I reclaim jobs abandoned by workers that disappear?|Use a time-limited work lease that expires unless workers refresh it with heartbeats.|Worker health checks help detect an unavailable worker process.|A filesystem permission controls who can read a work directory.
cache|How do I keep many clients from recomputing the same expired value at once?|Coalesce concurrent cache misses for a key so one request refreshes it and the rest wait.|A stale-while-revalidate policy can serve an old value while it is refreshed.|A write-through cache updates the cache each time a value is written.
range|How can I speed up searches for timestamps between two bounds?|A B-tree supports ordered range scans on an indexed timestamp column.|A compound ordered index can support a timestamp range after an equality prefix.|A hash table is suited to exact key lookups.
wal|How does a database recover writes after an abrupt process exit?|Replay durable write-ahead log records to restore committed changes not yet reflected in data pages.|A checkpoint reduces how far back recovery must scan the log.|An application debug log records diagnostic text.
compression|Which compressor can discard visual details to make this photograph much smaller?|Lossy JPEG quantization discards image details to reduce file size.|Image resolution can be reduced before encoding to use fewer pixels.|ZIP stores files with lossless compression.
drift|How do I notice that inputs at prediction time no longer resemble training inputs?|Monitor feature distributions over time against a fixed training reference to detect distribution drift.|Sampling and logging request dimensions can support later audits of features.|A learning-rate schedule changes parameter update step sizes.
backpressure|What should a producer do if consumers cannot keep up with incoming events?|Apply backpressure so producers slow down when downstream buffers approach capacity.|Bounded queues limit the number of outstanding events and can reject overflow.|A process prefetches disk blocks to read them before use.
checkpoint|How do I resume processing from the last confirmed stream position after a restart?|Persist a checkpoint or consumer offset after processing completes, then resume at the saved position.|Idempotent consumers tolerate replayed events after a restart.|A memory snapshot captures a process image for debugging.
"""

DATASETS = {
    "scifact": ("SciFact slice v1", "64 held-out BEIR retrieval queries, with sampled distractors. This is a slice, not the full SciFact benchmark."),
    "authored": ("Technical Search v1", "Small authored graded English fixture, CC0-1.0. Use for development and offline replay."),
}


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _authored():
    docs, queries = {}, {}
    for i, entry in enumerate(TOPICS.strip().splitlines()):
        topic, query, primary, related, distractor = entry.split("|")
        for suffix, text in zip("abc", (primary, related, distractor), strict=True):
            docs[f"{topic}-{suffix}"] = text
        queries[topic] = {"text": query, "split": "tune" if i % 4 == 0 else "test",
                          "grades": {f"{topic}-a": 3, f"{topic}-b": 1}}
    return docs, queries, {"license": "CC0-1.0", "selection": "Every fourth authored topic is tune"}


def _order(name, key):
    return hashlib.sha256(f"vectorrace-scifact-v1:{name}:{key}".encode()).digest(), key


def _scifact(assets):
    path = assets / "scifact.zip"
    if file_digest(path) != SCIFACT_SHA:
        raise ValueError("SciFact archive digest does not match the pinned release")
    with ZipFile(path) as archive:
        def rows(name):
            with archive.open(f"scifact/{name}.jsonl") as stream:
                return {str(row["_id"]): row for row in map(json.loads, stream)}

        docs, queries = rows("corpus"), rows("queries")
        selected = {}
        for source, split, count in (("test", "test", 64), ("train", "tune", 16)):
            judgments = {}
            with archive.open(f"scifact/qrels/{source}.tsv") as stream:
                for query, doc, score in csv.reader(io.TextIOWrapper(stream), delimiter="\t"):
                    if query in queries and doc in docs and int(score) > 0:
                        judgments.setdefault(query, {})[doc] = int(score)
            eligible = judgments.keys() - selected.keys()
            for key in sorted(eligible, key=lambda item: _order(split, item))[:count]:
                selected[key] = {"text": queries[key]["text"], "split": split, "grades": judgments[key]}
    positives = {key for query in selected.values() for key in query["grades"]}
    negatives = sorted(docs.keys() - positives, key=lambda item: _order("distractor", item))
    members = positives | set(negatives[:1024 - len(positives)])
    documents = {key: "\n".join(filter(None, (docs[key].get("title", ""), docs[key]["text"]))) for key in members}
    if len(documents) != 1024 or sum(q["split"] == "test" for q in selected.values()) != 64:
        raise ValueError("unexpected SciFact slice cardinality")
    return documents, selected, {"source": SCIFACT_URL, "source_sha256": SCIFACT_SHA,
                                 "license": "Upstream claims CC BY 4.0; abstracts ODC-By 1.0; BEIR distribution CC BY-SA 4.0",
                                 "selection": "vectorrace-scifact-v1 SHA-256 ordering; retain every selected positive; fill to 1024"}


def load_dataset(key, assets):
    if key not in DATASETS:
        raise ValueError("unknown dataset")
    docs, queries, metadata = _authored() if key == "authored" else _scifact(assets)
    return {"id": key, "label": DATASETS[key][0], "documents": dict(sorted(docs.items())),
            "queries": dict(sorted(queries.items())), "metadata": metadata,
            "digest": digest({"documents": docs, "queries": queries, "metadata": metadata})}
