"""Optional, offline MiniLM adapter for the existing CPython example."""

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

from vectorbench.bench import QUERIES
from vectorbench.corpus import stdlib
from vectorbench.race.example import HELD_OUT
from vectorbench.race.minilm import BATCH, FILES, MODEL, Encoder, np, ort, tokenizers


def write(path, rows, vectors):
    with path.open("x", encoding="utf8") as stream:
        for row, vec in zip(rows, vectors, strict=True):
            record = {**row, "model": MODEL, "vector": vec.tolist()}
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream)


def run(model_dir, target):
    if target.exists() or target.is_symlink():
        raise ValueError("select a new output directory")
    encoder = Encoder(model_dir)
    docs, source = stdlib()
    tasks = [
        {"id": f"{split}-{i}", "label": phrase, "split": split}
        for split, phrases in (("tune", QUERIES[1:]), ("test", HELD_OUT))
        for i, phrase in enumerate(phrases, 1)
    ]
    texts = [doc["title"] + "\n" + doc["text"] for doc in docs]
    start = time.perf_counter()
    matrix, truncated = encoder.encode(texts)
    query_vectors, q_truncated = encoder.encode([q["label"] for q in tasks])
    seconds = time.perf_counter() - start
    manifest = {
        "model": MODEL,
        "sha256": FILES,
        "source": source,
        "dimensions": 384,
        "documents": len(docs),
        "queries": len(tasks),
        "document_truncations": truncated,
        "query_truncations": q_truncated,
        "batch": BATCH,
        "threads": 1,
        "encode_seconds": seconds,
        "providers": encoder.session.get_providers(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "tokenizers": tokenizers.__version__,
        "onnxruntime": ort.__version__,
    }
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        dest = Path(tmp)
        write(dest / "vectors.jsonl", ({"id": d["id"], "label": d["title"]} for d in docs), matrix)
        write(dest / "queries.jsonl", tasks, query_vectors)
        (dest / "encoder.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if target.exists() or target.is_symlink():
            raise ValueError("output path in use")
        dest.rename(target)
    print(f"Encoded {len(docs)} documents and {len(tasks)} queries in {seconds:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_dir",
        type=Path,
        help="Local directory containing verified tokenizer.json and model.onnx",
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        run(args.model_dir, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
