"""Execute comparable local benchmark experiments and replay recorded workloads."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np

from .catalog import Catalog
from .datasets import DATASETS, canonical, digest, file_digest, load_dataset
from .measure import K, PROTOCOL, host, measure, native_builder, oracle, unit, vector_key
from .models import MODELS, available, encode, folder, model_key

DEFAULT_ASSETS = Path("artifacts/lab-assets")
DEFAULT_CATALOG = Path("artifacts/lab-catalog")


def _runtime(model):
    import importlib.metadata
    versions = {"numpy": np.__version__, "python": ".".join(map(str, sys.version_info[:3]))}
    if model != "lexical":
        for package in ("onnxruntime", "tokenizers"):
            versions[package] = importlib.metadata.version(package)
    return versions


def _cache(catalog, data, model, assets, stage):
    runtime = _runtime(model)
    if model != "lexical":
        for file, expected in MODELS[model]["sha256"].items():
            if file_digest(folder(assets, model) / file) != expected:
                raise ValueError(f"{model}: pinned model or tokenizer verification failed")
    cache_key = digest({"dataset": data["digest"], "model": model_key(model),
                        "runtime": runtime, "hardware": host(), "protocol": PROTOCOL})
    with catalog.connect() as db:
        rows = db.execute("SELECT id, content FROM workloads WHERE json_extract(content, '$.cache_key')=?",
                          (cache_key,)).fetchall()
    for key, value in rows:
        workload = json.loads(value)
        docs, queries = catalog.arrays(key, workload["meta"])
        stage(f"Using verified cached vectors for {MODELS[model]['label']}")
        return key, workload, docs, queries

    stage(f"Encoding documents and queries with {MODELS[model]['label']}")
    docs, all_queries, encoding = encode(assets, model, data)
    test = [(i, key) for i, (key, row) in enumerate(data["queries"].items()) if row["split"] == "test"]
    docs, queries = unit(docs), unit(all_queries[[i for i, _ in test]])
    meta = {"schema": "vectorrace/lab-workload/1", "dataset_digest": data["digest"],
            "model_digest": model_key(model), "runtime": runtime, "protocol": PROTOCOL,
            "doc_ids": list(data["documents"]), "query_ids": [key for _, key in test]}
    key = vector_key(meta, docs, queries)
    workload = {"cache_key": cache_key, "dataset": data["id"], "dataset_digest": data["digest"],
                "dataset_recipe": data["metadata"], "model": model, "model_manifest": MODELS[model],
                "encoding": encoding, "hardware": host(), "meta": meta,
                "grades": {key: data["queries"][key]["grades"] for _, key in test},
                "oracle": oracle(meta["doc_ids"], meta["query_ids"], docs, queries)}
    catalog.put_workload(key, workload, docs, queries)
    return key, workload, docs, queries


def check_request(dataset, models, assets):
    if not isinstance(dataset, str) or dataset not in DATASETS:
        raise ValueError("unknown dataset")
    if (not isinstance(models, list) or not 1 <= len(models) <= len(MODELS)
            or any(not isinstance(key, str) or key not in MODELS for key in models)
            or len(set(models)) != len(models)):
        raise ValueError("choose distinct registered models")
    if dataset == "scifact" and not (assets / "scifact.zip").is_file():
        raise ValueError("the pinned SciFact archive has not been registered")
    for key in models:
        if not available(assets, key):
            raise ValueError(f"the pinned assets for {MODELS[key]['label']} are unavailable")


def run(catalog, assets, dataset, models, stage=lambda _: None):
    assets = Path(assets)
    check_request(dataset, models, assets)
    data = load_dataset(dataset, assets)
    pending = []
    for model in models:
        key, workload, docs, queries = _cache(catalog, data, model, assets, stage)
        stage(f"Measuring exact and IVF search for {MODELS[model]['label']}")
        for probes in (0, 1, 4, 16):
            algorithm, setting = ("exact", "full scan") if probes == 0 else ("ivf", f"{probes} probes")
            artifact = measure(algorithm, setting, key, workload["meta"], docs, queries, native_builder(probes))
            if probes in (0, 16):
                from .measure import fidelity
                if any(fidelity(ids, workload["oracle"][q]) < 1 for q, ids in artifact["rankings"].items()):
                    raise ValueError("native exact or full-probe search disagrees with the independent oracle")
            pending.append(artifact)
    stage("Publishing measured results to the local catalog")
    return catalog.publish(pending)


def prepare(catalog, row_id, output):
    row = catalog.row(row_id)
    key = row["manifest"]["workload"]
    workload = catalog.workload(key)
    catalog.arrays(key, workload["meta"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "workload.json").write_text(canonical({"id": key, **workload["meta"]}), encoding="utf8")
    shutil.copyfile(catalog.array_path(key), output / "vectors.npz")


def load_bundle(path):
    manifest = json.loads((path / "workload.json").read_text(encoding="utf8"))
    key = manifest.pop("id")
    with np.load(path / "vectors.npz", allow_pickle=False) as arrays:
        docs, queries = arrays["documents"], arrays["queries"]
    if vector_key(manifest, docs, queries) != key or manifest["protocol"] != PROTOCOL:
        raise ValueError("local workload vector fingerprint or protocol mismatch")
    return key, manifest, docs, queries


def replay(catalog, ident):
    row = catalog.row(ident)
    old = catalog._get("results", ident, "artifact")
    key = old["workload"]
    workload = catalog.workload(key)
    arrays = catalog.arrays(key, workload["meta"])
    if row["source"] != "local" or old["algorithm"] not in {"exact", "ivf"}:
        raise ValueError("use the developer SDK to replay custom code; the catalog does not execute it")
    probes = 0 if old["algorithm"] == "exact" else int(old["setting"].split()[0])
    result = measure(old["algorithm"], old["setting"], key, workload["meta"], *arrays, native_builder(probes))
    same = result["rankings"] == old["rankings"]
    if same:
        catalog.receipt(result)
        new = catalog.import_artifact(result, row["view"])
    else:
        raise ValueError("replay changed ranking IDs")
    return {"rankings_match": same, "original": ident, "replay": new["id"], "metrics": new["metrics"]}


def add_cli(sub):
    lab = sub.add_parser("bench", help="run and inspect the local benchmark lab")
    lab.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    lab.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    actions = lab.add_subparsers(dest="bench_action", required=True)
    start = actions.add_parser("run")
    start.add_argument("--dataset", default="authored", choices=DATASETS)
    start.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    prep = actions.add_parser("prepare")
    prep.add_argument("--row", required=True)
    prep.add_argument("--out", required=True, type=Path)
    imported = actions.add_parser("import")
    imported.add_argument("artifact", type=Path)
    replaying = actions.add_parser("replay")
    replaying.add_argument("--row", required=True)
    actions.add_parser("list")


def cli(args):
    catalog = Catalog(args.catalog)
    if args.bench_action == "run":
        result = run(catalog, args.assets, args.dataset, args.models, lambda text: print(text, file=sys.stderr))
    elif args.bench_action == "prepare":
        prepare(catalog, args.row, args.out)
        result = {"workload_directory": str(args.out)}
    elif args.bench_action == "import":
        if args.artifact.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("artifact exceeds 16 MiB")
        from ..data import unique_keys, finite
        raw = json.loads(args.artifact.read_text(encoding="utf8"),
                         object_pairs_hook=unique_keys, parse_float=finite, parse_constant=finite)
        result = catalog.import_artifact(raw)
    elif args.bench_action == "replay":
        result = replay(catalog, args.row)
    else:
        result = catalog.rows()
    print(canonical(result))
    return 0
