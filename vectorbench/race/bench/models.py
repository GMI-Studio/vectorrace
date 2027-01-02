"""Official pinned ONNX encoders with independent singleton preprocessing checks."""

from importlib.util import find_spec
from time import perf_counter

from .datasets import digest, file_digest
from ..minilm_assets import FILES, REVISION

TOKENIZER_SHA = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
MODELS = {
    "minilm": {"label": "MiniLM L6 v2", "repo": "sentence-transformers/all-MiniLM-L6-v2",
               "revision": REVISION, "graph": "onnx/model.onnx", "sha256": FILES,
               "pooling": "mean", "query_prefix": "", "document_prefix": "", "license": "Apache-2.0"},
    "bge": {"label": "BGE Small EN v1.5", "repo": "BAAI/bge-small-en-v1.5",
            "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", "graph": "onnx/model.onnx",
            "sha256": {"model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
                       "tokenizer.json": TOKENIZER_SHA},
            "pooling": "cls", "query_prefix": "Represent this sentence for searching relevant passages: ",
            "document_prefix": "", "license": "MIT"},
    "e5": {"label": "E5 Small v2", "repo": "intfloat/e5-small-v2",
           "revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52", "graph": "model.onnx",
           "sha256": {"model.onnx": "4b8205be2a3c5fc53c6534d76a2012064f7309c162b806f2889c6ec8ec4fdcba",
                      "tokenizer.json": TOKENIZER_SHA},
           "pooling": "mean", "query_prefix": "query: ", "document_prefix": "passage: ", "license": "MIT"},
    "lexical": {"label": "Hashed word counts", "revision": "vectorrace-hashed-bow-128-v1"},
}
TOKEN_LIMIT = 256
BATCH = 8


def folder(assets, name):
    if name == "minilm" and not (assets / name).is_dir():
        return assets.parent / "minilm-model"
    return assets / name


def available(assets, name):
    return name == "lexical" or (
        all(find_spec(package) is not None for package in ("onnxruntime", "tokenizers"))
        and all((folder(assets, name) / file).is_file() for file in MODELS[name]["sha256"])
    )


def model_key(name):
    return digest({"spec": MODELS[name], "max_tokens": TOKEN_LIMIT, "batch": BATCH, "normalization": "l2-fp32"})


class Encoder:
    def __init__(self, assets, name):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        self.spec = MODELS[name]
        base = folder(assets, name)
        for file, expected in self.spec["sha256"].items():
            path = base / file
            maximum = 140_000_000 if file == "model.onnx" else 2_000_000
            if path.stat().st_size > maximum or file_digest(path) != expected:
                raise ValueError(f"{name}: {file} failed the pinned artifact check")
        self.codec = Tokenizer.from_file(str(base / "tokenizer.json"))
        self.codec.no_padding()
        self.codec.enable_truncation(max_length=TOKEN_LIMIT)
        self.pad = self.codec.token_to_id("[PAD]")
        if self.pad is None:
            raise ValueError("tokenizer has no padding token")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(base / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.inputs = {node.name for node in self.session.get_inputs()}

    def _hidden(self, ids, mask):
        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": self.np.zeros_like(ids)}
        return self.session.run(["last_hidden_state"], {key: feed[key] for key in self.inputs})[0]

    def encode(self, texts, kind):
        np = self.np
        tokens = [self.codec.encode(self.spec[f"{kind}_prefix"] + text) for text in texts]
        order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        matrix = np.empty((len(texts), 384), dtype=np.float32)
        for offset in range(0, len(order), BATCH):
            indices = order[offset:offset + BATCH]
            width = max(len(tokens[i]) for i in indices)
            ids = np.full((len(indices), width), self.pad, dtype=np.int64)
            mask = np.zeros_like(ids)
            for j, index in enumerate(indices):
                sequence = tokens[index].ids
                ids[j, :len(sequence)] = sequence
                mask[j, :len(sequence)] = 1
            hidden = self._hidden(ids, mask)
            values = hidden[:, 0, :] if self.spec["pooling"] == "cls" else (
                (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True))
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms <= 0).any():
                raise ValueError("nonfinite or zero model output")
            matrix[indices] = values / norms
        return matrix, sum(bool(token.overflowing) for token in tokens)

    def parity(self, name):
        """Compare grouped/padded results with singleton, unpadded reference pooling."""
        np = self.np
        cases = ("Where does the retry limit belong?", "Independent exact retrieval " * 110)
        reference = {"minilm": ("", "", False), "bge": (
            "Represent this sentence for searching relevant passages: ", "", True),
            "e5": ("query: ", "passage: ", False)}
        qprefix, dprefix, cls = reference[name]
        max_error = 0.0
        for kind, prefix in (("query", qprefix), ("document", dprefix)):
            actual, truncated = self.encode(cases, kind)
            if truncated != 1:
                raise ValueError("adapter truncation check failed")
            for text, output in zip(cases, actual, strict=True):
                ids = np.asarray([self.codec.encode(prefix + text).ids], dtype=np.int64)
                states = self._hidden(ids, np.ones_like(ids))[0].astype(np.float64)
                vector = states[0] if cls else states.mean(axis=0)
                max_error = max(max_error, float(np.max(np.abs(output - vector / np.linalg.norm(vector)))))
        if max_error > 1e-4:
            raise ValueError("adapter preprocessing parity failed")
        return max_error


def encode(assets, name, data):
    import numpy as np

    start = perf_counter()
    docs = list(data["documents"].values())
    queries = [query["text"] for query in data["queries"].values()]
    if name == "lexical":
        from ..workbench import lexical
        d, q = [np.asarray(lexical(part), dtype=np.float32) for part in (docs, queries)]
        meta = {"documents_truncated": 0, "queries_truncated": 0}
    else:
        encoder = Encoder(assets, name)
        parity = encoder.parity(name)
        start = perf_counter()
        d, dc = encoder.encode(docs, "document")
        q, qc = encoder.encode(queries, "query")
        meta = {"documents_truncated": dc, "queries_truncated": qc, "singleton_max_abs": parity}
    return d, q, {**meta, "encode_seconds": perf_counter() - start}
