"""Pinned offline MiniLM encoder for trusted local assets."""

import hashlib
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import onnxruntime as ort
import tokenizers

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL = f"sentence-transformers/all-MiniLM-L6-v2@{REVISION}/onnx-fp32-mean-256-v1"
FILES = {
    "model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
BATCH = 8


def checked(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != FILES[path.name]:
            raise ValueError(f"incorrect SHA-256 for {path.name}")
    return str(path)


class Encoder:
    def __init__(self, folder):
        graph = checked(folder / "model.onnx")
        self.codec = tokenizers.Tokenizer.from_file(checked(folder / "tokenizer.json"))
        # The downloaded tokenizer has its own padding and truncation defaults.
        self.codec.no_padding()
        self.codec.enable_truncation(max_length=256)
        if self.codec.token_to_id("[PAD]") != 0:
            raise ValueError("unexpected padding ID")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            graph, sess_options=options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts):
        tokens = [self.codec.encode(t) for t in texts]
        # Group similar lengths to minimize padding, restoring original order on write.
        order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        embeddings = np.empty((len(texts), 384), dtype=np.float32)
        for offset in range(0, len(tokens), BATCH):
            indices = order[offset : offset + BATCH]
            width = max(len(tokens[i]) for i in indices)
            ids = np.zeros((len(indices), width), dtype=np.int64)
            mask = np.zeros_like(ids)
            for j, i in enumerate(indices):
                n = len(tokens[i])
                ids[j, :n] = tokens[i].ids
                mask[j, :n] = 1
            inputs = {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            }
            (hidden,) = self.session.run(["last_hidden_state"], inputs)
            weights = mask.astype(np.float32)[..., None]
            means = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
            lengths = np.linalg.norm(means, axis=1, keepdims=True)
            if not np.isfinite(lengths).all() or (lengths <= 0).any():
                raise ValueError("invalid sentence embedding")
            embeddings[indices] = means / lengths
        return embeddings, sum(bool(t.overflowing) for t in tokens)
