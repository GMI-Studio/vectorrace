# Benchmark Lab

When Lab is enabled, open **Benchmark Lab** from the workbench at `/` or visit `/lab` directly. The Lab only scores registered public or authored datasets. Developer algorithms can use the generated fixed-vector workload locally. The HTTP server accepts result JSON and never launches developer code.

## Set up and run

Install the native package in a Python 3.12 virtual environment as described in the README. The Lab uses NumPy and the neural entries use optional CPU ONNX Runtime and Tokenizers. The tested versions are NumPy 2.5.5, ONNX Runtime 1.24.4 and Tokenizers 0.22.2. With these packages installed:

```sh
.venv/bin/python scripts/fetch_lab_assets.py scifact minilm bge e5
.venv/bin/vectorrace serve --port 8794 --lab-dir artifacts/lab-catalog
```

Open http://127.0.0.1:8794/lab and choose a cohort and models. A first SciFact run encodes roughly 1,100 rows per model. The hashes, licenses, graph names and tokenizer sources are pinned in the registry. Verified FP32 vectors are cached by model recipe, dataset, runtime and hardware. Expect about 350 MB of model files plus local vector and catalog storage. Missing assets appear as unavailable. An offline installation can run the authored dataset with the lexical baseline or any already available encoder.

Run from the CLI with `.venv/bin/vectorrace bench run --dataset scifact --models minilm bge e5 lexical`. Use `bench list` for result IDs and `bench replay --row ID` for built-in replay. Replay validates the stored vector fingerprint, measures fresh timings, and rejects changed ordered rankings. All latency samples are local to this host and protocol.

## Developer algorithm

Pick an algorithm-view result and copy its row ID.

```sh
.venv/bin/vectorrace bench prepare --row ROW_ID --out artifacts/bench-workload
.venv/bin/python examples/bench_custom.py artifacts/bench-workload --out artifacts/custom-results
```

The bundle contains the exact normalized FP32 workload and query IDs. It does not contain relevance judgments or oracle rankings. Keep it local. The starter's seeded 24-dimensional projection measures ranked search with shortlist sizes 16 and 32. It retains the full vectors to rerank, so its byte count includes them. Replace its trusted local build/search callbacks to test your own code.

Import `projection-16.json` and `projection-32.json` from the output **directory** in the Lab. They can also be imported with `vectorrace bench import PATH`. The same SQLite catalog used by the server and the starter recognizes local timing receipts. The `--external` option emits portable artifacts without a receipt. Imported ranks are checked and rescored from the evaluator's local judgments and oracle. Imported timing claims without a matching local receipt stay out of local timing ranks. A receipt establishes local recording in the current catalog. It does not attest to honest code or an untampered machine.

## Dataset recipes and notices

- **SciFact slice v1.** The [BEIR distribution](https://github.com/beir-cellar/beir) of [SciFact](https://github.com/allenai/scifact) provides the input archive. Pin its SHA-256 to `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`. Select 64 queries from BEIR `test.tsv` and 16 from `train.tsv` by ascending SHA-256 of `vectorrace-scifact-v1:{split}:{query_id}`. Keep every positive from both selected partitions. Fill to 1,024 documents by the same hash rule with `distractor` as the partition and document ID as the key. Canonical inputs use title, newline, abstract and sorted IDs. Only the 64 test queries count toward results. This smaller corpus retains every selected positive and removes most distractors, so its scores cannot be compared with full SciFact.
- **Attribution.** David Wadden, Shanchuan Lin, Kyle Lo, Lucy Lu Wang, Madeleine van Zuylen, Arman Cohan and Hannaneh Hajishirzi, *Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020. The [original license notice](https://github.com/allenai/scifact/blob/master/LICENSE.md) describes CC BY 4.0 claims and annotations and ODC-By 1.0 corpus abstracts. The [BEIR dataset card](https://huggingface.co/datasets/BeIR/scifact) identifies its distribution as CC BY-SA 4.0. Corpus text and downloaded assets are not bundled or committed.
- **Technical Search v1.** A 48-document authored fixture contributed with this change under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Each topic has a grade-3 answer, a grade-1 related item and an unjudged distractor. Every fourth topic is set aside for tuning. Twelve test topics are scored. This is a small synthetic development benchmark.

## Read the evidence

Embedding rows benchmark exact cosine retrieval with k=10 against the same corpus, held-out set and protocol. Sort on a selected metric and keep the lexical result separately labeled. ANN fidelity is overlap with independent float64 cosine over persisted FP32 vectors. The tie-aware score accepts interchangeable candidates within 1e-6 at the boundary, up to the number of tied slots. Strict ID overlap is also available. Underfilled queries retain their true returned counts. Relevance uses pooled judgments with gain `2^grade - 1`, log2 discounts, positive grades as relevant for Recall and MRR, and macro averages over judged queries. Unjudged results contribute zero retrieval gain. Similarity fidelity and relevance answer different questions.

Model encoding has a shared 256-token cap and records model-specific truncation, prespecified prefixes, and singleton versus batched pooling parity. Search timing excludes encoding, disk loading and offline scoring. For each fixed-vector setting the runner measures build, warms each query once, then takes five same-boundary timed passes. QPS is serial effective search throughput. Index bytes use the declared resident representation scope and exclude Python container overhead. Score magnitudes and timing use a documented local protocol. They do not describe production performance or pgvector.

The SQLite catalog and binary vectors stay local under the chosen directory across restarts. The leaderboard API and `bench list` omit raw input vectors and text, filesystem paths, and qrels. Repeated runs remain independently inspectable. Use the latest distinct model for rank and open prior observations for a specific comparison.
