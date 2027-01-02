"""Lab evidence, provenance, boundaries and restart coverage."""

from copy import deepcopy
import http.client
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

import numpy as np

from vectorbench.race.bench.catalog import Catalog
from vectorbench.race.bench.datasets import load_dataset
from vectorbench.race.bench.http import Lab
from vectorbench.race.bench.measure import K, fidelity, measure, oracle, relevance
from vectorbench.race.bench.models import Encoder
from vectorbench.race.bench.runner import load_bundle, prepare, replay, run
from vectorbench.race.workbench_http import LocalHTTPServer, Workbench


class MetricTests(unittest.TestCase):
    def test_graded_metrics_short_empty_and_no_judgments(self):
        grades = {"a": 3, "b": 1}
        ndcg, recall, mrr = relevance(["x", "b"], grades)
        self.assertAlmostEqual(ndcg, (1 / np.log2(3)) / (7 + 1 / np.log2(3)))
        self.assertEqual((recall, mrr), (.5, .5))
        self.assertEqual(relevance([], grades), (0, 0, 0))
        self.assertEqual(relevance(["a"], {}), (None, None, None))

    def test_boundary_ties_are_capped_after_strictly_better_hits(self):
        docs = np.array([[1, 0]] * 9 + [[0, 1]] * 3, dtype=np.float32)
        ids = [f"d{i:02}" for i in range(len(docs))]
        ref = oracle(ids, ["q"], docs, docs[:1])["q"]
        self.assertEqual(ref["top"], ids[:10])
        self.assertEqual(fidelity(ids[:9] + ids[11:], ref), 1)
        self.assertEqual(fidelity(ids[:8] + ids[10:], ref), .9)
        self.assertEqual(fidelity([], ref), 0)

    def test_authored_data_is_disjoint_and_has_graded_qrels(self):
        data = load_dataset("authored", Path("."))
        self.assertEqual(len(data["documents"]), 48)
        self.assertEqual(sum(q["split"] == "test" for q in data["queries"].values()), 12)
        self.assertEqual({grade for q in data["queries"].values() for grade in q["grades"].values()}, {1, 3})
        self.assertEqual(len({q["text"] for q in data["queries"].values()}), len(data["queries"]))


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.catalog = Catalog(self.root / "catalog")
        rows = run(self.catalog, self.root, "authored", ["lexical"])
        self.exact = next(row for row in rows if row["view"] == "algorithm" and row["algorithm"] == "exact")
        self.raw = self.catalog._get("results", self.exact["id"], "artifact")

    def test_catalog_reopen_and_replay_saved_rankings(self):
        reopened = Catalog(self.catalog.root)
        result = replay(reopened, self.exact["id"])
        self.assertTrue(result["rankings_match"])
        self.assertEqual(result["metrics"]["fidelity"], 1)
        compare = reopened.compare(self.exact["id"], result["replay"])
        self.assertEqual(len(compare["queries"]), 12)
        self.assertTrue(all(row["delta"] == 0 and not row["missing"] for row in compare["queries"]))
        model = next(row for row in reopened.rows() if row["view"] == "model")
        with self.assertRaisesRegex(ValueError, "same comparison cohort"):
            reopened.compare(model["id"], self.exact["id"])

    def test_directory_bundle_excludes_qrels_and_rejects_modified_vectors(self):
        output = self.root / "bundle"
        prepare(self.catalog, self.exact["id"], output)
        key, meta, docs, queries = load_bundle(output)
        self.assertEqual(len(docs), 48)
        self.assertEqual(key, self.raw["workload"])
        self.assertNotIn("grades", meta)
        self.assertNotIn("oracle", meta)
        with (output / "vectors.npz").open("wb") as stream:
            np.savez(stream, documents=docs + 1, queries=queries)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            load_bundle(output)

    def test_partial_and_empty_records_are_real_misses_and_external_time_is_excluded(self):
        artifact = deepcopy(self.raw)
        artifact["algorithm"] = "shortlist"
        first, second = list(artifact["rankings"])[:2]
        artifact["rankings"][first] = []
        artifact["rankings"][second] = artifact["rankings"][second][:1]
        result = self.catalog.import_artifact(artifact)
        self.assertEqual(result["source"], "external")
        self.assertIsNone(result["metrics"]["p95_us"])
        self.assertEqual(result["metrics"]["underfilled"], 2)
        compare = self.catalog.compare(self.exact["id"], result["id"])
        first_evidence = next(row["candidate"] for row in compare["queries"] if row["query"] == first)
        self.assertEqual((first_evidence["ndcg"], first_evidence["fidelity"], first_evidence["returned_count"]),
                         (0, 0, 0))
        self.assertEqual(self.catalog.import_artifact(artifact)["id"], result["id"])
        artifact["algorithm"] = "exact"
        with self.assertRaisesRegex(ValueError, "unique known"):
            self.catalog.import_artifact(artifact)

    def test_sdk_times_real_callbacks_and_only_recorded_payload_is_local(self):
        key = self.raw["workload"]
        workload = self.catalog.workload(key)
        arrays = self.catalog.arrays(key, workload["meta"])

        def build(_):
            return lambda query, k: np.argsort(-query @ arrays[0].T, kind="stable")[:K], arrays[0].nbytes

        result = measure("custom", "starter", key, workload["meta"], *arrays, build)
        self.catalog.receipt(result)
        row = self.catalog.import_artifact(result)
        self.assertEqual(row["source"], "local")
        self.assertGreater(row["metrics"]["qps"], 0)
        result["timing"]["p95_us"] *= 2
        altered = self.catalog.import_artifact(result)
        self.assertEqual(altered["source"], "external")
        self.assertIsNone(altered["metrics"]["index_bytes"])

    def test_malformed_import_fails_without_writes(self):
        before = len(self.catalog.rows())
        key = next(iter(self.raw["rankings"]))
        for mutate in (
            lambda artifact: artifact["rankings"].pop(key),
            lambda artifact: artifact["rankings"].update({key: ["bogus"] * K}),
            lambda artifact: artifact["rankings"].update({key: artifact["rankings"][key][:1] * K}),
            lambda artifact: artifact["timing"].update({"p50_us": float("inf")}),
            lambda artifact: artifact.update(workload="../not-a-vector"),
            lambda artifact: artifact.update(source="local"),
            lambda artifact: artifact.update(protocol="a" * 64),
        ):
            with self.subTest(mutate=mutate):
                artifact = deepcopy(self.raw)
                mutate(artifact)
                with self.assertRaises(ValueError):
                    self.catalog.import_artifact(artifact)
        self.assertEqual(len(self.catalog.rows()), before)

    def test_catalog_does_not_publish_partial_experiments(self):
        before = len(self.catalog.rows())
        good, bad = deepcopy(self.raw), deepcopy(self.raw)
        good["setting"] = "new complete setting"
        bad["protocol"] = "invalid"
        with self.assertRaises(ValueError):
            self.catalog.publish([good, bad])
        self.assertEqual(len(self.catalog.rows()), before)
        self.assertEqual(self.catalog.import_artifact(good)["source"], "external")

    def test_latest_distinct_model_preserves_earlier_comparison(self):
        earlier = next(row for row in self.catalog.rows() if row["view"] == "model")
        newer = replay(self.catalog, earlier["id"])["replay"]
        cohort = [row for row in self.catalog.rows() if row["view"] == "model"]
        self.assertEqual([row["id"] for row in cohort if row["latest"]], [newer])
        self.assertEqual(len(cohort), 2)
        self.assertEqual(len(self.catalog.compare(earlier["id"], newer)["queries"]), 12)

    def test_http_uses_existing_auth_boundary_and_data_only_contract(self):
        state = Workbench(self.root, {})
        lab = Lab(self.catalog.root, self.root, state.run_slot)
        server = LocalHTTPServer(0, state, lab)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        try:
            def request(method, url, body=None, headers=None):
                connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                try:
                    connection.request(method, url, body, headers or {})
                    response = connection.getresponse()
                    return response.status, json.loads(response.read())
                finally:
                    connection.close()
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            try:
                connection.request("GET", "/")
                page = connection.getresponse()
                self.assertEqual(page.status, 200)
                self.assertIn(b'href="/lab">Benchmark Lab</a>', page.read())
            finally:
                connection.close()
            status, home = request("GET", "/api/lab")
            self.assertEqual(status, 200)
            self.assertTrue(home["rows"])
            self.assertNotIn("rankings", json.dumps(home))
            headers = {"Content-Type": "application/json", "Origin": server.origin,
                       "X-VectorRace-CSRF": home["csrf"]}
            raw = json.dumps(self.raw)
            self.assertEqual(request("POST", "/api/lab/import", raw, {})[0], 403)
            self.assertEqual(request("POST", "/api/lab/import", '{"execute":"anything"}', headers)[0], 400)
            self.assertEqual(request("POST", "/api/lab/import", raw, headers),
                             (200, {"id": self.exact["id"], "source": "local"}))
            self.assertEqual(request("POST", "/api/lab/run",
                                     '{"dataset":"authored","models":["unknown"]}', headers)[0], 400)
            state.run_slot.acquire()
            try:
                self.assertEqual(request("POST", "/api/lab/run",
                                         '{"dataset":"authored","models":["lexical"]}', headers)[0], 409)
            finally:
                state.run_slot.release()
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            lab.close()
            state.close()


@unittest.skipUnless(os.getenv("VECTORRACE_LAB_ASSETS"), "registered pinned ONNX assets are optional")
class ModelParityTests(unittest.TestCase):
    def test_all_three_cpu_paths(self):
        assets = Path(os.environ["VECTORRACE_LAB_ASSETS"])
        for name in ("minilm", "bge", "e5"):
            with self.subTest(model=name):
                model = Encoder(assets, name)
                self.assertLess(model.parity(name), 1e-4)
                d, _ = model.encode(["Find the exact neighbor."], "document")
                q, _ = model.encode(["Find the exact neighbor."], "query")
                self.assertEqual(d.shape, (1, 384))
                self.assertAlmostEqual(float(np.linalg.norm(q)), 1, places=6)
                if name != "minilm":
                    self.assertGreater(float(np.max(np.abs(d - q))), 1e-4)
