import http.client
import json
import os
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from vectorbench.race.workbench import ARTIFACTS, _demo, run_pair
from vectorbench.race.workbench_http import LocalHTTPServer, Workbench

CONFIG = {"metric": "cosine", "k": 3, "lists": 4, "probes": [1, 2, 4], "repeats": 2}


def paired(**config):
    baseline, candidate = _demo()
    return {"mode": "vectors", "config": {**CONFIG, **config},
            "baseline": baseline, "candidate": candidate}


def assert_oracle(test, rows, raw_vectors, raw_queries):
    docs = sorted(map(json.loads, raw_vectors.splitlines()), key=lambda row: row["id"])
    queries = {row["id"]: row for row in map(json.loads, raw_queries.splitlines())}
    matrix = np.asarray([row["vector"] for row in docs], dtype=np.float32).astype(np.float64)
    for row in rows:
        vector = np.asarray(queries[row["id"]]["vector"], dtype=np.float32).astype(np.float64)
        scores = matrix @ vector / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector))
        ranked = sorted(range(len(docs)), key=lambda i: (-scores[i], docs[i]["id"]))[:3]
        test.assertEqual([docs[i]["id"] for i in ranked], [hit["id"] for hit in row["exact"]["hits"]])
        np.testing.assert_allclose(scores[ranked], [hit["score"] for hit in row["exact"]["hits"]],
                                   rtol=1e-6, atol=1e-7)


class PairedTests(unittest.TestCase):
    def test_native_pair_and_independent_oracle(self):
        body = paired(base_probes=4, candidate_probes=4, min_mean=1)
        with TemporaryDirectory() as directory:
            root = Path(directory) / "out"
            result = run_pair(body, {}, root)
            self.assertFalse(result["identity"]["verified"])
            self.assertEqual(result["exit_code"], 0)
            self.assertEqual(set(p.name for p in root.iterdir()), set(ARTIFACTS))
            for side in ("baseline", "candidate"):
                report = json.loads((root / f"{side}-report.json").read_text())
                self.assertEqual(report["config"]["probes"], [1, 2, 4])
                self.assertEqual(result["sweeps"][side][-1]["recall"], 1)
                assert_oracle(self, report["entries"], body[side]["documents"], body[side]["queries"])
                self.assertNotIn('"vector":', (root / f"{side}-report.json").read_text())
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["out"])

    def test_inconsistent_snapshots_are_rejected_before_evaluation(self):
        body = paired()
        body["candidate"]["documents"] = body["candidate"]["documents"].replace('"id":"d00"', '"id":"extra"')
        with TemporaryDirectory() as directory:
            path = Path(directory) / "out"
            with patch("vectorbench.race.workbench.evaluate") as evaluate:
                with self.assertRaisesRegex(ValueError, "identical IDs"):
                    run_pair(body, {}, path)
                evaluate.assert_not_called()
            self.assertFalse(path.exists())

    @unittest.skipUnless(os.getenv("VECTORRACE_MINILM_DIR"), "optional pinned MiniLM assets not registered")
    def test_genuine_shared_text_and_no_exported_text(self):
        from vectorbench.race.minilm import Encoder

        phrase = "Enforce an independent service request budget without leaking the original text."
        documents = [{"id": "a", "text": phrase}, {"id": "b", "text": "Allocate space for a bitmap."},
                     {"id": "c", "text": "Sort scores by distance."}, {"id": "d", "text": "Rotate the keys."}]
        queries = [{"id": "q1", "text": "What limits requests?", "expected": ["a"]},
                   {"id": "q2", "text": "Which item stores pixels?", "expected": ["b"]}]
        model = Encoder(Path(os.environ["VECTORRACE_MINILM_DIR"]))
        body = {"mode": "text", "model": "minilm", "config": CONFIG,
                "documents": "\n".join(map(json.dumps, documents)),
                "queries": "\n".join(map(json.dumps, queries))}
        with TemporaryDirectory() as directory:
            root = Path(directory) / "out"
            result = run_pair(body, {"minilm": model}, root)
            self.assertTrue(result["diff"]["content_identity_verified"])
            self.assertEqual(result["diff"]["candidate"]["dimensions"], 384)
            self.assertEqual(result["diff"]["summary"]["relevance"]["labeled_queries"], 2)
            self.assertTrue(all(phrase not in file.read_text() for file in root.iterdir()))
            self.assertTrue(all('"vector":' not in file.read_text() for file in root.iterdir()))


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.state = Workbench(Path(self.temp.name), {})
        self.addCleanup(self.state.close)
        self.server = LocalHTTPServer(0, self.state)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .01})
        self.thread.start()
        self.addCleanup(self.stop)

    def stop(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def request(self, method, path, body=None, headers=None):
        with_connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            with_connection.request(method, path, body=body, headers=headers or {})
            response = with_connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            with_connection.close()

    def headers(self):
        return {"Origin": self.server.origin, "X-VectorRace-CSRF": self.state.csrf,
                "Content-Type": "application/json"}

    def post(self, body, headers=None):
        return self.request("POST", "/api/runs", json.dumps(body), self.headers() if headers is None else headers)

    def wait_for_run(self, key):
        for _ in range(250):
            status, _, body = self.request("GET", f"/api/runs/{key}")
            self.assertEqual(status, 200)
            record = json.loads(body)
            if record["status"] in ("done", "error"):
                return record
            time.sleep(.01)
        self.fail("worker did not finish")

    def test_http_lifecycle_reopen_and_exports(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        status, headers, body = self.request("GET", "/api/session")
        self.assertEqual((status, headers["Cache-Control"]), (200, "no-store"))
        self.assertEqual(json.loads(body)["models"], [])
        status, _, page = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertNotIn(b'href="/lab"', page)
        status, _, body = self.post({"mode": "demo", "config": {**CONFIG, "min_mean": 1}})
        self.assertEqual(status, 202)
        key = json.loads(body)["id"]
        record = self.wait_for_run(key)
        self.assertEqual(record["status"], "done")
        for artifact in record["result"]["artifacts"]:
            status, headers, data = self.request("GET", artifact["url"])
            self.assertEqual(status, 200)
            self.assertNotIn(b'"vector":', data)
            if artifact["name"].endswith(".json"):
                self.assertTrue(headers["Content-Disposition"].startswith("attachment;"))
        self.assertEqual(json.loads(self.request("GET", "/api/session")[2])["runs"][0]["id"], key)
        self.assertEqual(self.request("GET", f"/api/runs/{key}/artifacts/missing.json")[0], 404)

    def test_http_guards_and_input_limits(self):
        spec = {"mode": "demo", "config": CONFIG}
        self.assertEqual(self.request("GET", "/api/session", headers={"Host": "localhost"})[0], 403)
        for header in ("Origin", "X-VectorRace-CSRF"):
            headers = self.headers()
            del headers[header]
            self.assertEqual(self.post(spec, headers)[0], 403)
        self.assertEqual(self.post(spec, {**self.headers(), "Origin": "http://localhost"})[0], 403)
        self.assertEqual(self.post(spec, {**self.headers(), "X-VectorRace-CSRF": "invalid"})[0], 403)
        self.assertEqual(self.request("POST", "/api/runs", "",
                                      {**self.headers(), "Content-Length": "99999999"})[0], 413)
        self.assertEqual(self.request("POST", "/api/runs", '{"mode":"demo","mode":"demo","config":{}}',
                                      self.headers())[0], 400)
        self.assertEqual(self.post({"mode": "demo", "config": {**CONFIG, "k": True}})[0], 400)
        self.assertEqual(self.post({"mode": "text", "config": CONFIG, "documents": "{}",
                                    "queries": "{}", "model": "minilm"})[0], 400)
        self.assertEqual(self.post({"mode": "demo", "config": {**CONFIG, "candidate_probes": 3}})[0], 400)

    def test_single_active_job_and_failed_run_has_no_exports(self):
        entered, release = threading.Event(), threading.Event()

        def block(*_):
            entered.set()
            release.wait(3)
            raise ValueError("Synthetic validation error")

        spec = {"mode": "demo", "config": CONFIG}
        with patch("vectorbench.race.workbench_http.run_pair", side_effect=block):
            status, _, body = self.post(spec)
            try:
                self.assertEqual(status, 202)
                self.assertTrue(entered.wait(2))
                self.assertEqual(self.post(spec)[0], 409)
            finally:
                release.set()
            key = json.loads(body)["id"]
            record = self.wait_for_run(key)
            self.assertEqual(record["status"], "error")
            self.assertEqual(record["error"], "Synthetic validation error")
            self.assertNotIn("result", record)
            self.assertEqual(self.request("GET", f"/api/runs/{key}/artifacts/diff.json")[0], 404)
