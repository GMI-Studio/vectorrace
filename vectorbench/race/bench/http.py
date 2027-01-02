"""Data-only controller mounted by the existing loopback workbench."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import secrets
import threading
from urllib.parse import parse_qs, urlsplit

from .catalog import Catalog
from .datasets import DATASETS
from .models import MODELS, available
from .runner import check_request, run

JOB_ROUTE = re.compile(r"/api/lab/jobs/([a-f0-9]{24})")


class Lab:
    def __init__(self, root, assets, run_slot):
        self.catalog = Catalog(root)
        self.assets = Path(assets)
        self.run_slot = run_slot
        self.lock = threading.Lock()
        self.jobs = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="benchmark-lab")

    def close(self):
        self.pool.shutdown(wait=True)

    def _update(self, key, **data):
        with self.lock:
            self.jobs[key].update(data)

    def start(self, body):
        if not isinstance(body, dict) or set(body) != {"dataset", "models"}:
            raise ValueError("provide a registered dataset and list of models")
        check_request(body["dataset"], body["models"], self.assets)
        if not self.run_slot.acquire(blocking=False):
            return 409, {"error": "Wait for the current measured experiment to finish"}
        try:
            with self.lock:
                while len(self.jobs) >= 4:
                    del self.jobs[next(iter(self.jobs))]
                key = secrets.token_hex(12)
                self.jobs[key] = {"id": key, "status": "queued", "stage": "Queued"}
            self.pool.submit(self._run, key, body)
        except BaseException:
            self.run_slot.release()
            raise
        return 202, {"id": key}

    def _run(self, key, body):
        def stage(message):
            self._update(key, status="running", stage=message)
        try:
            stage("Checking pinned artifacts")
            run(self.catalog, self.assets, body["dataset"], body["models"], stage)
            self._update(key, status="done", stage="Measured experiment saved")
        except ValueError as exc:
            self._update(key, status="error", stage="Stopped", error=str(exc))
        except Exception:
            self._update(key, status="error", stage="Stopped",
                         error="The local runtime or registered assets could not finish the benchmark.")
        finally:
            self.run_slot.release()

    def post(self, path, body):
        if path == "/api/lab/run":
            return self.start(body)
        result = self.catalog.import_artifact(body)
        return 200, {"id": result["id"], "source": result["source"]}

    def get(self, raw, csrf):
        url = urlsplit(raw)
        if url.path == "/api/lab" and not url.query:
            return 200, {"csrf": csrf, "rows": self.catalog.rows(),
                         "datasets": [{"id": key, "label": label, "note": note,
                                       "available": key == "authored" or (self.assets / "scifact.zip").is_file()}
                                      for key, (label, note) in DATASETS.items()],
                         "models": [{"id": key, "label": value["label"], "available": available(self.assets, key),
                                     "note": "Lexical baseline" if key == "lexical" else "Pinned CPU ONNX"}
                                    for key, value in MODELS.items()]}
        if url.path == "/api/lab/compare":
            params = parse_qs(url.query, max_num_fields=2, strict_parsing=True)
            if set(params) != {"baseline", "candidate"} or any(len(v) != 1 for v in params.values()):
                raise ValueError("provide two result IDs")
            return 200, self.catalog.compare(params["baseline"][0], params["candidate"][0])
        match = JOB_ROUTE.fullmatch(url.path)
        if match and not url.query:
            with self.lock:
                if match[1] in self.jobs:
                    return 200, self.jobs[match[1]].copy()
        return 404, {"error": "Experiment unavailable"}
