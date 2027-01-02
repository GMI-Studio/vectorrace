"""Loopback-only HTTP interface for the retrieval workbench."""

import hmac
import json
import re
import secrets
import shutil
import signal
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from .cli import json_text
from .data import finite, unique_keys
from .workbench import ARTIFACTS, MAX_BODY, MODEL_ID, prepare, run_pair

API_SCHEMA = "vectorrace/workbench/1"
UI = Path(__file__).with_name("report")
STATIC = {"/": ("workbench.html", "text/html; charset=utf-8"),
          "/workbench.css": ("workbench.css", "text/css; charset=utf-8"),
          "/workbench.js": ("workbench.js", "text/javascript; charset=utf-8"),
          "/lab": ("lab.html", "text/html; charset=utf-8"),
          "/lab.css": ("lab.css", "text/css; charset=utf-8"),
          "/lab.js": ("lab.js", "text/javascript; charset=utf-8")}
RUN_ROUTE = re.compile(r"/api/runs/([0-9a-f]{24})(?:/artifacts/([a-z.-]+))?")
UI_CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
          "img-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
MAX_RUNS = 4


class Workbench:
    def __init__(self, root, models):
        self.root = root
        self.models = models
        self.csrf = secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.run_slot = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vectorrace")
        self.runs = {}

    def close(self):
        self.pool.shutdown(wait=True)

    def session(self):
        with self.lock:
            return {"schema": API_SCHEMA, "csrf": self.csrf,
                    "models": [{"id": MODEL_ID, "label": "MiniLM L6 v2 · pinned ONNX"}]
                    if MODEL_ID in self.models else [],
                    "runs": [{k: v for k, v in row.items() if k != "result"}
                             for row in reversed(self.runs.values())]}

    def start(self, request):
        prepare(request, self.models)
        with self.lock:
            if not self.run_slot.acquire(blocking=False):
                return None
            while len(self.runs) >= MAX_RUNS:
                old = next(iter(self.runs))
                shutil.rmtree(self.root / old, ignore_errors=True)
                del self.runs[old]
            key = secrets.token_hex(12)
            self.runs[key] = {"id": key, "mode": request["mode"], "status": "queued", "stage": "Queued"}
            try:
                self.pool.submit(self._run, key, request)
            except BaseException:
                self.run_slot.release()
                raise
            return key

    def _update(self, key, **values):
        with self.lock:
            self.runs[key].update(values)

    def _run(self, key, request):
        output = self.root / key

        def stage(message):
            self._update(key, status="running", stage=message)

        stage("Validating workload")
        try:
            result = run_pair(request, self.models, output, stage)
            result["artifacts"] = [
                {"name": name, "url": f"/api/runs/{key}/artifacts/{name}", "label": label}
                for name, label in ARTIFACTS.items()
            ]
            self._update(key, status="done", stage="Finished", result=result)
        except ValueError as exc:
            self._fail(key, str(exc))
        except (OverflowError, TypeError, RecursionError):
            self._fail(key, "Input exceeded numeric or structural limits")
        except Exception:
            self._fail(key, "The local engine could not complete this run. Check the inputs and runtime.")
        finally:
            self.run_slot.release()

    def _fail(self, key, message):
        shutil.rmtree(self.root / key, ignore_errors=True)
        self._update(key, status="error", stage="Failed", error=message)

    def run(self, key):
        with self.lock:
            return self.runs[key].copy() if key in self.runs else None

    def artifact(self, key, name):
        with self.lock:
            if name not in ARTIFACTS or self.runs.get(key, {}).get("status") != "done":
                return None
            return (self.root / key / name).read_bytes()


class Handler(BaseHTTPRequestHandler):
    server_version = "VectorRace"
    sys_version = ""

    def log_message(self, *_):
        # Local input identifiers and header values never enter access logs.
        pass

    def _only(self, name):
        values = self.headers.get_all(name, [])
        return values[0] if len(values) == 1 else None

    def _local(self):
        if (self._only("Host") != self.server.host
                or self.headers.get("Sec-Fetch-Site") not in (None, "none", "same-origin")
                or self._only("Origin") not in (None, self.server.origin)
                or len(self.headers.get_all("Origin", [])) > 1):
            self._json(403, {"error": "Use the exact loopback address printed by vectorrace serve"})
            return False
        return True

    def _send(self, status, data, content_type, *, disposition=None, workbench=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Connection", "close")
        self.send_header("Content-Security-Policy",
                         UI_CSP if workbench else "frame-ancestors 'none'")
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.end_headers()
        self.close_connection = True
        self.wfile.write(data)

    def _json(self, status, data):
        self._send(status, json_text(data).encode("utf8"), "application/json; charset=utf-8")

    def do_GET(self):
        if not self._local():
            return
        if self.path in STATIC:
            name, mime = STATIC[self.path]
            content = (UI / name).read_bytes()
            if self.path == "/" and self.server.lab is not None:
                content = content.replace(b"<!-- LAB_NAV -->",
                                          b'<a class="lab-link" href="/lab">Benchmark Lab</a>', 1)
            self._send(200, content, mime, workbench=True)
            return
        if self.path.startswith("/api/lab"):
            if self.server.lab is None:
                self._json(404, {"error": "Start the server with --lab-dir to enable the benchmark lab"})
                return
            try:
                status, data = self.server.lab.get(self.path, self.server.state.csrf)
                self._json(status, data)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
            return
        if self.path == "/api/session":
            self._json(200, self.server.state.session())
            return
        matched = RUN_ROUTE.fullmatch(self.path)
        if matched:
            key, name = matched.groups()
            if name is None:
                record = self.server.state.run(key)
                if record is not None:
                    self._json(200, record)
                    return
            else:
                data = self.server.state.artifact(key, name)
                if data is not None:
                    html = name.endswith(".html")
                    mime = "text/html; charset=utf-8" if html else "application/json; charset=utf-8"
                    self._send(200, data, mime,
                               disposition=None if html else f'attachment; filename="{name}"')
                    return
        self._json(404, {"error": "Run or page unavailable"})

    def do_POST(self):
        if not self._local():
            return
        token = (self._only("X-VectorRace-CSRF") or "").encode("utf8")
        if self._only("Origin") != self.server.origin or not hmac.compare_digest(
                token, self.server.state.csrf.encode("ascii")):
            self._json(403, {"error": "Missing or invalid local request authorization"})
            return
        lab_route = self.path in ("/api/lab/run", "/api/lab/import")
        if self.path != "/api/runs" and not (lab_route and self.server.lab is not None):
            self._json(404, {"error": "Unknown endpoint"})
            return
        length = self._only("Content-Length")
        if self.headers.get_all("Transfer-Encoding") or not length or not re.fullmatch(r"[0-9]{1,10}", length):
            self._json(411, {"error": "A single bounded Content-Length is required"})
            return
        if int(length) > MAX_BODY:
            self._json(413, {"error": "Request exceeds 16 MiB"})
            return
        content_type = self._only("Content-Type") or ""
        if content_type.split(";", 1)[0].strip().lower() != "application/json":
            self._json(415, {"error": "Send JSON"})
            return
        try:
            data = self.rfile.read(int(length))
            if len(data) != int(length):
                raise ValueError("incomplete request")
            request = json.loads(data.decode("utf8"), object_pairs_hook=unique_keys,
                                 parse_float=finite, parse_constant=finite)
        except (ValueError, RecursionError, socket.timeout):
            self._json(400, {"error": "Invalid JSON request"})
            return
        try:
            if lab_route:
                status, data = self.server.lab.post(self.path, request)
                self._json(status, data)
                return
            key = self.server.state.start(request)
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
            return
        except (RecursionError, OverflowError):
            self._json(400, {"error": "Invalid configuration"})
            return
        if key is None:
            self._json(409, {"error": "Wait for the active run to finish"})
        else:
            self._json(202, {"id": key})


class LocalHTTPServer(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 8

    def __init__(self, port, state, lab=None):
        self.state = state
        self.lab = lab
        self.slots = threading.BoundedSemaphore(8)
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.origin = f"http://{self.host}"

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(8)
        return connection, address

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()

    def handle_error(self, *_):
        # Expected disconnects and internal paths stay out of the terminal.
        pass


def serve(port, minilm_dir=None, lab_dir=None, lab_assets=None):
    if not 0 <= port <= 65535:
        raise ValueError("port must be from 0 through 65535")
    models = {}
    if minilm_dir is not None:
        try:
            from .minilm import Encoder
            models[MODEL_ID] = Encoder(minilm_dir)
        except (ImportError, OSError, ValueError) as exc:
            raise ValueError("MiniLM registration failed; check the pinned files and optional runtime") from exc
    with TemporaryDirectory(prefix="vectorrace-local-") as root:
        state = Workbench(Path(root), models)
        lab = None
        try:
            if lab_dir is not None:
                from .bench.http import Lab

                lab = Lab(lab_dir, lab_assets or Path("artifacts/lab-assets"), state.run_slot)
            with LocalHTTPServer(port, state, lab) as server:
                print(f"VectorRace workbench: {server.origin}/", flush=True)
                print("Press Ctrl+C to stop and remove local run data.", flush=True)
                def stop(_signal, _frame):
                    raise KeyboardInterrupt

                previous = signal.signal(signal.SIGTERM, stop)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
                finally:
                    signal.signal(signal.SIGTERM, previous)
        finally:
            if lab is not None:
                lab.close()
            state.close()
