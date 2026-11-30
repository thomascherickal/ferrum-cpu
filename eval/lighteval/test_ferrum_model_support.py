"""Shared helpers and base classes for test_ferrum_model*.py (split for the 100-line limit)."""
"""FerrumModel against a stub server. Run:
eval/lighteval/.venv/bin/python -m unittest eval/lighteval/test_ferrum_model.py
Skips cleanly when lighteval is not installed."""


import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


try:
    from lighteval.tasks.requests import Doc
    import ferrum_model
except ImportError:  # pragma: no cover
    ferrum_model = None


CALLS = []


SCALE = [1.0]  # stub "model weights": multiplies every loglikelihood


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        CALLS.append((self.path, None))
        self._send(200, {"context_len": 128, "vocab": 1024, "params": 486624})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        CALLS.append((self.path, body))
        if self.path == "/v1/loglikelihood":
            res = [{"logprob": -SCALE[0] * len(r["continuation"]), "n_tokens": 1, "greedy": r["continuation"] == " a"} for r in body["requests"]]
        elif self.path == "/v1/loglikelihood_rolling":
            res = [{"logprob": -2.0 * len(t), "n_tokens": len(t)} for t in body["texts"]]
        elif self.path == "/v1/generate":
            if body["requests"][0]["prompt"] == "boom":
                return self._send(422, {"error": "kaput"})
            res = [{"text": "out:" + r["prompt"], "n_tokens": 3} for r in body["requests"]]
        else:
            return self._send(404, {"error": "no"})
        self._send(200, {"results": res})


class FerrumModelTestBase(unittest.TestCase):
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        os.environ["FERRUM_URL"] = f"http://127.0.0.1:{cls.srv.server_port}"
        os.environ["FERRUM_BATCH"] = "2"
        from lighteval.models.custom.custom_model import CustomModelConfig
        cfg = CustomModelConfig(model_name="ferrum", model_definition_file_path=ferrum_model.__file__,
                                 cache_dir=tempfile.mkdtemp())  # fresh cache: lighteval keys cached samples by task, not text
        cls.m = ferrum_model.FerrumModel(cfg)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        CALLS.clear()
