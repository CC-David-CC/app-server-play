"""Exercise the private PCC transport without model files or API credentials."""

from contextlib import ExitStack
from http.client import HTTPConnection
import json
import secrets
import sys
import threading
import time
import unittest
from unittest.mock import patch
from research.cpu.http_worker import serve


class WorkerTransport(unittest.TestCase):
    def setUp(self):
        self.entered = threading.Event()
        self.stopped = threading.Event()
        self.calls = 0
        self.key = secrets.token_hex(32)
        cleanup = ExitStack()
        self.addCleanup(cleanup.close)
        cleanup.enter_context(patch.dict(sys.modules, worker_meter=object()))
        self.port = cleanup.enter_context(serve(self, 0, self.key))

    def invoke(self, body, cancelled):
        self.calls += 1
        if body["model"] == "wait":
            self.entered.set()
            for _ in range(300):
                if cancelled(0):
                    self.stopped.set()
                    return dict(reason="cancelled")
                time.sleep(0.01)
            raise TimeoutError
        return dict(answer="OK", reason="stop", inputs=7, outputs=1)

    def post(self, model, token=None, *, stream=False):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(conn.close)
        conn.request(
            "POST",
            "/chat/completions",
            json.dumps(dict(model=model, stream=stream)),
            {
                "Authorization": "Bearer " + (token or self.key),
                "Content-Type": "application/json",
            },
        )
        return conn

    def test_stream_reports_slot_and_counts(self):
        self.slot = "cpu-1"
        with self.post("cpu", stream=True).getresponse() as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.getheader("X-PCC-Slot"), self.slot)
            self.assertEqual(response.getheader("Content-Type"), "text/event-stream")
            rows = [line[6:] for line in response.read().splitlines() if line.startswith(b"data: ")]
        self.assertEqual(rows.pop(), b"[DONE]")
        first, finish, stats = map(json.loads, rows)
        self.assertEqual(first["choices"][0]["delta"]["content"], "OK")
        self.assertEqual(finish["choices"][0]["finish_reason"], "stop")
        self.assertEqual(stats["usage"]["total_tokens"], 8)

    def test_only_authenticated_requests_enter_the_session(self):
        self.assertEqual(self.post("cpu", "invalid").getresponse().status, 401)
        self.assertEqual(self.calls, 0)
        with self.post("cpu").getresponse() as response:
            self.assertEqual(response.status, 200)
            data = json.load(response)
        self.assertEqual(data["usage"]["total_tokens"], 8)
        self.assertEqual(data["choices"][0]["message"]["content"], "OK")

    def test_busy_refusal_and_cancellation(self):
        request = self.post("wait")
        self.assertTrue(self.entered.wait(2))
        self.assertEqual(self.post("cpu").getresponse().status, 429)
        self.assertEqual(self.calls, 1)
        request.close()
        self.assertTrue(self.stopped.wait(2))

    def test_private_inventory_never_calls_inference_or_reveals_scope(self):
        self.slot = "cpu-2"
        identity = {"scope":"a"*64, "version":"1234"}
        self.inventory = lambda scope, version: dict(parent=1234, btw=0, branch=998)
        def check(body=identity, key=self.key):
            conn = HTTPConnection("127.0.0.1", self.port, timeout=3)
            self.addCleanup(conn.close)
            conn.request("POST", "/internal/pcc-ram", json.dumps(body), {
                "Authorization": "Bearer " + key, "Content-Type":"application/json"})
            return conn.getresponse()
        self.assertEqual(check(key="other").status, 401)
        self.assertEqual(check(dict(identity, messages=[])).status, 400)
        with check() as reply:
            self.assertEqual(reply.getheader("X-PCC-Slot"), self.slot)
            self.assertEqual(json.load(reply), dict(parent=1234, btw=0, branch=998))
        self.assertEqual(self.calls, 0)
        request = self.post("wait")
        self.assertTrue(self.entered.wait(2))
        self.assertEqual(check().status, 429)
        request.close()
        self.assertTrue(self.stopped.wait(2))
