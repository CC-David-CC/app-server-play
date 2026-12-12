"""Storage and authenticated loopback tests using small synthetic records."""
import hashlib
import hmac
import io
import json
from contextlib import ExitStack, closing
from http.client import HTTPConnection
from pathlib import Path
import secrets
import sqlite3
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import uuid

from research.cpu.http_worker import serve
from research.cpu.managed import ManagedParent
from research.cpu.replica import Replicas, version


def sign(key, purpose, content):
    return hmac.digest(key, json.dumps([purpose, content], separators=(",", ":"),
                                       sort_keys=True).encode(), "sha256").hex()


class TestTransfer(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.pool = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.key = secrets.token_bytes(32)
        self.scope = secrets.token_hex(32)
        self.data = b"test" * 300000
        self.path = self.pool / (self.scope + ".slot")
        self.p = dict(scope=self.scope, job=str(uuid.uuid4()), profile="cuda", tokens=137,
                      bytes=len(self.data), sha=hashlib.sha256(self.data).hexdigest())
        self.cache = ManagedParent(self.pool, self.pool / "gpu.sqlite", None, None)
        self.service = Replicas(self.cache, self.key, "p4", 4 << 20, 0, self.verify)

    def verify(self, path, profile, n):
        self.assertEqual((Path(path).read_bytes(), profile, n), (self.data, "cuda", 137))

    def receive(self):
        return self.service.receive(self.p, io.BytesIO(self.data))["version"]

    def test_delta_requires_exact_local_parent_and_publishes_only_verified_child(self):
        from research import ranges

        stamp = self.receive()
        full, part = self.pool / "child", self.pool / "part"
        full.write_bytes(self.data + b"new instructions")
        with patch.object(ranges, "plan", return_value=[[0, 0, len(self.data)]]):
            ranges.save(self.path, full, part)
        raw = part.read_bytes()
        meta = dict(base_scope=self.scope, base_version=stamp, base=137, base_sha=self.p["sha"],
                    full=full.stat().st_size, prefix=hashlib.sha256(full.read_bytes()).hexdigest())
        order = dict(self.p, scope=secrets.token_hex(32), job=str(uuid.uuid4()), tokens=140,
                     delta=meta, bytes=len(raw), sha=hashlib.sha256(raw).hexdigest())
        for name, value in (("base_version","stale"),("base_sha","0"*64),("prefix","0"*64),
                             ("full",meta["full"]+1),("base",136)):
            with self.assertRaises(ValueError):
                self.service.receive(dict(order,delta=dict(meta,**{name:value})),io.BytesIO(raw))
            self.assertFalse((self.pool/(order["scope"]+".slot")).exists())
        self.service.verify = lambda name,profile,n: self.assertEqual(
            (Path(name).read_bytes(),profile,n),(full.read_bytes(),"cuda",140))
        receipt = self.service.receive(order, io.BytesIO(raw))
        self.assertTrue(receipt["accepted"])
        self.assertEqual(self.service.state("resolve",order,None), receipt)
        self.assertEqual(self.service.local(order["scope"])[0].read_bytes(), full.read_bytes())
        self.assertEqual(self.path.read_bytes(), self.data)
        self.assertFalse(list(self.pool.glob(".pcc-incoming-*")))

    def test_pin_survives_replacement_shared_release_and_expiry(self):
        stamp = self.receive()
        pin = dict(self.p, version=stamp, expires=int(time.time())+90)
        self.service.pin(pin)
        second = dict(pin, job=str(uuid.uuid4()))
        self.service.pin(second)
        self.assertEqual(len(list(self.pool.glob(".pcc-pin-*.slot"))), 1)
        self.path.unlink()
        self.path.write_bytes(b"different")
        self.service.pin(pin, release=True)
        path, n, profile = self.service.pinned(self.scope, stamp)
        self.assertEqual((path.read_bytes(),n,profile), (self.data,137,"cuda"))
        with patch("time.time", return_value=pin["expires"]+1):
            self.service.collect()
        self.assertFalse(path.exists())
        self.assertIsNone(self.service.pinned(self.scope, stamp))
        self.assertEqual(self.path.read_bytes(), b"different")

    def test_pin_fails_closed(self):
        stamp = self.receive()
        pin = dict(self.p, version=stamp, expires=int(time.time())+60)
        for change in (dict(expires=0),dict(version="wrong"),dict(profile="p4"),dict(tokens=5)):
            with self.assertRaises(ValueError):
                self.service.pin(dict(pin,**change))
        self.assertFalse(list(self.pool.glob(".pcc-pin-*.slot")))

    def test_delivery_recovery_and_exact_removal(self):
        stamp = self.receive()
        self.assertEqual(self.cache.entry(self.scope, "automatic"), (self.path,137))
        self.assertEqual(self.service.local(self.scope)[2], "cuda")
        with self.assertRaises(LookupError):
            self.cache.entry(self.scope, "automatic", original=True)
        with self.assertRaises(LookupError):
            self.cache.entry(self.scope, "named")
        with self.assertRaises(ValueError):
            self.receive()
        with self.assertRaises(ValueError):
            self.service.state("clear", self.p, "stale")
        reopened = Replicas(self.cache, self.key, "p4", 4<<20, 0, self.verify)
        self.assertEqual(reopened.state("resolve", self.p, ""), {"accepted":True, "version":stamp})
        self.assertEqual(reopened.state("clear", self.p, stamp)["removed"], len(self.data))
        self.assertFalse(self.path.exists())
        self.assertTrue(reopened.state("resolve", self.p, "")["accepted"])
        with self.assertRaises(ValueError):
            self.receive()

    def test_failed_or_partial_copy_and_late_retry(self):
        for content in (self.data[:-1], b"?"*len(self.data)):
            with self.assertRaises(ValueError):
                self.service.receive(self.p, io.BytesIO(content))
            self.assertFalse(self.path.exists())
        self.assertFalse(list(self.pool.glob(".pcc-incoming-*")))
        self.assertFalse(self.service.state("resolve", self.p, "")["accepted"])
        with self.assertRaises(ValueError):
            self.receive()

    def test_replacement_and_eviction(self):
        stamp = self.receive()
        self.path.unlink()
        self.path.write_bytes(self.data)
        self.path.chmod(0o600)
        with self.assertRaises(ValueError):
            self.service.state("clear", self.p, stamp)
        with self.assertRaises(ValueError):
            self.cache.entry(self.scope, "automatic")
        self.path.unlink()
        self.assertFalse(self.service.state("status", self.p, stamp)["present"])

    def test_bounded_import_lru(self):
        self.service.import_lru = True
        self.service.budget = 2 * len(self.data)
        first = self.receive()
        second = dict(self.p, scope=secrets.token_hex(32), job=str(uuid.uuid4()))
        stamp = self.service.receive(second, io.BytesIO(self.data))["version"]
        third = dict(self.p, scope=secrets.token_hex(32), job=str(uuid.uuid4()))
        self.assertTrue(self.service.preflight(third)["fits"])
        self.assertTrue(self.path.exists())
        with self.service.database() as db:
            self.service.touch(db, self.scope)
        self.service.receive(third, io.BytesIO(self.data))
        self.assertTrue(self.service.state("status",self.p,first)["present"])
        self.assertFalse(self.service.state("status",second,stamp)["present"])
        self.assertTrue(self.service.state("resolve",second,stamp)["accepted"])

    def test_lru_preserves_pins_base_and_unknown_files(self):
        self.service.import_lru = True
        self.service.budget = 3 * len(self.data)
        stamp = self.receive()
        pin = dict(self.p, version=stamp, expires=int(time.time())+90)
        self.service.pin(pin)
        foreign = self.pool / (secrets.token_hex(32)+".slot")
        foreign.write_bytes(self.data)
        with self.assertRaises(ValueError):
            self.service.preflight(dict(self.p,scope=secrets.token_hex(32)))
        self.service.pin(pin,release=True)
        with self.assertRaises(ValueError):
            self.service.preflight(dict(self.p,bytes=2*len(self.data)))
        self.assertTrue(self.path.exists())
        self.assertEqual(foreign.read_bytes(),self.data)

    def test_space_limits_and_native_failure(self):
        self.service.floor = 1<<62
        with self.assertRaises(ValueError):
            self.receive()
        self.service.floor = 0
        self.service.budget = len(self.data)-1
        with self.assertRaises(ValueError):
            self.receive()
        self.service.budget += 1
        def rejected(*args):
            raise ValueError("bad checksum")
        self.service.verify = rejected
        with self.assertRaises(ValueError):
            self.receive()
        self.assertFalse(self.path.exists())

    def test_loopback_requires_both_signatures_and_exact_length(self):
        self.stack.enter_context(patch.dict(sys.modules, worker_meter=SimpleNamespace(sign=sign)))
        token = secrets.token_hex(32)
        session = SimpleNamespace(slot="slot", replicas=self.service)
        port = self.stack.enter_context(serve(session, 0, token))

        def post(op, p, data=b"", key=None, age=0):
            raw = json.dumps([int(time.time()) - age, secrets.token_hex(32), op, p, ""])
            headers = {"Authorization":"Bearer "+token, "PCC-Transfer":raw,
                       "PCC-Signature":sign(key or self.key, "pcc-transfer-v1", raw)}
            conn = HTTPConnection("127.0.0.1", port, timeout=4)
            self.addCleanup(conn.close)
            conn.request("POST","/internal/pcc-transfer",data,headers)
            r = conn.getresponse()
            buf = r.read()
            if r.status != 200:
                return r.status
            if op == "export":
                return buf
            obj = json.loads(buf)
            self.assertEqual(obj["signature"], sign(self.key,"pcc-transfer-reply-v1",[raw,obj["result"]]))
            return obj["result"]

        self.assertEqual(post("resolve",self.p,key=b"?"),409)
        self.assertEqual(post("resolve",self.p,age=90),409)
        self.assertEqual(post("capacity",dict(self.p,scope="../other")),409)
        self.assertEqual(post("receive",self.p,b"tiny"),409)
        self.assertTrue(post("receive",self.p,self.data)["accepted"])
        self.assertTrue(post("resolve",self.p)["accepted"])
        src = "b"*64
        with closing(sqlite3.connect(self.cache.catalogs[0])) as db, db:
            db.execute("create table copy(scope,kind,content,tokens)")
            db.execute("insert into copy values (?,'automatic',?,137)",(src,src))
        file = self.pool/(src+".slot")
        file.write_bytes(self.data)
        file.chmod(0o600)
        self.service.profile = "cuda"
        p = dict(scope=src,tokens=137,bytes=len(self.data),version=version(file.stat()),profile="cuda")
        self.assertEqual(post("describe",p),{"sha":self.p["sha"]})
        self.assertEqual(post("export",p),self.data)
        self.assertEqual(post("export",dict(p,scope=self.scope)),409)
