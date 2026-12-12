import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock
from types import SimpleNamespace

from research.cpu.managed import ManagedParent
from research.cpu.pcc_service import run, verify


class ManagedTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.key = "a" * 64
        self.slot = self.root / (self.key + ".slot")
        self.slot.write_bytes(b"1234")
        self.slot.chmod(0o600)
        catalog = self.root / "index.sqlite"
        db = sqlite3.connect(catalog)
        with db:
            db.execute("CREATE TABLE copy(scope,kind,content,tokens)")
            db.execute("INSERT INTO copy VALUES (?,'automatic',?,4)", (self.key, self.key))
            db.execute("INSERT INTO copy VALUES (?,'named',?,4)", (self.key, "b" * 64))
        db.close()
        self.loader = Mock(side_effect=lambda path: [int(c) for c in path.read_text()])
        self.cache = ManagedParent(self.root, catalog, self.loader, lambda ids: SimpleNamespace(
            n=len(ids), ids=ids, step=Mock(side_effect=[111, 248046])))
        self.ids = [1, 2, 3, 4, 5]

    def get(self, key=None, kind="automatic"):
        return self.cache.restore(key or self.key, kind, self.ids, 12)

    def test_signed_body(self):
        body = dict(messages=[], model="test", max_tokens=12)
        tag = hashlib.sha256(json.dumps(body, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
        body["prompt_cache_key"] = f"pcc-read-v1.{self.key}.automatic.{tag}"
        self.assertEqual(verify(dict(body), "test", 12), (self.key, "automatic"))
        for change in (dict(messages=[{}]), dict(max_tokens=13), dict(prompt_cache_key="")):
            with self.assertRaises(ValueError):
                verify(dict(body, **change), "test", 12)

    def test_siblings_reload_and_clear(self):
        first, source = self.get()
        self.assertEqual(source, "local_disk")
        second, source = self.get()
        self.assertEqual(source, "host_ram")
        self.assertIsNot(first, second)
        self.loader.assert_called_once()
        self.slot.write_bytes(b"1234")
        self.assertEqual(self.get()[1], "local_disk")
        self.slot.unlink()
        with self.assertRaises(FileNotFoundError):
            self.get()
        self.assertIsNone(self.cache.retained)

    def test_identity_kind_and_prefix(self):
        with self.assertRaises(LookupError):
            self.get("d" * 64)
        with self.assertRaises(ValueError):
            self.get("../wrong")
        with self.assertRaises(FileNotFoundError):
            self.get(kind="named")
        self.loader.assert_not_called()
        self.slot.rename(self.root / ("b"*64 + ".slot"))
        self.assertEqual(self.get(kind="named")[1], "local_disk")
        self.ids[2] = 7
        with self.assertRaises(LookupError):
            self.get(kind="named")

    def test_refuse_unsafe_or_locked_files(self):
        fd = os.open(self.root, os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                self.get()
        finally:
            os.close(fd)
        self.slot.chmod(0o644)
        with self.assertRaises(ValueError):
            self.get()
        self.slot.chmod(0o600)
        link = self.root / "other"
        os.link(self.slot, link)
        with self.assertRaises(ValueError):
            self.get()
        self.slot.unlink()
        self.slot.symlink_to(link)
        with self.assertRaises(ValueError):
            self.get()
        self.loader.assert_not_called()

    def test_meter_and_cancel(self):
        meter = Mock(max_output=12)
        def ask(cancel):
            return run(self.cache, meter, self.key, "automatic", self.ids, cancel)
        self.assertEqual(ask(lambda _: False), ([111], "stop"))
        meter.resume.assert_called_once_with("local_disk", 4)
        self.assertEqual(meter.accepted_token.call_count, 2)
        meter.reset_mock()
        self.assertEqual(ask(lambda n: n > 0)[1], "cancelled")
        meter.resume.assert_called_once_with("host_ram", 4)
        self.assertTrue(meter.close.call_args.args[-1])
        meter.reset_mock()
        self.ids[0] = 11
        with self.assertRaises(LookupError):
            ask(lambda _: False)
        meter.close.assert_called_once()
        meter.resume.assert_not_called()
        meter.begin_native.assert_not_called()

    def test_no_cold_or_unbounded_prefill(self):
        for ids in (self.ids[:4], self.ids + [0]*1024):
            with self.assertRaises((ValueError, LookupError)):
                self.cache.restore(self.key, "automatic", ids, 12)
        self.loader.assert_not_called()

class SaveTest(unittest.TestCase):
    def test_private_pool_replacement_eviction_and_failure(self):
        from research.cpu.save_pool import save

        def write(action, path):
            Path(path).write_bytes(b"xyz")
            return {"tokens": 4}

        engine = SimpleNamespace(session_file=write)
        with tempfile.TemporaryDirectory() as root:
            a, b, c = [Path(root)/(ch*64 + ".slot") for ch in "abc"]
            save(engine, a, 6, 0)
            save(engine, b, 6, 0)
            os.utime(a, (1, 1))
            save(engine, c, 6, 0)
            self.assertFalse(a.exists())
            self.assertEqual(b.read_bytes(), b"xyz")
            with self.assertRaises(ValueError):
                save(engine, b, 2, 0)
            self.assertEqual(sorted(Path(root).iterdir()), [b, c])
            self.assertEqual(c.stat().st_mode & 0o777, 0o600)
