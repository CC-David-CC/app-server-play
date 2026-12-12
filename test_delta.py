"""Small disk fixtures for the private checkpoint catalog and range encoding."""

from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch
from research.checkpoints import Store, reference
from research.cpu.local_cache import LocalCache, profile
from research import ranges


class Families(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.identity = profile("private", "cuda")
        self.store = Store(self.path, self.identity, budget=20, floor=0)
        self.ids = [1, 2, 3, 4]
        self.base = reference(self.full(self.ids))

    def full(self, ids):
        def write(name):
            (self.path / name).write_bytes(b"STRSESS\x01\x01\0\0\0base")
            return dict(n_written=16, n_saved=len(ids))

        return self.store.save("gpu", ids, write, 16)

    def branch(self, token):
        def write(name, root):
            self.assertTrue(root.is_file())
            (self.path / name).write_bytes(bytes([token, 42]))
            return dict(n_written=2, n_saved=5, encoding="cpu-v1")

        return self.store.save("cpu", self.ids + [token], write, 2, base=self.base)

    def test_restart_siblings_and_owner(self):
        a = self.branch(5)
        b = self.branch(6)
        self.assertEqual(reference(a), reference(b))
        for i in [6, 5]:
            fresh = Store(self.path, self.identity)

            def expand(root, slot, record):
                self.assertEqual(root.read_bytes()[-4:], b"base")
                self.assertEqual(slot.read_bytes(), bytes([i, 42]))
                return 5

            tokens = self.ids + [i]
            self.assertEqual(
                fresh.restore(tokens, self.fail, expand=expand)["length"], 5
            )
            other = Store(self.path, profile("other", "cuda"), floor=0)
            self.assertIsNone(other.restore(tokens, self.fail, expand=self.fail))
            with self.assertRaises(LookupError):
                other.save("cpu", tokens, self.fail, 2, base=self.base)
            with self.assertRaises(ValueError):
                fresh.restore(tokens, self.fail, expand=lambda *_: 4)

    def test_budget_respects_dependencies(self):
        self.branch(5)
        self.branch(6)
        with self.assertRaises(BlockingIOError):
            self.full(self.ids)
        self.branch(7)
        entries = list(self.store.entries())
        self.assertEqual(sorted(x[2]["size"] for x in entries), [2, 2, 16])
        leaf = next(s for _, s, _ in entries if s.suffix == ".delta")
        with self.store.pin(leaf), self.assertRaises(BlockingIOError):
            self.full([8, 9, 10, 11])
        self.assertEqual(len(list(self.store.entries())), 3)
        self.full([8, 9, 10, 11])
        self.assertEqual(len(list(self.store.entries())), 1)

    def test_damaged_root_or_leaf(self):
        self.branch(5)
        ids = self.ids + [5]
        for ext in ["delta", "slot"]:
            file = next(self.path.glob("*." + ext))
            old = file.read_bytes()
            file.write_bytes(old[:-1] + b"!")
            with self.assertRaisesRegex(ValueError, "integrity"):
                self.store.restore(ids, self.fail, expand=self.fail)
            file.write_bytes(old)
        next(self.path.glob("*.slot")).unlink()
        with self.assertRaises(LookupError):
            self.store.restore(ids, self.fail, expand=self.fail)

    def test_wrong_parent_and_interrupted_write(self):
        with self.assertRaises(ValueError):
            self.store.save("cpu", [5, 4, 3, 2, 1], self.fail, 2, base=self.base)
        with self.assertRaises(ValueError):
            self.store.save(
                "cpu",
                self.ids + [5],
                self.fail,
                2,
                base=dict(self.base, sha256="0" * 64),
            )

        def interrupted(name, root):
            (self.path / name).write_bytes(b"xx")
            raise OSError("interrupted")

        with self.assertRaises(OSError):
            self.store.save("cpu", self.ids + [5], interrupted, 2, base=self.base)
        self.assertEqual(len(list(self.store.entries())), 1)
        self.assertFalse(list(self.path.glob("*.part")))


class StorageMode(unittest.TestCase):
    def test_switch_affects_new_saves_only(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            os.environ.pop("PCC_TEST_DELTA", None)

            def cache():
                return LocalCache(tmp, "private", "cuda", floor=0)

            ids = [1, 2, 3, 4]

            def snapshot(path):
                path.write_bytes(bytes.fromhex("535452534553530101000000") + b"root")
                return 4, 16

            compact = cache()
            self.assertTrue(compact.compact)
            compact.record("gpu", ids, snapshot)
            compact.resume(ids + [5], lambda path: (4, 16), minimum=4)

            def child(path):
                path.write_bytes(bytes.fromhex("535452534553530101000000") + b"leaf")
                return 5, 16

            with patch("ranges.plan", return_value=[[0, 0, 12]]):
                record = compact.record("gpu", ids + [5], child)
            self.assertIn("base", record)
            os.environ["PCC_TEST_DELTA"] = "0"
            full = cache()
            self.assertFalse(full.compact)

            def read(path):
                self.assertTrue(path.read_bytes().endswith(b"leaf"))
                return 5, 16

            full.resume(ids + [5, 6], read, minimum=5)

            def independent(path):
                path.write_bytes(bytes.fromhex("535452534553530101000000") + b"full")
                return 6, 16

            record = full.record("gpu", ids + [5, 6], independent)
            self.assertNotIn("base", record)
            self.assertEqual(len(list(Path(tmp).glob("*.delta"))), 1)
            os.environ["PCC_TEST_DELTA"] = "1"

            def read_full(path):
                self.assertTrue(path.read_bytes().endswith(b"full"))
                return 6, 16

            cache().resume(ids + [5, 6, 7], read_full, minimum=6)
            os.environ["PCC_TEST_DELTA"] = "typo"
            with self.assertRaises(ValueError):
                cache()


class Ranges(unittest.TestCase):
    def test_copy_only_equal_ranges_and_reject_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, full, part, restored = [
                Path(tmp) / name for name in ("a", "b", "p", "r")
            ]
            root.write_bytes(b"AAAAABBBBB")
            full.write_bytes(b"1AAAAA2BBxBB3")
            with patch.object(ranges, "plan", return_value=[[1, 0, 5], [7, 5, 5]]):
                ranges.save(root, full, part)
            self.assertIn(b"BBxBB", part.read_bytes())
            ranges.restore(root, part, restored)
            self.assertEqual(full.read_bytes(), restored.read_bytes())
            restored.unlink()
            root.write_bytes(b"zAAAABBBBB")
            with self.assertRaisesRegex(ValueError, "reconstruction"):
                ranges.restore(root, part, restored)
            part.write_bytes(part.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                ranges.restore(root, part, restored)
