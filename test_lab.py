import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import journal
from fleet import metrics
from move_quote import quote
from portable import select
from research.checkpoints import Resident, Store
from research.cpu.local_cache import LocalCache
from workspace import flatten


class Checkpoints(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.profile = dict(
            engine="PCC",
            format="STRSESS-1",
            passes=2,
            adapter="a",
            coda="universal",
            kv="int8",
            context=16384,
            mtp=True,
            weights=["w"],
            builds=["b"],
            owner="a",
        )
        self.cache = Store(self.root, self.profile, budget=24, floor=0)

    def save(self, ids):
        def write(name):
            (self.root / name).write_bytes(b"STRSESS\x01\x01\0\0\0")
            return dict(n_written=12, n_saved=len(ids))

        return self.cache.save("gpu", ids, write, 12)

    def test_longest_restart_eviction_and_owner(self):
        self.save([1])
        self.save([1, 2])
        fresh = Store(self.root, self.profile)
        ack = lambda _: dict(n_read=12, n_restored=2)
        self.assertEqual(fresh.restore([1, 2, 3], ack)["length"], 2)
        self.assertIsNone(fresh.restore([0, 2], self.fail))
        self.assertIsNone(fresh.restore([1, 2], self.fail, "cpu"))
        for field in ("owner", "builds", "weights", "adapter"):
            changed = Store(self.root, {**self.profile, field: "other"})
            self.assertIsNone(changed.restore([1, 2, 3], self.fail))
        self.save([9])
        self.assertIsNone(self.cache.restore([1], self.fail))
        self.assertEqual(len(list(self.cache.entries())), 2)

    def test_automatic_sibling_and_owner_isolation(self):
        def cache(owner="user", profile="cuda"):
            return LocalCache(self.root, owner, profile, floor=0)

        def write(path):
            path.write_bytes(b"STRSESS\x01\x01\0\0\0")
            return 4, 12

        def longer(path):
            write(path)
            return 6, 12

        cache().record("gpu", [1, 2, 3, 4], write)
        cache().record("cpu", [1, 2, 3, 4, 5, 6], longer)
        branch = [1, 2, 3, 4, 5, 6, 7]
        sibling = [1, 2, 3, 4, 5, 0, 7]
        self.assertEqual(
            cache().resume(branch, lambda path: (6, 12), minimum=4)["writer"], "cpu"
        )
        self.assertEqual(
            cache().resume(sibling, lambda path: (4, 12), minimum=4)["writer"], "gpu"
        )
        for store, ids, n in [
            (cache("other"), branch, 4),
            (cache(profile="hip"), branch, 4),
            (cache(), sibling, 5),
        ]:
            with self.assertRaises(LookupError):
                store.resume(ids, self.fail, minimum=n)

    def test_resident_is_bound_to_verified_parent(self):
        self.save([1])
        retained = Resident()
        image = object()

        def read(name, parent):
            self.assertIsNone(parent)
            return dict(n_restored=1, n_read=12, parent=image)

        def warm(name, parent):
            self.assertIs(parent, image)
            return dict(n_restored=1, n_read=0)

        self.cache.restore([1, 2], read, resident=retained)
        with patch("research.checkpoints.checksum", side_effect=AssertionError):
            self.cache.restore([1, 3], warm, resident=retained)
            for field in ("owner", "builds", "weights", "adapter"):
                changed = Store(self.root, {**self.profile, field: "other"})
                self.assertIsNone(changed.restore([1], self.fail, resident=retained))
            self.assertIsNone(self.cache.restore([2], self.fail, resident=retained))
            self.assertIsNone(
                self.cache.restore([1], self.fail, "cpu", resident=retained)
            )
        # Replacing a file with identical bytes still requires verification.
        self.save([1])
        self.cache.restore([1], read, resident=retained)
        self.save([2])
        self.save([3])
        self.assertIsNone(self.cache.restore([1], self.fail, resident=retained))

    def test_resident_rejects_changed_file(self):
        self.cache.budget = 100

        def save(name):
            (self.root / name).write_bytes(b"STRSESS\x01\x01\0\0\0a")
            return dict(n_written=13, n_saved=1)

        self.cache.save("gpu", [1], save, 13)
        resident = Resident()

        def read(name, parent):
            return dict(n_read=13, n_restored=1, parent=object())

        self.cache.restore([1], read, resident=resident)
        slot = next(self.root.glob("*.slot"))
        slot.write_bytes(slot.read_bytes()[:-1] + b"b")
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.cache.restore([1], self.fail, resident=resident)
        self.cache.save("gpu", [1], save, 13)

        def changed(name, parent):
            path = self.root / name
            path.write_bytes(path.read_bytes() + b"x")
            return read(name, parent)

        with self.assertRaisesRegex(ValueError, "changed"):
            self.cache.restore([1], changed, resident=resident)
        self.assertIsNone(resident.parent)

    def test_resident_limit_and_partial(self):
        self.save([1])
        resident = Resident(limit=11)
        self.cache.restore(
            [1], lambda _: dict(n_read=12, n_restored=1), resident=resident
        )
        self.assertIsNone(resident.parent)
        resident = Resident()
        with self.assertRaisesRegex(ValueError, "Partial"):
            self.cache.restore(
                [1],
                lambda *_: dict(n_read=11, n_restored=1, parent=object()),
                resident=resident,
            )
        self.assertIsNone(resident.parent)

    def test_pin(self):
        self.save([1])
        slot = next(self.root.glob("*.slot"))
        with self.cache.pin(slot):
            self.save([2])
            self.save([3])
            self.assertTrue(slot.exists())
            with self.assertRaises(BlockingIOError):
                self.save([1])
            other = next(p for p in self.root.glob("*.slot") if p != slot)
            with self.cache.pin(other), self.assertRaises(BlockingIOError):
                self.save([4])
            self.assertTrue(other.exists())
        self.save([1])

    def test_corruption_and_short_restore(self):
        self.save([1])
        with self.assertRaises(ValueError):
            self.cache.restore([1], lambda _: dict(n_read=12, n_restored=0))
        next(self.root.glob("*.slot")).write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.cache.restore([1], self.fail)

    def test_failed_publication(self):
        def fail(name):
            (self.root / name).write_bytes(b"bad")
            raise OSError("interrupted")

        with self.assertRaises(OSError):
            self.cache.save("gpu", [1], fail, 12)
        self.assertFalse(list(self.root.glob("*.part")))
        self.assertFalse(list(self.cache.entries()))


class Transfers(unittest.TestCase):
    def test_preparation_cap(self):
        from research.cpu.prepare_cost import minimum_restore

        for count in (100, 8306, 320000):
            for restore, evaluated in [(60, 2000), (190, 1050), (0, 500)]:
                for cap in (1, 2032, 2033, 2500, 2400000):
                    n = minimum_restore(count, cap, restore, evaluated)

                    def price(reused):
                        return (
                            (count - reused) * evaluated + reused * restore + 999
                        ) // 1000

                    if n <= count:
                        self.assertLessEqual(price(n), cap)
                    if n > 0:
                        self.assertGreater(price(min(n - 1, count)), cap)
        for bad in (0, -1, 1.3, True, 2400001):
            with self.assertRaises(ValueError):
                minimum_restore(100, bad, 100, 200)

    def test_receipt(self):
        from research.meter.proof import signature, verified
        from uuid import uuid4

        args = [b"a" * 32, str(uuid4()), "A", "B", 90, "ab" * 32]
        proof = signature(*args)
        self.assertTrue(verified(*args, proof))
        for i, alt in enumerate([b"b" * 32, str(uuid4()), "C", "D", 91, "bc" * 32]):
            changed = args.copy()
            changed[i] = alt
            self.assertFalse(verified(*changed, proof))

    def test_payload(self):
        from io import BytesIO
        from research.stream_state import rebuild

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "parent"
            path.write_bytes(b"abcde")
            out = BytesIO()
            self.assertEqual(rebuild(BytesIO(b"AXY"), out, path, [(1, 1, 3)], 6), 3)
            self.assertEqual(out.getvalue(), b"AbcdXY")
            with self.assertRaises(ValueError):
                rebuild(BytesIO(b"AX"), BytesIO(), path, [(1, 1, 3)], 6)


class Tree(unittest.TestCase):
    def test_turns(self):
        def thread(tid, ids, parent=None):
            return dict(
                id=tid,
                model="gpu",
                updatedAt=5,
                forkedFromId=parent,
                turns=[
                    dict(id=i, completedAt=5, items=[], status="completed") for i in ids
                ],
            )

        data = {
            "root": thread("root", "ab"),
            "fork": thread("fork", "acd", "root"),
            "prep": thread("prep", "ae", "root"),
        }
        self.assertEqual([t["id"] for _, t, _ in flatten(data)], list("acdeb"))
        self.assertEqual(len(select(data["root"], "a", ["a"])), 1)
        with self.assertRaises(ValueError):
            select(data["root"], "a", ["b", "a"])
        ctx = journal.journal
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(journal, "journal", lambda: ctx(Path(d))),
        ):
            journal.index(data)
            with journal.journal() as db:
                for turn, worker in [("c", "gpu"), ("d", "followup"), ("e", "prep")]:
                    db.execute(
                        "UPDATE turns SET usage=? WHERE turn=?",
                        (json.dumps(dict(workers=[worker], cc=1, elapsed_ms=1)), turn),
                    )
                db.execute(
                    "INSERT INTO preparation(parent,anchor,cpu,child,started) VALUES('root','a','cpu','prep',0)"
                )
            result = journal.recommend("root", "a")
            self.assertIn("here: gpu", result)
            self.assertNotIn("here: prep", result)
            self.assertNotIn("followup", result)

    def test_quote(self):
        self.assertEqual(quote("A", "A", 5829874588)["transfer_cc"], 0)
        for n, cc in [
            (0, 0),
            (1048576, 1),
            (1048577, 2),
            (5829874588, 5560),
            (93552660, 90),
        ]:
            self.assertEqual(quote("A", "B", n)["transfer_cc"], cc)
        for n in [-1, 2.5, True, 1 << 37]:
            with self.assertRaises(ValueError):
                quote("A", "B", n)

    def test_metrics(self):
        self.assertEqual(
            metrics(dict(resident=40, host_ram=15, local_disk=44, evaluated=1)),
            dict(input_tokens=100, reused=99, reuse_pct=99.0),
        )


if __name__ == "__main__":
    unittest.main()
