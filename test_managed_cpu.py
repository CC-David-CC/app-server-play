from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

from research.cpu.managed import ManagedParent, ReadOnlyBranch
from research.cpu.pcc_service import prepare_side, run, side_boundary, terminal_branch, verify


class Sibling:
    def __init__(self, parent):
        self.parent = parent
        self.ids = parent.copy()
        self.n = len(self.ids)

    def fork(self):
        branch = Sibling(self.parent)
        branch.ids = self.ids.copy()
        branch.n = self.n
        return branch

    def step(self, token, predict=True):
        self.ids.append(token)
        self.n += 1
        return 248046 if token == 111 else 111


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

    def test_ram_check_does_not_load_or_keep_cleared_copies_alive(self):
        self.loader.side_effect = lambda path: SimpleNamespace(n=4)
        self.cache.decoder = lambda p: SimpleNamespace(parent=p, n=4, ids=self.ids[:4])
        info = self.slot.stat()
        version = f"{info.st_dev}-{info.st_ino}-{info.st_ctime_ns}-{info.st_size}"
        def probe(key=self.key, stamp=version, suffix=(5,)):
            return self.cache.inventory(key, stamp, list(suffix))
        cold = dict(parent=0, btw=0, branch=0)
        self.assertEqual(probe(), cold)
        self.loader.assert_not_called()
        state, _ = self.get()
        self.assertEqual(probe(), dict(parent=4, btw=0, branch=0))
        side = SimpleNamespace(parent=state.parent, n=5, ids=self.ids)
        self.cache.remember_side(side)
        self.cache.remember_side(SimpleNamespace(parent=state.parent, n=7), readonly=True)
        self.assertEqual(probe(), dict(parent=4, btw=1, branch=3))
        self.assertEqual(probe(suffix=(6,)), dict(parent=4, btw=0, branch=3))
        self.assertEqual(probe("b"*64), cold)
        self.assertEqual(probe(stamp="replaced"), cold)
        self.assertEqual(self.slot.stat().st_mtime_ns, info.st_mtime_ns)
        self.slot.unlink()
        self.assertEqual(probe(), cold)
        self.loader.assert_called_once()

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

    def test_terminal_branch_checks_whole_history_and_separates_the_two_prefixes(self):
        saved = [41, 248046, 23, 24]
        self.loader.side_effect = None
        self.loader.return_value = saved
        self.cache.decoder = Sibling
        info = self.slot.stat()
        version = f"{info.st_dev}-{info.st_ino}-{info.st_ctime_ns}-{info.st_size}"
        plan = ReadOnlyBranch(4, version, saved[1:])

        def ask(token, branch=plan):
            meter = Mock(max_output=128)
            ids = [248046, *[12] * 1010, token]
            output = run(self.cache, meter, self.key, "automatic", ids, lambda _: False,
                         boundary=1015, branch=branch)
            self.assertEqual(output, ([111], "stop"))
            meter.authorize.assert_called_once_with(1016, 128)
            meter.accepted_token.assert_called_with(1016)
            return meter.resume.call_args.args

        self.assertEqual(ask(77), ("local_disk", 4))
        self.assertEqual(self.cache.readonly.ids[-1], 12)
        self.assertIsNone(self.cache.retained[2])
        self.assertEqual(ask(88), ("host_ram", 1015))
        run(self.cache, Mock(max_output=12), self.key, "automatic",
            saved + [30, 31], lambda _: False, boundary=5)
        self.assertEqual(ask(99), ("host_ram", 1015))
        self.assertEqual(self.cache.retained[2].ids, saved + [30])
        for bad in (ReadOnlyBranch(4, version, [248046, 23, 25]),
                    ReadOnlyBranch(4, version, [248046, 24]),
                    ReadOnlyBranch(4, "stale", saved[1:])):
            with self.assertRaises(LookupError):
                ask(77, bad)
            self.assertIsNone(self.cache.readonly)
        with self.assertRaises(ValueError):
            self.cache.restore(self.key, "named", [3, 4], 12, 5, plan)
        with self.assertRaises(LookupError):
            self.cache.restore(self.key, "automatic", [3]*1153, 128, 5, plan)

    def test_reconstructed_prefix_skips_shared_steps_and_rejects_changed_permissions(self):
        parent = [41, 248046, 23, 24]
        shared = [248046, 92, 12]
        self.loader.side_effect = None
        self.loader.return_value = parent + shared
        self.cache.decoder = Sibling
        info = self.slot.stat()
        version = f"{info.st_dev}-{info.st_ino}-{info.st_ctime_ns}-{info.st_size}"
        with closing(sqlite3.connect(self.root / "index.sqlite")) as db, db:
            db.execute("UPDATE copy SET tokens=7")
        proof = dict(move="job", prefix=hashlib.sha256(self.slot.read_bytes()).hexdigest(), shared=3)
        plan = ReadOnlyBranch(4, version, parent[1:], proof)
        with self.assertRaises(LookupError):
            bad = ReadOnlyBranch(4, version, parent[1:], dict(proof, prefix="0"*64))
            self.cache.restore(self.key, "automatic", shared+[101], 10, 7, bad)
        for question in ([101], [102, 103]):
            meter = Mock(max_output=10)
            answer, finish = run(self.cache, meter, self.key, "automatic", shared+question,
                                 lambda _: False, boundary=7, branch=plan)
            self.assertEqual((answer, finish), ([111], "stop"))
            self.assertEqual(meter.resume.call_args.args[1], 7)
            self.assertEqual(meter.progress.call_count, len(question))
            self.assertEqual(meter.side_proof["question"], len(question))
        for broken, boundary in (([248046, 91, 12, 101], 7), (shared+[101], 6)):
            meter = Mock(max_output=10)
            with self.assertRaises(LookupError):
                run(self.cache, meter, self.key, "automatic", broken,
                    lambda _: False, boundary=boundary, branch=plan)
            meter.begin_native.assert_not_called()

    def test_render_readonly_keeps_permission_and_environment_items(self):
        msgs = [
            dict(role="user", content="Initial task"),
            dict(role="assistant", content="READY"),
            dict(role="developer", content="<side_conversation>Rules"),
            dict(role="user", content="Side conversation boundary.\nText only"),
            dict(role="developer", content="Permission update"),
            dict(role="user", content="<environment_context>read-only</environment_context>"),
            dict(role="user", content="First question"),
        ]

        def render(req):
            ids = [1, 248046]
            for msg in req["messages"]:
                ids.extend([2, *msg["content"].encode(), 248046])
            return ids + [3]

        plan = dict(tokens=300, version="v", side=2)
        request = dict(messages=msgs, max_tokens=128)
        ids, boundary, branch = terminal_branch(request, plan, render)
        self.assertEqual(branch.history, render(dict(messages=msgs[:2]))[1:-2])
        self.assertEqual(ids[boundary - 300:], [*b"First question", 248046, 3])
        self.assertEqual(ids[0], 248046)
        altered = dict(request, messages=[*msgs[:-1], dict(role="user", content="Second")])
        other, cut, _ = terminal_branch(altered, plan, render)
        self.assertEqual(other[:cut-300], ids[:boundary-300])
        later = dict(request, messages=[*msgs, dict(role="assistant", content="Answer"),
                                       dict(role="user", content="Follow up")])
        extended, cut, _ = terminal_branch(later, plan, render)
        self.assertEqual(cut, boundary)
        self.assertEqual(extended[:cut-300], ids[:boundary-300])
        for bad in (dict(request, tools=[{}]), dict(request, messages=msgs[:2]),
                    dict(request, chat_template_kwargs={"enable_thinking":True})):
            with self.assertRaises(LookupError):
                terminal_branch(bad, plan, render)

    def test_prepare_exact_branch_environment_once_preserving_btw(self):
        saved = [41, 248046, 23, 24]
        self.loader.side_effect = None
        self.loader.return_value = saved
        self.cache.decoder = Sibling
        info = self.slot.stat()
        version = f"{info.st_dev}-{info.st_ino}-{info.st_ctime_ns}-{info.st_size}"
        plan = dict(tokens=4, version=version)
        branch = ReadOnlyBranch(4, version, saved[1:])
        suffix = [248046] + [12] * 1003
        btw = [12] * 790
        meter = Mock(max_output=1)
        prepare_side(self.cache, meter, self.key, plan, btw, lambda _: False)
        meter.reset_mock()

        def prepare(b=branch, tokens=suffix, cancel=lambda _: False):
            return prepare_side(self.cache, meter, self.key, plan, tokens, cancel, branch=b)

        with self.assertRaises(ValueError):
            prepare(tokens=[12]*1152)
        meter.authorize.assert_not_called()
        self.assertEqual(prepare(), "stop")
        meter.authorize.assert_called_once_with(1008, 1)
        meter.accepted_token.assert_not_called()
        meter.progress.assert_called_with(1008)
        self.assertEqual(self.cache.readonly.ids, saved + suffix)
        self.assertEqual(self.cache.retained[2].ids, saved + btw)
        meter.reset_mock()
        self.assertEqual(prepare(), "duplicate")
        meter.begin_native.assert_not_called()
        meter.resume.assert_not_called()
        meter.progress.assert_not_called()
        meter.close.assert_called_once()
        for tok in (31, 42):
            state, source = self.cache.restore(self.key, "automatic", suffix+[tok], 128, 1008, branch)
            self.assertEqual((source, state.ids), ("host_ram", saved + suffix))
        state, _ = self.cache.restore(self.key, "automatic", suffix[:-1]+[44, 42], 128, 1008, branch)
        self.assertEqual(state.ids, saved)
        checks = iter([False, False, True])
        self.assertEqual(prepare(tokens=[248046, 33, 22], cancel=lambda _: next(checks)), "cancelled")
        self.assertEqual(self.cache.readonly.ids, saved + suffix)
        with self.assertRaises(LookupError):
            prepare(ReadOnlyBranch(4, version, [248046, 23, 1]))
        self.assertIsNone(self.cache.readonly)
        self.slot.write_bytes(b"1234")
        with self.assertRaises(LookupError):
            prepare()

    def test_side_stops_before_the_first_question(self):
        items = [
            dict(role="developer", content="<side_conversation>\nRules"),
            dict(role="user", content="Side conversation boundary.\nMore rules"),
            dict(role="system", content="Model switch"),
        ]
        def render(body):
            return list("".join(m["content"] for m in body["messages"]).encode())
        req = dict(messages=items + [dict(role="user", content="Alpha?")])
        boundary = len(render(dict(messages=items)))
        for _ in range(2):
            ids = render(req)
            self.assertEqual(side_boundary(req, ids, render), boundary)
            self.assertIsNone(side_boundary(req, [0, *ids[1:]], render))
            req["messages"].extend([
                dict(role="assistant", content="Answer"),
                dict(role="user", content="Follow up"),
            ])
        self.assertIsNone(side_boundary(dict(messages=items), [], render))
        self.assertIsNone(side_boundary(dict(messages=items[1:]), [], render))

    def test_side_uses_authorized_prefix_without_reusing_questions(self):
        self.cache.decoder = Sibling
        def ask(question, instructions=(5, 6)):
            meter = Mock(max_output=12)
            ids = [1, 2, 3, 4, *instructions, question]
            output, finish = run(self.cache, meter, self.key, "automatic", ids, lambda _: False, 6)
            self.assertEqual((output, finish), ([111], "stop"))
            self.assertEqual(self.cache.retained[2].ids, ids[:6])
            return meter.resume.call_args.args
        self.assertEqual(ask(7), ("local_disk", 4))
        self.assertEqual(ask(8), ("host_ram", 6))
        self.assertEqual(ask(9), ("host_ram", 6))
        self.assertEqual(ask(7, (5, 10)), ("host_ram", 4))
        self.slot.write_bytes(b"1234")
        self.assertEqual(ask(8, (5, 10)), ("local_disk", 4))
        self.slot.unlink()
        with self.assertRaises(LookupError):
            ask(8)
        self.assertIsNone(self.cache.retained)

    def test_cancel_discards_partial_side(self):
        self.cache.decoder = Sibling
        ids = [1, 2, 3, 4, 5, 6, 7]
        result, reason = run(self.cache, Mock(max_output=12), self.key, "automatic",
                             ids, lambda count: count > 0, 6)
        self.assertEqual(reason, "cancelled")
        self.assertIsNone(self.cache.retained[2])

    def test_explicit_preparation_never_decodes_or_replays(self):
        self.cache.decoder = Sibling
        info = self.slot.stat()
        plan = dict(tokens=4, version=f"{info.st_dev}-{info.st_ino}-{info.st_ctime_ns}-{info.st_size}")
        meter = Mock(max_output=1)
        suffix = [10] * 790
        self.assertEqual(prepare_side(self.cache, meter, self.key, plan, suffix, lambda _: False), "stop")
        meter.authorize.assert_called_once_with(794, 1)
        meter.accepted_token.assert_not_called()
        meter.resume.assert_called_once_with("local_disk", 4)
        meter.progress.assert_called_with(794)
        with self.assertRaises(FileExistsError):
            prepare_side(self.cache, meter, self.key, plan, suffix, lambda _: False)
        state, source = self.cache.restore(self.key, "automatic", [1, 2, 3, 4, *suffix, 7], 128, 794)
        self.assertEqual((state.n, source), (794, "host_ram"))
        self.slot.write_bytes(b"1234")
        with self.assertRaises(LookupError):
            prepare_side(self.cache, meter, self.key, plan, suffix, lambda _: False)
        self.assertIsNone(self.cache.retained)

class SaveTest(unittest.TestCase):
    def test_native_floor_allows_small_save_and_rechecks_free_space(self):
        from research.cpu.save_pool import save

        floor, budget = 16 << 30, 8 << 30
        def write(action, path):
            Path(path).write_bytes(b"new")
            return {"tokens": 4}

        args = ["strata", "--serve", "--session-min-free-mib", "16384"]
        engine = SimpleNamespace(proc=SimpleNamespace(args=args), session_file=Mock(side_effect=write))
        with tempfile.TemporaryDirectory() as root, patch("research.cpu.save_pool.shutil.disk_usage") as usage:
            target = Path(root) / ("a" * 64 + ".slot")
            usage.return_value.free = floor + (1 << 30)
            self.assertEqual(save(engine, target, budget, floor)["tokens"], 4)
            self.assertEqual(target.read_bytes(), b"new")
            target.write_bytes(b"old")
            usage.side_effect = [SimpleNamespace(free=floor + 10), SimpleNamespace(free=floor - 1)]
            with self.assertRaises(ValueError):
                save(engine, target, budget, floor)
            self.assertEqual(list(Path(root).iterdir()), [target])
            self.assertEqual(target.read_bytes(), b"old")
            usage.side_effect = None
            usage.return_value.free = floor
            with self.assertRaises(ValueError):
                save(engine, target, budget, floor)
            self.assertEqual(engine.session_file.call_count, 2)

    def test_missing_weak_or_ambiguous_floor_requires_full_reserve(self):
        from research.cpu.save_pool import save

        flag = "--session-min-free-mib"
        engine = SimpleNamespace(session_file=Mock())
        with tempfile.TemporaryDirectory() as root, patch("research.cpu.save_pool.shutil.disk_usage") as usage:
            usage.return_value.free = 21 << 30
            target = Path(root) / ("b" * 64 + ".slot")
            for opts in ([], [flag], [flag, "0"], [flag, "16383"], [flag, "-1"], [flag, "bad"],
                         [flag, "16384", flag, "0"], [flag, "16384", flag + "=0"]):
                engine.proc = SimpleNamespace(args=["strata", "--serve", *opts])
                with self.subTest(opts=opts), self.assertRaises(ValueError):
                    save(engine, target, 8 << 30, 16 << 30)
            engine.session_file.assert_not_called()
            self.assertFalse(target.exists())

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
