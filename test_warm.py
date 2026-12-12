"""Offline checks for CPU preparation consent, accounting and branch identity."""

from argparse import Namespace
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import warm
from journal import journal, recommend, reconcile_preparations


def chat(anchor="a", source="cli"):
    return {
        "id": "parent",
        "source": source,
        "modelProvider": "ncodex_webos",
        "turns": [{"id": anchor, "items": [], "status": "completed"}],
    }


@asynccontextmanager
async def session(_, socket=None, program=None):
    yield None


class Warming(IsolatedAsyncioTestCase):
    def setUp(self):
        self.dest = "qwen4-test-cpu"
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(warm, "journal", lambda: journal(self.root)))
        self.enterContext(patch("builtins.print"))
        self.enterContext(patch.object(warm, "session", session))
        self.enterContext(patch.object(warm.asyncio, "sleep"))
        self.enterContext(
            patch.object(
                warm,
                "usage",
                return_value={
                    "workers": ["qwen4-test-gpu"],
                    "accepted": 4,
                    "resident": 0,
                    "host_ram": 0,
                    "local_disk": 0,
                    "evaluated": 8200,
                },
            )
        )
        self.enterContext(patch.object(warm, "helper", side_effect=self.api))
        self.paid = []
        self.args = Namespace(
            socket=None,
            thread="parent",
            once=True,
            turn=None,
            max_input=10000,
            max_chars=100000,
            ttl=3600,
            max_cc=None,
            fork_ready=False,
            count=1,
            seconds=60,
        )

    async def api(self, *parts):
        if parts == ("models", "--json"):
            return [{"id": self.dest}]
        self.assertEqual(parts[:3], ("prepare-cpu", "parent", "--turn"))
        row = {
            "model": self.dest,
            "ram_cc": 576,
            "disk_cc": 875,
            "hold_cc": 3266,
            "thread": "parent",
            "turn": parts[3],
            "saved_tokens": 8537,
            "branch": dict(max_new_tokens=1151, saved_tokens=8537, hold_cc=3392,
                           disk_cc=1001, ram_cc=702, quote="a" * 64),
        }
        if "--max-cc" not in parts:
            return dict(row, action="quote-cpu")
        self.paid.append((parts[3], int(parts[5])))
        if parts[3] == "duplicate":
            return dict(row, action="already-prepared", charged_cc=0)
        receipt = {
            "thread": "new",
            "turn": "order",
            "workers": [self.dest],
            "cc": 875,
            "resident": 0,
            "local_disk": 8537,
            "host_ram": 0,
            "accepted": 0,
            "evaluated": 790,
            "elapsed_ms": 127010,
        }
        return dict(row, action="prepared", charged_cc=875, receipt=receipt)

    async def run_watcher(self, *threads):
        with patch.object(warm, "read_thread", side_effect=threads):
            await warm.watch(self.args)

    async def test_quote_and_low_cap_never_send_paid_request(self):
        self.args.once = False
        await self.run_watcher(chat())
        self.args.once = True
        self.args.max_cc = 3265
        await self.run_watcher(chat())
        self.assertEqual(self.paid, [])

    async def test_branch_quote_is_distinct_and_cap_covers_the_maximum(self):
        self.args.branch = True
        with patch.object(warm, "branch") as fork:
            await self.run_watcher(chat())
            self.args.max_cc = 3391
            await self.run_watcher(chat())
            self.args.max_cc = 3392
            with self.assertRaises(ValueError):
                await self.run_watcher(chat(source="vscode"))
            fork.assert_not_called()
        with patch.object(warm, "helper", return_value={"action":"quote-cpu", "thread":"parent", "turn":"a"}):
            with self.assertRaisesRegex(ValueError, "bounded"):
                await warm.quote("parent", "a", saved_branch=True)
        self.assertEqual(self.paid, [])

    async def test_branch_and_btw_have_independent_cooldowns_and_verified_receipts(self):
        self.args.max_cc = 3392
        await self.run_watcher(chat())
        self.assertEqual(len(self.paid), 1)
        client = AsyncMock()
        parent = dict(chat(), cwd=".")
        receipt = dict(requests=1, completed=1, pending=0, workers=[self.dest], cc=949,
                       accepted=0, resident=0, local_disk=8537, host_ram=0, evaluated=1002,
                       elapsed_ms=166000)

        async def answer(c, child, prompt, started):
            self.assertEqual(prompt, "Prepare the saved CPU branch.")
            started("tid")
            return "tid", "PCC branch prepared."

        gpu = await warm.usage("parent", "a")
        with (
            patch.object(warm, "branch", return_value="prep") as fork,
            patch.object(warm, "run", side_effect=answer) as run,
            patch.object(warm, "usage", side_effect=[gpu, receipt, gpu]),
        ):
            async def once():
                return await warm.prepare(parent, 10000, 100000, 3600, max_cc=3392,
                                          saved_branch=True, client=client)
            self.assertEqual(await once(), 949)
            self.assertIsNone(await once())
            fork.assert_awaited_once_with(client, ".", self.dest, "parent", "a", side=True,
                                         terminal_cpu=True, preparation=("a"*64, 3392))
            run.assert_awaited_once()
            client.request.assert_awaited_once_with("thread/archive", dict(threadId="prep"))
        with journal(self.root) as db:
            self.assertEqual(db.execute("SELECT cc FROM preparation ORDER BY cpu").fetchall(),
                             [(875,), (949,)])

        offer = await warm.quote("parent", "a", saved_branch=True)
        for change in [dict(cc=1002), dict(accepted=1), dict(completed=0), dict(pending=1),
                       dict(requests=2), dict(local_disk=8536), dict(evaluated=1152),
                       dict(workers=["another-cpu"])]:
            with self.assertRaises(RuntimeError):
                warm.checked_branch_charge(offer, receipt | change, "PCC branch prepared.")
        duplicate = dict(receipt, local_disk=0, evaluated=0, cc=0)
        self.assertEqual(warm.checked_branch_charge(offer, duplicate, "PCC branch already prepared."), 0)
        with self.assertRaises(RuntimeError):
            warm.checked_branch_charge(offer, duplicate, "PCC branch prepared.")

    async def test_require_current_terminal_turn_and_exact_gpu(self):
        self.args.max_cc = 4000
        self.args.turn = "old"
        with self.assertRaises(ValueError):
            await self.run_watcher(chat())
        self.args.turn = "a"
        with self.assertRaises(ValueError):
            await self.run_watcher(chat(source="vscode"))
        self.dest = "qwen4-other-cpu"
        with self.assertRaises(RuntimeError):
            await self.run_watcher(chat())
        self.assertEqual(self.paid, [])

    async def test_shared_budget_and_cooldown(self):
        self.args.once = False
        self.args.max_cc = 4140
        self.args.count = 2
        # 4140 - 875 = 3265. One CC short of the next hold.
        with (
            patch.object(
                warm,
                "read_thread",
                side_effect=[chat(), chat("b"), RuntimeError("end")],
            ),
            self.assertRaisesRegex(RuntimeError, "end"),
        ):
            await warm.watch(self.args)
        self.args.once = True
        await self.run_watcher(chat())
        self.assertEqual(self.paid, [("a", 3266)])
        with journal(self.root) as db:
            self.assertEqual(
                db.execute("SELECT state, child, turn, cc FROM preparation").fetchall(),
                [("completed", "new", "order", 875)],
            )

    async def test_duplicate_is_free_and_count_is_bounded(self):
        self.args.once = False
        self.args.max_cc = 3266
        self.args.count = 2
        await self.run_watcher(chat("duplicate"), chat("b"))
        self.assertEqual(self.paid, [("duplicate", 3266), ("b", 3266)])
        with journal(self.root) as db:
            self.assertEqual(
                db.execute(
                    "SELECT cc FROM preparation WHERE anchor='duplicate'"
                ).fetchone(),
                (0,),
            )

    async def test_in_progress_is_never_reported_as_ready_or_charged(self):
        with journal(self.root) as db:
            db.execute(
                "INSERT INTO preparation(parent,anchor,cpu,started,state) "
                "VALUES('parent','a','cpu',0,'running')"
            )
        with patch("journal.journal", lambda: journal(self.root)):
            status = recommend("parent", "a")
            self.assertIn("Wait for preparation", status)
            self.assertNotIn("None CC", status)
            with journal(self.root) as db:
                db.execute("UPDATE preparation SET state='completed',cc=0")
            status = recommend("parent", "a")
            self.assertIn("Try CPU", status)
            self.assertIn("0 CC", status)

    async def test_interrupted_preparation_checks_exact_settled_charge_and_stops(self):
        with journal(self.root) as db:
            db.execute(
                """INSERT INTO preparation(parent,anchor,cpu,started,state,child,turn)
                   VALUES('parent','a','cpu/branch',0,'unconfirmed','child','job')"""
            )
        receipt = dict(workers=["cpu"], requests=1, pending=0, completed=0, cc=920)
        with patch("journal.journal", lambda: journal(self.root)), patch(
                "journal.usage", side_effect=[RuntimeError("502"), dict(receipt, pending=1),
                                              dict(receipt, workers=["other"]), receipt]) as get:
            for _ in range(3):
                self.assertIsNone(await reconcile_preparations("parent", "a", "child"))
            self.assertIsNone(await reconcile_preparations("parent", "a", "other"))
            self.assertEqual(await reconcile_preparations("parent", "a", "child"),
                             ("interrupted", 920))
            await reconcile_preparations("parent", "a")
            self.assertEqual(get.await_count, 4)
            self.assertTrue(all(c.args == ("child","job") for c in get.await_args_list))
            report = recommend("parent", "a")
            self.assertIn("interrupted", report)
            self.assertIn("920 CC", report)
            self.assertNotIn("completed", report)
        self.assertFalse(self.paid)


class RemotePrice(IsolatedAsyncioTestCase):
    async def test_destinations_are_explicit(self):
        with patch.object(warm, "helper", return_value=dict(model="qwen4-wrong-cpu")) as client:
            with self.assertRaisesRegex(ValueError, "different CPU"):
                await warm.quote("id", "turn", saved_branch=True, cpu_host="r730")
            client.assert_awaited_once_with("prepare-cpu", "id", "--turn", "turn", "--json",
                                            "--target", "qwen4-r730-cpu")
        with self.assertRaisesRegex(ValueError, "with --branch"):
            await warm.prepare(chat(),10000,100000,3600,cpu_host="llm-60")
        for host in ("", "../file", "two hosts", "--option"):
            with self.assertRaises(ValueError):
                warm.cpu_group(host)
