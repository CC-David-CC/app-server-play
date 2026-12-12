"""Offline checks for CPU preparation consent, accounting and branch identity."""

from argparse import Namespace
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import warm
from journal import journal, recommend


def chat(anchor="a", source="cli"):
    return {
        "id": "parent",
        "source": source,
        "modelProvider": "ncodex_webos",
        "turns": [{"id": anchor, "items": [], "status": "completed"}],
    }


@asynccontextmanager
async def session(_, socket=None):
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
