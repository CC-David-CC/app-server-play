"""The receiving Surface owns one durable job for each confirmed handoff."""

import asyncio
import json
import shlex
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import assignments as jobs
import fleet_config
import journal
import portable
import workspace
from fleet import ReceiptPending


def uid():
    return str(uuid4())


class Controller(IsolatedAsyncioTestCase):
    def test_question_scrolls_without_clipping_and_supports_edits(self):
        screen = Mock()
        screen.getmaxyx.return_value = (12, 28)
        question = "Does the selected answer contain é and 数? " * 4
        screen.get_wch.side_effect = [
            *question, "X", "Z", workspace.curses.KEY_LEFT, "\x7f", "Y", "\n",
        ]
        self.assertEqual(workspace.prompt(screen, "A long prompt label > "), question + "YZ")
        self.assertTrue(all(0 <= move.args[1] < 28 for move in screen.move.call_args_list))
        screen.get_wch.side_effect = ["y", "\x1b"]
        self.assertEqual(workspace.prompt(screen, "Spend CC? "), "")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.config = fleet_config.load(fleet_config.EXAMPLE)
        self.enterContext(patch.object(portable, "FLEET", self.config))
        self.enterContext(
            patch.object(jobs, "journal", lambda: journal.journal(self.path))
        )
        self.host = self.enterContext(
            patch.object(portable.socket, "gethostname", return_value="surface16-1")
        )
        self.model = "qwen4-llm-49-gpu"
        self.thread, self.turn, self.old, self.later = (uid() for _ in range(4))
        self.source = dict(
            id=uid(),
            turns=[
                dict(
                    id=self.old,
                    status="completed",
                    items=[
                        dict(
                            type="userMessage",
                            content=[dict(type="text", text="SELECTED")],
                        ),
                        dict(type="agentMessage", text="PREVIOUS"),
                        dict(type="commandExecution", text="TOOL OUTPUT"),
                    ],
                ),
                dict(
                    id=self.later,
                    status="completed",
                    items=[dict(type="agentMessage", text="LATER")],
                ),
            ],
        )
        self.args = (self.source, [self.old], "surface13-8", self.model, "QUESTION")
        self.data = portable.prepare(*self.args)
        self.base = jobs.identity(self.data)
        self.receipt = dict(
            scope="turn",
            thread=self.thread,
            turn=self.turn,
            workers=[self.model],
            pending=0,
            completed=1,
            requests=1,
            cc=17,
        )

    def mock_receiver(self):
        self.host.return_value = "surface13-8"
        self.project = self.enterContext(
            patch.object(portable, "project", return_value=(self.path, {}))
        )
        self.enterContext(
            patch.object(portable, "helper", return_value=[dict(id=self.model)])
        )
        self.fork = self.enterContext(
            patch.object(portable, "branch", return_value=self.thread)
        )
        self.usage = self.enterContext(
            patch.object(portable, "usage", return_value=self.receipt)
        )

        @asynccontextmanager
        async def session(*_):
            yield Mock()

        async def run(client, thread, prompt, on_start):
            self.assertIn("SELECTED", prompt)
            self.assertNotIn("LATER", prompt)
            self.assertNotIn("TOOL OUTPUT", prompt)
            on_start(self.turn)
            await asyncio.sleep(0)
            return self.turn, "REPLY"

        self.enterContext(patch.object(portable, "session", session))
        self.paid = self.enterContext(patch.object(portable, "run", side_effect=run))
        self.saved = dict(
            id=self.thread,
            turns=[
                dict(
                    id=self.turn,
                    status="completed",
                    items=[dict(type="agentMessage", text="REPLY")],
                ),
                dict(
                    id=self.later,
                    status="completed",
                    items=[dict(type="agentMessage", text="NEWER")],
                ),
            ],
        )
        self.read = self.enterContext(
            patch.object(portable, "read_thread", return_value=self.saved)
        )

    def test_two_way_relay_keeps_arguments_remote_and_quoted(self):
        for origin, target in [
            ("surface16-1", "surface13-8"),
            ("surface13-8", "surface16-1"),
        ]:
            socket = "/run/example path/$(date) 'test'"
            command = self.config.ssh(
                origin, target, ["--socket", socket], interactive=True
            )
            self.assertEqual(command[-2], "surface16-2")
            via = shlex.split(command[-1])
            self.assertEqual(via[-2], target)
            self.assertIn("-t", command)
            self.assertIn("-t", via)
            self.assertEqual(shlex.split(via[-1])[-2:], ["--socket", socket])
        for other in ["-V", "unknown", "surface16-1"]:
            with self.assertRaises(ValueError):
                self.config.ssh("surface16-1", other, ["_assignment"])

    def test_browser_limits_arguments_and_checks_host(self):
        args = SimpleNamespace(
            on="surface13-8",
            expect_host=None,
            root=self.thread,
            cpu="llm-60",
            list=True,
            socket=None,
        )
        with patch.object(fleet_config, "load", return_value=self.config):
            command = workspace.remote_browser(args)
            self.assertIn("--expect-host surface13-8", command[-1])
            self.assertIn("-T", command)
            args.root = "--send"
            with self.assertRaises(ValueError):
                workspace.remote_browser(args)

    def test_bound_to_exact_turn_prompt_machine_model_and_directory(self):
        again = portable.prepare(*self.args)
        self.assertEqual(self.base, jobs.identity(again))
        for data in (
            dict(again, model="qwen4-llm-60-gpu"),
            dict(again, prompt="ANOTHER"),
            dict(again, repo="/home/example/test", task="checker"),
            portable.prepare(*self.args, fresh=True),
        ):
            self.assertNotEqual(self.base["job"], jobs.identity(data)["job"])
        with self.assertRaises(ValueError):
            portable.validate(dict(again, model="qwen4-llm-49-cpu"))

    async def test_wrong_target_or_changed_context_has_no_side_effect(self):
        with self.assertRaises(ValueError):
            await portable.receive(self.data)
        self.mock_receiver()
        with self.assertRaises(ValueError):
            await portable.receive(dict(self.data, sha256="0" * 64))
        self.project.assert_not_called()
        self.paid.assert_not_awaited()
        self.assertEqual(jobs.recent(), [])

    async def test_racing_deliveries_and_lost_ack_do_not_repeat_work(self):
        self.mock_receiver()
        await asyncio.gather(portable.receive(self.data), portable.receive(self.data))
        recovered = await portable.receive(self.data)
        self.assertEqual(recovered["answer"], "REPLY")
        self.assertEqual(recovered["receipt"]["cc"], 17)
        self.assertEqual((await portable.result(self.base["job"]))["answer"], "REPLY")
        self.project.assert_called_once()
        self.fork.assert_awaited_once()
        self.paid.assert_awaited_once()
        self.assertEqual(len(jobs.recent()), 1)
        for value in ["QUESTION", "SELECTED", "PREVIOUS", "REPLY"]:
            self.assertNotIn(value, json.dumps(jobs.recent()))
        self.saved["turns"][0]["items"][0]["text"] = "DIFFERENT"
        with self.assertRaises(ValueError):
            await portable.result(self.base["job"])

    async def test_settlement_recovery_and_stale_status(self):
        self.mock_receiver()
        self.usage.side_effect = [ReceiptPending(), self.receipt]
        pending = await portable.receive(self.data)
        self.assertEqual(pending["state"], "settling")
        self.assertEqual(pending["answer"], "REPLY")
        settled = await portable.result(pending["job"])
        self.assertEqual(settled["state"], "completed")
        self.assertEqual(jobs.remember(pending)["state"], "completed")
        self.paid.assert_awaited_once()

    async def test_unconfirmed_send_uses_only_result_lookup_on_repeat(self):
        exchange = self.enterContext(
            patch.object(portable, "exchange", new_callable=AsyncMock)
        )
        exchange.side_effect = [ConnectionError(), "ok"]
        with self.assertRaises(ConnectionError):
            await portable.submit(self.data)
        self.assertEqual(await portable.submit(self.data), "ok")
        self.assertEqual(exchange.await_args_list[0].args[1], self.data)
        self.assertIsNone(exchange.await_args_list[1].args[1])

    async def test_reject_mismatched_receipt_and_recover_without_resubmit(self):
        self.mock_receiver()
        self.usage.side_effect = [dict(self.receipt, workers=["another"]), self.receipt]
        with self.assertRaises(ValueError):
            await portable.receive(self.data)
        self.assertEqual((await portable.result(self.base["job"]))["answer"], "REPLY")
        self.paid.assert_awaited_once()
