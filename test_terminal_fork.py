"""Terminal CPU forks preserve permissions, parent identity, and billing scope."""

from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import fleet
import workspace


class TerminalFork(IsolatedAsyncioTestCase):
    async def test_transient_receipt_errors_only_repeat_the_read(self):
        row = dict(thread="child", turn="answer", pending=0, scope="turn")
        errors = [
            RuntimeError(f"qcodex: Turn receipt unavailable (HTTP {code}).")
            for code in (502, 503, 504, 404)
        ]
        with (
            patch.object(fleet, "helper", side_effect=errors + [dict(row, pending=1), row]) as get,
            patch.object(fleet.asyncio, "sleep"),
        ):
            self.assertEqual(await fleet.receipt("child", "answer"), row)
        self.assertEqual(get.await_count, 6)
        for request in get.await_args_list:
            self.assertEqual(
                request.args, ("turn-usage", "--thread", "child", "--turn", "answer")
            )

    async def test_receipt_errors_do_not_hide_wrong_identity_or_denied_access(self):
        with patch.object(
            fleet, "helper",
            side_effect=[
                RuntimeError("qcodex: Turn receipt unavailable (HTTP 403)."),
                dict(thread="child", turn="another", pending=0, scope="turn"),
            ],
        ) as get:
            with self.assertRaisesRegex(RuntimeError, "403"):
                await fleet.receipt("child", "answer")
            with self.assertRaisesRegex(RuntimeError, "Mismatched"):
                await fleet.receipt("child", "answer")
        self.assertEqual(get.await_count, 2)

    async def test_delayed_billing_keeps_the_answer_without_replaying_the_prompt(self):
        t = dict(id="parent", model="qwen4-test-cpu", cwd=".")
        anchor = dict(status="completed", id="old")
        with (
            patch.object(workspace, "helper", return_value=[dict(id=t["model"])]),
            patch.object(workspace, "branch", return_value="child") as fork,
            patch.object(workspace, "run", return_value=("tid", "PEAR")) as paid,
            patch.object(workspace, "usage", fleet.receipt),
            patch.object(fleet.asyncio, "sleep"),
            patch.object(
                fleet, "helper",
                side_effect=RuntimeError("qcodex: Turn receipt unavailable (HTTP 502)."),
            ) as get,
        ):
            child, answer, status = await workspace.ask(None, t, anchor, "fork", "Code?")
        self.assertEqual((child, answer), ("child", "PEAR"))
        self.assertIn("unconfirmed", status)
        self.assertIn("child / tid", status)
        self.assertEqual(get.await_count, 12)
        fork.assert_awaited_once()
        paid.assert_awaited_once_with(None, "child", "Code?")

    async def test_only_the_explicit_side_branch_requests_the_saved_header(self):
        c = AsyncMock()
        started = {
            "thread": {"id": "child", "forkedFromId": "parent"},
            "sandbox": {"type": "readOnly"},
            "modelProvider": "ncodex_webos",
            "model": "qwen4-test-cpu",
            "cwd": str(Path.cwd()),
            "approvalPolicy": "never",
        }
        inherited = {"thread": {"turns": [{"id": "anchor", "status": "completed"}]}}
        for active in [False, True]:
            c.request.reset_mock()
            c.request.side_effect = [started, inherited, {}]
            child = await fleet.branch(
                c,
                Path.cwd(),
                "qwen4-test-cpu",
                "parent",
                "anchor",
                side=True,
                terminal_cpu=active,
            )
            self.assertEqual(child, "child")
            fork, _, inject = c.request.call_args_list
            self.assertEqual(fork.args[0], "thread/fork")
            params = fork.args[1]
            self.assertEqual(
                (params["sandbox"], params["approvalPolicy"]), ("read-only", "never")
            )
            self.assertFalse(params["config"]["features.shell_tool"])
            self.assertEqual(params.get("deferGoalContinuation", False), active)
            self.assertEqual(inject.args[0], "thread/inject_items")
            boundary = inject.args[1]["items"][1]["content"][0]["text"]
            self.assertEqual(
                boundary.endswith("QCodex read-only branch v1 anchor"), active
            )
        for wrong in [
            {"sandbox": {"type": "workspaceWrite"}},
            {"approvalPolicy": "on-request"},
        ]:
            c.request.reset_mock()
            c.request.side_effect = [started | wrong, inherited, {}]
            with self.assertRaises(RuntimeError):
                await fleet.branch(
                    c,
                    Path.cwd(),
                    "qwen4-test-cpu",
                    "parent",
                    "anchor",
                    side=True,
                    terminal_cpu=True,
                )
            self.assertLess(c.request.call_count, 3)

    async def test_no_paid_attempt_for_an_old_or_changed_parent(self):
        c = AsyncMock()
        first = {"status": "completed", "id": "old"}
        last = {"status": "completed", "id": "latest"}
        t = {
            "source": "cli",
            "model": "qwen4-test-gpu",
            "id": "parent",
            "turns": [first, last],
        }
        with (
            patch.object(
                workspace, "usage", return_value={"workers": ["qwen4-test-gpu"]}
            ),
            patch.object(
                workspace, "quote", return_value={"model": "qwen4-other-cpu"}
            ) as quote,
        ):
            with self.assertRaisesRegex(ValueError, "latest"):
                await workspace.ask(c, t, first, "cpu", "Question")
            quote.assert_not_awaited()
            with self.assertRaisesRegex(ValueError, "changed"):
                await workspace.ask(c, t, last, "cpu", "Question")
            quote.assert_awaited_once_with("parent", "latest", cpu_host=None)
        c.request.assert_not_awaited()

    async def test_scoped_tree_follows_forks_without_reading_unrelated_turns(self):
        parents = {
            "sibling": "root",
            "child": "sibling",
            "unrelated": None,
            "root": None,
        }
        full = []

        async def reply(method, params):
            if method == "thread/list":
                return {
                    "data": [{"id": name, "forkedFromId": None} for name in parents]
                }
            name = params["threadId"]
            thread = {
                "id": name,
                "forkedFromId": parents[name],
                "updatedAt": 9,
                "name": "Project",
            }
            if params["includeTurns"]:
                full.append(name)
                labels = {
                    "root": ["a"],
                    "sibling": ["a", "b"],
                    "child": ["a", "b", "c"],
                }
                thread["turns"] = [
                    {
                        "id": i,
                        "status": "completed",
                        "items": [{"type": "agentMessage", "text": i}],
                    }
                    for i in labels[name]
                ]
            return {"thread": thread}

        c = AsyncMock()
        c.request.side_effect = reply
        with patch.object(workspace, "index"):
            rows = await workspace.load(c, "root")
        self.assertEqual(set(full), {"root", "sibling", "child"})
        self.assertEqual([turn["id"] for _, turn, _ in rows], ["a", "b", "c"])
        self.assertNotIn("Project", rows[-1][-1])

    async def test_missing_history_does_not_print_over_the_interactive_browser(self):
        c = AsyncMock()
        c.request.side_effect = [
            {"data": [{"id": "gone"}]},
            RuntimeError("missing history"),
        ]
        issues = []
        with patch.object(workspace, "index"), patch("builtins.print") as console:
            self.assertEqual(await workspace.load(c, issues=issues), [])
        console.assert_not_called()
        self.assertEqual(len(issues), 1)
        self.assertIn("gone", issues[0])


class RemoteBranch(IsolatedAsyncioTestCase):
    async def test_copy_or_target_price_missing_stops_before_fork(self):
        latest = {"status":"completed","id":"latest"}
        thread = dict(id="p", source="cli", model="qwen4-a-gpu", turns=[latest])
        client = AsyncMock()
        with patch.object(workspace,"usage",return_value=dict(workers=["qwen4-a-gpu"])), patch.object(
                workspace,"quote",return_value=dict(model="qwen4-a-cpu")) as price:
            with self.assertRaisesRegex(ValueError, "changed"):
                await workspace.ask(client,thread,latest,"cpu","test",cpu_host="b")
            price.assert_awaited_once_with("p","latest",cpu_host="b")
            client.request.assert_not_awaited()

    async def test_explicit_destination_preserves_the_gpu_root(self):
        latest = {"status":"completed","id":"latest"}
        thread = dict(id="p",source="cli",model="qwen4-a-gpu",turns=[latest],cwd="/example")
        client = AsyncMock()
        with patch.object(workspace,"usage",side_effect=[dict(workers=["qwen4-a-gpu"]),
                dict(workers=["qwen4-b-cpu"])]), patch.object(
                workspace,"quote",return_value=dict(model="qwen4-b-cpu")),patch.object(
                workspace,"helper",return_value=[dict(id="qwen4-b-cpu")]),patch.object(
                workspace,"branch",return_value="child") as fork,patch.object(
                workspace,"run",return_value=("turn","test")),patch.object(workspace,"summary",return_value="ok"):
            result = await workspace.ask(client,thread,latest,"cpu","test",cpu_host="b")
            self.assertEqual(result,("child","test","ok"))
            fork.assert_awaited_once_with(client,"/example","qwen4-b-cpu","p","latest",
                                          side=True,terminal_cpu=True)

    async def test_control_label_bound_to_the_exact_preparation_turn(self):
        t = dict(id="worker",forkedFromId="parent",updatedAt=1,model="qwen4-b-cpu",
                 turns=[dict(id="turn",items=[],status="interrupted")])
        for controls,expected in [(set(),"interrupted"),({("parent","worker","other")},"interrupted"),
                                  ({("parent","worker","turn")},"check i on parent")]:
            self.assertIn(expected,next(workspace.flatten({"worker":t},controls))[2])
