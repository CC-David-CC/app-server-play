"""Terminal CPU forks preserve permissions, parent identity, and billing scope."""

from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import fleet
import workspace


class TerminalFork(IsolatedAsyncioTestCase):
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
            quote.assert_awaited_once_with("parent", "latest")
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
