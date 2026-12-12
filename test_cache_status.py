import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4
import cache_status


class DiskInventory(unittest.IsolatedAsyncioTestCase):
    async def test_status_only(self):
        thread = str(uuid4())
        info = dict(
            thread=thread,
            action="status",
            copies=[
                dict(
                    worker="qwen4-example-gpu",
                    kind="automatic",
                    bytes=1 << 30,
                    tokens=1234,
                    cold_input_cc=120,
                )
            ],
            storage_cc_per_day=0,
            busy=False,
            unavailable=["offline"],
            unsupported=["other"],
        )
        with patch.object(cache_status, "helper", AsyncMock(return_value=info)) as api:
            result = await cache_status.status(thread)
            api.assert_awaited_once_with("cache", "--thread", thread)
            for value in (
                "1,024.0 MiB",
                "1,234 saved tokens",
                "120 CC",
                "offline",
                "other",
            ):
                self.assertIn(value, result)
            self.assertIn("unavailable", await cache_status.status(str(uuid4())))
            info["action"] = "clear"
            with self.assertRaises(ValueError):
                await cache_status.inventory(thread)

    async def test_cpu_preparation_only_applies_to_current_turn(self):
        ram = dict(worker="qwen4-test-cpu", turn="latest", parent=30279, btw=0, branch=1004,
                   checked=4, total=4)
        row = dict(cpu_ram=ram, unavailable=[], unsupported=[], busy=False,
                   copies=[dict(worker="gpu", kind="automatic", bytes=200)], storage_cc_per_day=0)
        text = cache_status.describe(row, "latest")
        self.assertIn("c branch 1,004 tokens", text)
        self.assertIn("/btw cold", text)
        self.assertNotIn("1,004", cache_status.describe(row, "older"))
        ram.update(checked=3, branch=0)
        text = cache_status.describe(row)
        self.assertIn("c branch unknown", text)
        self.assertNotIn("cold", text)

    def test_separate_imported_parent_and_local_reader(self):
        ram = dict(worker="qwen4-b-cpu", turn="first", parent=8192, btw=0,
                   branch=1004, checked=1, total=1)
        row = dict(thread="root", replica_ram=[ram], unavailable=[], unsupported=[], busy=False,
                   copies=[dict(worker="qwen4-b-cpu", transferred=True,kind="automatic",bytes=100)],
                   storage_cc_per_day=0)
        status = cache_status.describe(row, "first")
        self.assertIn("Temporary LAN copy", status)
        self.assertIn("--root root --cpu b", status)
        self.assertNotIn("--cpu b", cache_status.describe(row, "second"))
