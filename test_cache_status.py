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
