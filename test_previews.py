import unittest
from unittest.mock import patch
import location
import storage_quote as price


class Previews(unittest.TestCase):
    def setUp(self):
        example = location.fleet_config.load(location.fleet_config.EXAMPLE)
        self.enterContext(patch.object(location, "READERS", example.readers))

    def test_fractional_daily_cost(self):
        self.assertRaises(ValueError, price.Rates, compact=-1)
        day = price.simulate(1 << 30, 0, 0, 86400, price.Rates())
        self.assertEqual(day["compact"]["whole_cc"], 10)
        self.assertEqual(day["full"]["whole_cc"], 10)
        one = price.exposure(
            parent=1 << 30, compact=0, full=0, seconds=1, rates=price.Rates()
        )
        self.assertEqual(one * 86400, price.GIB_DAY * 10)
        sample = price.simulate(
            price.ROOT, sum(price.EXTENSIONS), price.FULL * 10, 86400, price.Rates()
        )
        self.assertEqual(sample["compact"]["daily_cc"], "32.0121")
        self.assertEqual(sample["full"]["daily_cc"], "372.6065")
        self.assertEqual(sample["charged_cc"], 0)

    @patch("location.probe")
    def test_local_first(self, probe):
        self.assertEqual(
            location.locate("r730", "gpu", "branch")["status"], "incompatible"
        )
        probe.assert_not_called()
        probe.return_value = dict(valid=[location.CHILD], mismatch=[])
        self.assertEqual(location.locate("llm-60", "gpu", "branch")["status"], "local")
        probe.assert_called_once()

    @patch("location.probe")
    def test_shared_base(self, probe):
        hosts = {
            "r730": [location.ROOT],
            "llm-49": [location.CHILD],
            "llm-60": [location.ROOT, location.CHILD],
        }
        probe.side_effect = lambda host, _: dict(valid=hosts[host], mismatch=[])
        result = location.locate("r730", "cpu", "branch")
        self.assertEqual(result["status"], "approval_required")
        self.assertEqual(
            [item["transfer_cc"] for item in result["options"]], [90, 2382]
        )
        self.assertEqual(result["charged_cc"], 0)
        probe.side_effect = lambda host, _: (
            dict(valid=[], mismatch=[]) if host == "r730" else None
        )
        self.assertEqual(
            location.locate("r730", "cpu", "branch")["status"], "incomplete_inventory"
        )
