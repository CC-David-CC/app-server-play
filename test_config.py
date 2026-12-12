import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import fleet_config
import location


class Config(unittest.TestCase):
    def test_example(self):
        example = fleet_config.load(fleet_config.EXAMPLE)
        self.assertEqual(example.relays["surface16-1", "surface13-8"], "surface16-2")
        self.assertEqual(example.readers["r730"], {"cpu"})

    def test_single_reader(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fleet.toml"
            path.write_text('[readers]\nexample = ["gpu"]\n')
            with patch.dict("os.environ", QTREE_CONFIG=str(path)):
                config = fleet_config.load()
            self.assertEqual(config.clients, set())
            with (
                patch.object(location, "READERS", config.readers),
                patch.object(
                    location, "probe", return_value=dict(valid=[], mismatch=[])
                ) as probe,
            ):
                self.assertEqual(
                    location.locate("example", "gpu", "parent")["status"], "unavailable"
                )
                probe.assert_called_once()

    def test_reject_unknown_or_unsafe_hosts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fleet.toml"
            for invalid in [
                'clients=["-V"]',
                'clients=["a; echo example"]',
                'clients=["a", "a"]',
                'clients=["host name"]',
                'clients=["a","b"]\n[[relay]]\nsource="a"\ntarget="b"\nvia="c"',
                '[readers]\nworker=["quick"]',
                '[readers]\n"-V"=["gpu"]',
                'api_key="not a real credential"',
            ]:
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    path.write_text(invalid)
                    fleet_config.load(path)
