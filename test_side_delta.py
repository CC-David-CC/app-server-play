import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research import ranges
from research.side_delta import digest, process


class VerifiedRebuild(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "parent.slot"
        self.child = self.root / "side.slot"
        self.manifest = self.root / "cases.json"
        self.base.write_bytes(b"abcd0000")
        self.child.write_bytes(b"abcd1111")
        self.manifest.write_text(
            json.dumps({"base_sha": digest(self.base), "sha": digest(self.child)})
        )
        self.dest = self.root / "rebuilt.slot"
        with patch.object(ranges, "plan", return_value=[[0, 0, 4]]):
            self.part = process(self.root, "pack")

    def test_immutable_parent_and_no_overwrite(self):
        self.assertEqual(
            process(self.root, "rebuild").read_bytes(), self.child.read_bytes()
        )
        with self.assertRaises(FileExistsError):
            process(self.root, "rebuild")
        self.assertEqual(self.base.read_bytes(), b"abcd0000")

    def test_wrong_parent_even_when_the_shared_bytes_match(self):
        self.base.write_bytes(b"abcd2222")
        with self.assertRaisesRegex(ValueError, "parent"):
            process(self.root, "rebuild")
        self.assertFalse(self.dest.exists())

    def test_bad_payload_never_published(self):
        data = self.part.read_bytes()
        for bad in (data[:-1], data[:-1] + b"x", data + b"x"):
            self.part.write_bytes(bad)
            with self.assertRaises(ValueError):
                process(self.root, "rebuild")
            self.assertFalse(self.dest.exists())

    def test_wrong_child_with_valid_internal_checksum(self):
        record = json.loads(self.manifest.read_text())
        record["sha"] = "0" * 64
        self.manifest.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "child"):
            process(self.root, "rebuild")
        self.assertFalse(self.dest.exists())
