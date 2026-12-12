import io
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from research.cpu import paired


class PairedTest(unittest.TestCase):
    def test_stream_validates_size_digest_and_short_reads(self):
        ids = [7] * 8191 + [42]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source"
            source.write_bytes(b"x" * (paired.BLOCK + 1))
            stream = io.BytesIO()
            paired.send(stream, source, ids)
            data = stream.getvalue()
            stream.seek(0)
            tok, fingerprint = paired.receive(stream, root / "copy")
            self.assertEqual((tok, fingerprint), (42, paired.fingerprint(ids)))
            self.assertEqual((root / "copy").read_bytes(), source.read_bytes())
            for index, (bad, error) in enumerate(
                [
                    (data[:-1], EOFError),
                    (data[:-1] + bytes([data[-1] ^ 1]), ValueError),
                    (data[:2], EOFError),
                    (bytes(8) + data[8:], ValueError),
                ]
            ):
                with self.subTest(index=index), self.assertRaises(error):
                    paired.receive(io.BytesIO(bad), root / str(index))

    def test_restored_tokens_compared_before_generation(self):
        ids = [7] * 8191
        model = SimpleNamespace(n=len(ids), ids=ids, step=Mock(side_effect=[2, 248046]))
        modules = {
            "decode": SimpleNamespace(Decoder=lambda _: model),
            "snapshot": SimpleNamespace(Parent=Mock()),
        }
        writer = io.BytesIO()
        with patch.dict(sys.modules, modules):
            with self.assertRaises(ValueError):
                paired.answer("slot", 2, paired.fingerprint(ids + [1]), writer)
            model.step.assert_not_called()
            self.assertEqual(writer.getvalue(), b"")
            result = paired.answer("slot", 1, paired.fingerprint(ids + [1]), writer)
            self.assertEqual(result["tokens"], [2, 248046])
            self.assertEqual(writer.getvalue(), b"D")

    def test_rejects_reuse_or_inconsistent_accounting(self):
        for field in [1, 2, 8, 14]:
            stats = [0] * 15
            stats[2] = stats[14] = 2
            stats[field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                paired.generate(
                    lambda *_, stats=stats: ([], stats), [1, 2], prefill=True
                )

    def test_pair_waits_for_slower_answer(self):
        for cpu in (1, 12):
            with (
                ThreadPoolExecutor(1) as pool,
                patch.object(paired, "now", side_effect=[0, 1, 2, 3, 10]),
                patch.object(paired, "generate", side_effect=[[], [2]]),
                patch.object(
                    paired, "offload", return_value={"a_s": cpu, "tokens": [1]}
                ),
            ):
                answers, details = paired.trial(
                    lambda *_: ([], ["SAVED", 8191]),
                    pool,
                    (),
                    Mock(),
                    [1] * 8192,
                    [2],
                    True,
                )
                self.assertEqual(answers, ([1], [2]))
                self.assertEqual(details["pair_s"], max(cpu, 10))
                self.assertEqual(details["b_start_s"], 3)
                self.assertEqual(details["b_s"], 10)
