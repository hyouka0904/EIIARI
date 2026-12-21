import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from final import prepare
from final.model_contract import manifest_path, onnx_labels


def model_metadata(names):
    value = repr(names).encode("utf-8")
    entry = b"\x0a\x05names\x12" + bytes([len(value)]) + value
    return b"\x72" + bytes([len(entry)]) + entry


class PrepareTest(unittest.TestCase):
    def test_private_upload_and_activate_subset(self):
        payload = model_metadata({0: "cone", 1: "stop"})
        with TemporaryDirectory() as directory:
            runs = Path(directory)
            with self.assertRaises(ValueError):
                prepare.import_obstacle(runs, "wrong.onnx", b"wrong")
            prepare.import_obstacle(runs, "model.onnx.gz", gzip.compress(payload))
            self.assertTrue(prepare.pending(runs))

            def fake_build(source, target):
                self.assertEqual(source.read_bytes(), payload)
                target.parent.mkdir(parents=True)
                target.touch()
                manifest_path(target).write_text('["cone", "real_stop"]')

            with patch.object(prepare, "prepare_detector", side_effect=fake_build) as build:
                prepare.prepare(runs)
                prepare.prepare(runs)
                self.assertEqual(build.call_count, 1)
            self.assertFalse(prepare.pending(runs))
            self.assertEqual(prepare.active_model(runs)[1], ("cone", "real_stop"))

    def test_class_contract_rejects_unknown_sparse_or_duplicate_labels(self):
        for names in ({0: "unrecognized"}, {1: "cone"}, {0: "stop", 1: "real_stop"}):
            with self.subTest(names=names), self.assertRaises(ValueError):
                onnx_labels(model_metadata(names))
