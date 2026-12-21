import gzip
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from final import prepare


class PrepareTest(unittest.TestCase):
    def test_private_upload_and_reuse(self):
        payload = b"example ONNX"
        digest = hashlib.sha256(payload).hexdigest()
        with TemporaryDirectory() as directory:
            runs = Path(directory)
            with patch.object(prepare, "OBSTACLE_SHA256", digest):
                with self.assertRaises(ValueError):
                    prepare.import_obstacle(runs, "wrong.onnx", b"wrong")
                prepare.import_obstacle(runs, "model.onnx.gz", gzip.compress(payload))
                self.assertEqual(prepare.obstacle_path(runs).read_bytes(), payload)
                self.assertTrue(prepare.pending(runs))
                with patch.object(prepare, "prepare_detector") as build:
                    prepare.prepare(runs)
                    build.assert_called_once_with(prepare.obstacle_path(runs),
                                                  prepare.obstacle_engine(runs), "team")
                    prepare.obstacle_engine(runs).touch()
                    prepare.prepare(runs)
                    self.assertEqual(build.call_count, 1)
                self.assertFalse(prepare.pending(runs))
