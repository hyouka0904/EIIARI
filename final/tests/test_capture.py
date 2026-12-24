import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from final import capture


class CaptureTest(unittest.TestCase):
    def test_pack_includes_metadata_and_optional_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marked = capture.save(root, (100, 100, 3), b"jpeg", (.5, .25),
                                  "physical", "rail", "run-1", "A", "fake", "dynamic", "green")
            plain = capture.save(root, (100, 100, 3), b"jpeg", None,
                                 "unknown", "none", "run-1", "")
            with zipfile.ZipFile(str(capture.pack(root, root / "dataset.zip"))) as archive:
                self.assertIn(marked, archive.namelist())
                self.assertIn(plain, archive.namelist())
                data = json.loads(archive.read(str(Path(marked).with_suffix(".json"))))
                self.assertEqual((data["target"], data["station"], data["sign"]), ([.5, .25], "A", "rail"))
                self.assertEqual((data["sign_authenticity"], data["cone_placement"], data["zone"]),
                                 ("fake", "dynamic", "green"))

    def test_colab_session_import(self):
        import cv2
        import numpy as np
        from final.colab_lane import prepare
        from final.lane_dataset import split

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i, part in enumerate(('train', 'val')):
                frame = np.full((480, 640, 3), 100 * i, np.uint8)
                jpeg = cv2.imencode('.jpg', frame)[1].tobytes()
                capture.save(root, frame.shape, jpeg, (.5, .8), 'free', 'none', part, '')
                capture.pack(root, root / part / 'run.zip', part)
            train, val = split(prepare(root, root / 'lane'))
            self.assertEqual([train[0][2], val[0][2]], ['train', 'val'])
            np.testing.assert_allclose(train[0][1], [319.5, 383.2])
            capture.pack(root, root / 'val' / 'duplicate.zip', 'train')
            with self.assertRaises(ValueError):
                prepare(root, root / 'invalid')
            self.assertFalse((root / 'invalid').exists())
