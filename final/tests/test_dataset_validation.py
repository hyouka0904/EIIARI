from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from final.train import validate_dataset


class DatasetValidationTest(unittest.TestCase):
    def test_rejects_leakage_and_label_free_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val"):
                images = root / "images" / split
                labels = root / "labels" / split
                images.mkdir(parents=True)
                labels.mkdir(parents=True)
                cv2.imwrite(str(images / "sample.png"), np.zeros((32, 32, 3), dtype=np.uint8))
                (labels / "sample.txt").write_text("5 .5 .5 .4 .4\n")
            with self.assertRaisesRegex(ValueError, "同一張照片"):
                validate_dataset(root)
            cv2.imwrite(str(root / "images/val/sample.png"), np.ones((32, 32, 3), dtype=np.uint8))
            (root / "labels/val/sample.txt").write_text("")
            with self.assertRaisesRegex(ValueError, "沒有任何方框"):
                validate_dataset(root)
