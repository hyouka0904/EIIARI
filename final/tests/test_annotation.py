from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from final import annotation


class AnnotationTest(unittest.TestCase):
    def test_roundtrip_and_explicit_empty_label(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = annotation.label_path(root, root / "images/train/batch/photo.jpg")
            self.assertFalse(path.exists())
            box = annotation.rectangle(5, (.75, .625), (.25, .125))
            annotation.save_boxes(path, [box])
            self.assertEqual(annotation.read_boxes(path), [box])
            annotation.save_boxes(path, [])
            self.assertTrue(path.is_file())
            self.assertEqual(path.read_text(), "")

    def test_rejects_the_same_capture_batch_in_both_splits(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "session1"
            source.mkdir()
            (source / "photo.jpg").write_bytes(b"photo")
            root = Path(directory) / "dataset"
            self.assertEqual(annotation.import_photos(source, root, "train"), 1)
            with self.assertRaises(ValueError):
                annotation.import_photos(source, root, "val")
