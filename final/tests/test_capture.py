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

    def test_bad_record_is_reported_and_other_session_is_exportable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            good, bad = [capture.save(root, (100, 100, 3), b"jpeg", (.5, .8),
                                      "free", "none", name, "") for name in ("day1", "day2")]
            (root / bad).with_suffix(".json").write_text("{")
            issues = []
            with self.assertRaises(ValueError):
                capture.pack(root, root / "all.zip")
            archive = capture.pack(root, root / "ok.zip", session="day1", issues=issues)
            self.assertEqual(len(issues), 1)
            with zipfile.ZipFile(str(archive)) as saved:
                self.assertIn(good, saved.namelist())
                self.assertNotIn(bad, saved.namelist())

    def test_incomplete_zip_does_not_silently_drop_labelled_photos(self):
        from final.colab_lane import prepare

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train").mkdir()
            with zipfile.ZipFile(str(root / "train/partial.zip"), "w") as archive:
                archive.writestr("free/xy_123_321_token.json", '{"target": [0.5, 0.8]}')
            with self.assertRaisesRegex(ValueError, "缺少已標點照片"):
                prepare(root, root / "nested/lane")
            self.assertFalse((root / "nested/lane").exists())

    def test_one_package_shuffled_import_with_existing_yolo_labels(self):
        import cv2
        import numpy as np
        from final import annotation
        from final.colab_lane import prepare
        from final.lane_dataset import split
        from final.train import validate_dataset
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "photos"
            for i in range(10):
                frame = np.full((64, 64, 3), 15 * i, np.uint8)
                jpeg = cv2.imencode(".jpg", frame)[1].tobytes()
                capture.save(source, frame.shape, jpeg, (.5, .8), "free", "none", "one", "",
                             boxes=[(i % 8, .5, .5, .3, .2)])
            capture.pack(source, root / "final-full.zip")
            lane = prepare(root, root / "lane")
            train, val = split(lane)
            self.assertEqual([len(train), len(val)], [8, 2])
            self.assertEqual([r[3] for r in val], [r[3] for r in split(lane)[1]])
            self.assertFalse({r[3] for r in train} & {r[3] for r in val})
            with zipfile.ZipFile(str(root / "final-full.zip")) as archive:
                archive.extractall(root / "unpacked")
            dataset = root / "yolo"
            annotation.import_photos(root / "unpacked", dataset)
            groups = validate_dataset(dataset)
            self.assertEqual([len(groups[k]) for k in ("train", "val")], [8, 2])
            self.assertEqual({p.name for p in groups["val"]}, {r[0].name for r in val})
            for group in groups.values():
                for image in group:
                    label = annotation.label_path(dataset, image)
                    self.assertEqual(annotation.read_boxes(label)[0][0], int(cv2.imread(str(image))[0, 0, 0]) // 15 % 8)
