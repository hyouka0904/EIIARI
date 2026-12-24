import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from final.lane_guard import bounds, overlay
from final.lane_augment import transform, change_sign


class LaneTest(unittest.TestCase):
    def test_projection(self):
        lines = [(64, 480, 192, 240), (576, 480, 448, 240)]
        self.assertIsNone(bounds(lines[:1], .8))
        self.assertIsNone(bounds(lines, .4))
        self.assertIsNone(bounds(lines[::-1], .8))
        self.assertTrue(np.allclose(bounds(lines, .5), (-.256, .256)))
        image = np.zeros((240, 320, 3), np.uint8)
        self.assertTrue(overlay((image, (.9, 0.), (.256, 0.), bounds(lines, .5))).any())
        self.assertFalse(image.any())

    def test_target_tracks_geometry(self):
        image = np.zeros((120, 160, 3), np.uint8)
        cv2.circle(image, (35, 75), 5, (255, 255, 255), -1)
        rng = np.random.RandomState(7)
        for _ in range(12):
            result, xy = transform(image, np.array([35., 75.]), rng)
            y, x = np.where(result[:, :, 0] > 100)
            self.assertTrue(np.allclose([x.mean(), y.mean()], xy, atol=1))
            paired = change_sign(result, xy, rng)
            self.assertTrue(np.array_equal(result[70:80], paired[70:80]))

    def test_capture_split(self):
        from final.lane_dataset import split
        with TemporaryDirectory() as root:
            for i, name in enumerate(('train', 'val')):
                folder = Path(root) / name
                folder.mkdir()
                cv2.imwrite(str(folder/'photo.jpg'), np.full((80, 120, 3), i*100, np.uint8))
                (folder/'photo.json').write_text(json.dumps(dict(session='A', target=[.5,.5])))
                cv2.imwrite(str(folder/'blank.jpg'), np.zeros((80, 120, 3), np.uint8))
            with self.assertRaises(ValueError):
                split(root)
            (folder/'photo.json').write_text(json.dumps(dict(session='B', target=[.5,.5])))
            train, val = split(root)
            self.assertEqual((len(train), len(val)), (1, 1))

    def test_invalid_targets_never_become_training_samples(self):
        from final.lane_dataset import samples
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            cv2.imwrite(str(folder / 'p.jpg'), np.zeros((80, 120, 3), np.uint8))
            for target in (.5, [.5], [1.001, .5], [True, .5], [[.5], [.5]]):
                with self.subTest(target=target):
                    (folder / 'p.json').write_text(json.dumps(dict(target=target)))
                    with self.assertRaisesRegex(ValueError, 'p.json'):
                        samples(folder)
