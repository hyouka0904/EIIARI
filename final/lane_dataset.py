import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
from .lane_augment import transform, change_sign


def samples(folder):
    rows = []
    for path in sorted(Path(folder).rglob('*')):
        if path.suffix.lower() not in ('.jpg', '.png', '.jpeg'):
            continue
        sidecar = path.with_suffix('.json')
        meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        match = re.match(r'xy_(\d+)_(\d+)_', path.name)
        point = meta.get('target')
        if point is None and (not match or 'target' in meta):
            continue
        image = cv2.imread(str(path))
        if image is None or min(image.shape[:2]) < 24:
            raise ValueError('無法讀圖或圖片太小 ' + str(path))
        size = np.array(image.shape[1::-1])
        xy = np.asarray(point, float) * (size - 1) if point is not None else np.array(match.groups(), float)
        if xy.shape != (2,) or not np.all((xy >= 0) & (xy < size)):
            raise ValueError('目標點越界 ' + str(path))
        rows.append((path, xy, meta.get('session'), hashlib.sha256(image).digest()))
    if not rows:
        raise ValueError('找不到有標點的照片 ' + str(folder))
    return rows


def split(root):
    train, val = [samples(Path(root) / name) for name in ('train', 'val')]
    for index in (2, 3):
        if ({r[index] for r in train} & {r[index] for r in val}) - {None}:
            raise ValueError('訓練與驗證有重複場次或影像')
    return train, val


class LanePairs:
    def __init__(self, rows, augment):
        self.rows = rows
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from project7.team.road_following.model import preprocess_bgr, pixel_to_normalized
        path, target, _, _ = self.rows[index]
        image = cv2.imread(str(path))
        rng = np.random if self.augment else np.random.RandomState(index)
        if self.augment:
            image, target = transform(image, target, rng)
        other = change_sign(image, target, rng, self.augment and rng.random() < .25)
        return (preprocess_bgr(image, True)[0], preprocess_bgr(other, True)[0],
                pixel_to_normalized(*target, *image.shape[1::-1]))
