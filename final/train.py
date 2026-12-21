"""Train Final object detection using the Project 6 data and export pipeline."""

import hashlib
from pathlib import Path

from project6 import train as pipeline

from .classes import OBJECTS


def parser():
    result = pipeline.build_parser()
    result.description = __doc__
    result.set_defaults(output="final/runs", name="objects", model="v11", no_augment=True)
    result.add_argument("--augment", action="store_false", dest="no_augment",
                        help="Enable rotation and random-direction motion blur")
    return result


def validate_dataset(root):
    root = Path(root).expanduser().resolve()
    splits = pipeline.validate_dataset(root, class_names=OBJECTS)
    training_photos = set()
    for split, paths in splits.items():
        positive = 0
        label_paths = set()
        for path in paths:
            relative = path.relative_to(root / "images" / split)
            label = (root / "labels" / split / relative).with_suffix(".txt")
            if label in label_paths:
                raise ValueError("同一標註對應到多張同名圖片：" + str(relative))
            label_paths.add(label)
            digest = hashlib.sha256(path.read_bytes()).digest()
            if split == "train":
                training_photos.add(digest)
            elif digest in training_photos:
                raise ValueError("訓練與驗證包含同一張照片：" + str(relative))
            positive += bool(label.read_text(encoding="utf-8-sig").strip())
        if not positive:
            raise ValueError(split + " 沒有任何方框，請先標註至少一張有物件的照片")
    return splits


def run(args):
    splits = validate_dataset(args.dataset)
    if args.check_only:
        return splits
    return pipeline.train(args, class_names=OBJECTS)


def main():
    result = run(parser().parse_args())
    if not isinstance(result, dict):
        print("Weights:", result)


if __name__ == "__main__":
    main()
