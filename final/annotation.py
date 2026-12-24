"""Filesystem and YOLO rectangle handling for the Final annotation notebook."""
import hashlib
import math
from pathlib import Path
import shutil
import tempfile

from .classes import OBJECTS


def images(folder):
    from project6.train import IMAGE_EXTENSIONS
    return sorted(p for p in Path(folder).rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def label_path(root, image):
    relative = Path(image).relative_to(Path(root) / "images")
    return (Path(root) / "labels" / relative).with_suffix(".txt")


def read_boxes(path):
    if not path.is_file():
        return []
    boxes = []
    for row in path.read_text(encoding="utf-8-sig").splitlines():
        if not row.strip():
            continue
        cls, x, y, width, height = map(float, row.split())
        if (not all(map(math.isfinite, (cls, x, y, width, height))) or
                not cls.is_integer() or not 0 <= cls < len(OBJECTS) or
                not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1)):
            raise ValueError("標註類別或座標不正確：" + str(path))
        boxes.append((int(cls), x, y, width, height))
    return boxes


def rectangle(cls, first, second):
    left, right = sorted((first[0], second[0]))
    top, bottom = sorted((first[1], second[1]))
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("請選兩個不同的對角，且都在圖片內")
    return cls, (left + right) / 2, (top + bottom) / 2, right - left, bottom - top


def save_boxes(path, boxes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                     delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text("".join("{} {:.8f} {:.8f} {:.8f} {:.8f}\n".format(*box)
                                     for box in boxes), encoding="utf-8")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def check_classes(root):
    classes = Path(root) / "classes.txt"
    if classes.is_file() and classes.read_text(encoding="utf-8-sig").split() != list(OBJECTS):
        raise ValueError("classes.txt 不符合 Final 八類順序")


def import_photos(source, root, split="auto"):
    source, root = Path(source).resolve(), Path(root).resolve()
    if split not in ("train", "val", "auto") or source == root or source in root.parents or root in source.parents:
        raise ValueError("請選擇獨立的照片目錄、資料集及 train／val")
    found = images(source)
    if not found:
        raise ValueError("照片目錄沒有可標註的圖片")
    check_classes(root)
    check_classes(source)
    if split == "auto":
        from .shuffle import shuffled_split
        import cv2

        def image_key(path):
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError("無法讀取照片：" + str(path))
            return hashlib.sha256(frame).digest()

        _, val = shuffled_split(found, key=image_key)
        validation = set(val)
        parts = ["val" if p in validation else "train" for p in found]
    else:
        parts = [split] * len(found)
    destinations = [root / "images" / part / source.name / p.relative_to(source)
                    for part, p in zip(parts, found)]
    labels = [label_path(root, target) for target in destinations]
    other = [part for part in ("train", "val") if part != split]
    if (len(set(labels)) != len(labels) or any(p.exists() for p in destinations + labels)
            or any((root / "images" / part / source.name).exists() for part in other)):
        raise ValueError("已有同名批次、圖片或標註，請載入既有資料集或選擇新目錄")
    classes = root / "classes.txt"
    if not classes.exists():
        root.mkdir(parents=True, exist_ok=True)
        classes.write_text("\n".join(OBJECTS) + "\n", encoding="utf-8")
    copied = []
    try:
        for original, target, label in zip(found, destinations, labels):
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                copied.append(target)
                with original.open("rb") as handle:
                    shutil.copyfileobj(handle, output)
            sidecar = original.with_suffix(".txt")
            if sidecar.is_file() and not sidecar.is_symlink():
                boxes = read_boxes(sidecar)
                save_boxes(label, boxes)
                copied.append(label)
    except Exception:
        for target in copied:
            target.unlink()
        raise
    return len(copied)
