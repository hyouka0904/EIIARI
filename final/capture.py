"""Save Final photos, optional targets and scenario metadata as one dataset."""
import json
from pathlib import Path
import uuid
import zipfile

from project6 import photo_storage
from .annotation import save_boxes
from .classes import OBJECTS

LABELS = ("free", "physical", "unknown")
SIGN_AUTHENTICITY = ("unknown", "real", "fake")
CONE_PLACEMENT = ("unknown", "fixed", "dynamic")
SIGNS = ("none", "stop", "pedestrian", "rail", "blocked", "decoy")


def save(root, shape, jpeg, point, label, sign, session, station, authenticity="unknown", cone="unknown", zone="", boxes=None):
    if label not in LABELS or sign not in SIGNS or not session.strip():
        raise ValueError("請選擇路況、路牌並填寫採集場次")
    if authenticity not in SIGN_AUTHENTICITY or cone not in CONE_PLACEMENT:
        raise ValueError("路牌真偽或角錐資料無效")
    if (sign == "none" and authenticity != "unknown") or (label != "physical" and cone != "unknown"):
        raise ValueError("真偽須搭配路牌，角錐位置須搭配實體路障")
    if sign == "decoy" and authenticity != "fake":
        raise ValueError("干擾圖卡請標為假路牌")
    if boxes is not None:
        for cls, x, y, w, h in boxes:
            if (type(cls) is not int or not 0 <= cls < len(OBJECTS) or
                    not 0 < w <= 1 or not 0 < h <= 1 or
                    not w/2 - 1e-8 <= x <= 1 - w/2 + 1e-8 or
                    not h/2 - 1e-8 <= y <= 1 - h/2 + 1e-8):
                raise ValueError("YOLO 類別或框選範圍無效")
    token = uuid.uuid4().hex
    root = Path(root)
    relative = photo_storage.save(root / label, token, shape, jpeg, point)
    image = root / label / relative
    sidecar = image.with_suffix(".json")
    temporary = sidecar.with_suffix(".part")
    label_file = image.with_suffix(".txt")
    try:
        meta = {"image": image.relative_to(root).as_posix(), "label": label, "sign": sign,
                "sign_authenticity": authenticity, "cone_placement": cone, "zone": zone.strip() or None,
                "session": session.strip(), "station": station.strip() or None, "target": point}
        temporary.write_text(json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8")
        if boxes is not None:
            save_boxes(label_file, boxes)
        temporary.replace(sidecar)
    except BaseException:
        if label_file.exists():
            label_file.unlink()
        image.unlink()
        raise
    finally:
        if temporary.exists():
            temporary.unlink()
    return image.relative_to(root).as_posix()


def samples(root, issues=None):
    root = Path(root)
    for label in LABELS + ("decoy",):
        for _, _, source in photo_storage.samples(root / label):
            image = Path(source)
            metadata = image.with_suffix(".json")
            if metadata.is_file() and not metadata.is_symlink():
                yield label, image, metadata
            elif issues is not None:
                issues.append("缺少有效紀錄 " + metadata.name)


def records(root, issues):
    """Report unusable sidecars without losing access to other sessions."""
    for _, image, path in samples(root, issues):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict) or not isinstance(record.get("session"), str):
                raise ValueError("場次格式錯誤")
            session = record["session"].strip()
            if not session or "target" not in record:
                raise ValueError("缺少場次或目標欄位")
            point = record["target"]
            if point is not None and (
                    not isinstance(point, list) or len(point) != 2 or
                    not all(type(v) in (int, float) and 0 <= v <= 1 for v in point)):
                raise ValueError("目標點格式錯誤")
        except (OSError, ValueError) as exc:
            issues.append("{} ({})".format(path.name, exc))
            continue
        yield image, path, session, point


def pack(root, destination, session=None, issues=None):
    root = Path(root)
    destination = Path(destination)
    errors = [] if issues is None else issues
    rows = [(image, meta) for image, meta, name, _ in records(root, errors)
            if session is None or name == session]
    if errors and issues is None:
        raise ValueError("採集紀錄損壞：" + errors[0])
    if not rows:
        raise ValueError("無可打包照片，" + errors[0] if errors else "請先採集照片")
    destination.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with zipfile.ZipFile(str(destination), "x", zipfile.ZIP_DEFLATED) as archive:
            created = True
            archive.writestr("classes.txt", "\n".join(OBJECTS) + "\n")
            for image, meta in rows:
                label = image.with_suffix(".txt")
                if label.is_file() and not label.is_symlink():
                    archive.write(str(label), label.relative_to(root).as_posix())
                for path in (image, meta):
                    archive.write(str(path), path.relative_to(root).as_posix())
    except BaseException:
        if created:
            destination.unlink()
        raise
    return destination
