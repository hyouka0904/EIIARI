"""Import and activate one private detector on the local JetBot."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import tempfile

from .classes import OBJECTS, TEAM_OBJECTS
from .deploy import prepare_detector
from .model_contract import onnx_labels, read_manifest

MAX_MODEL_BYTES = 64 * 1024 * 1024


def obstacle_path(runs):
    return Path(runs) / "team_v4" / "objects" / "best.onnx"


def obstacle_engine(runs):
    return Path(runs) / "team_v4" / "objects.engine"


def lane_folder(runs):
    return Path(runs) / "team_v4" / "lane"


def lane_available(runs):
    folder = lane_folder(runs)
    return all((folder / name).is_file() for name in
               ("manifest.json", "best_steering_model_xy.pth", "sanity/expected.json"))


def active_model(runs):
    runs = Path(runs)
    pointer = runs / "active-detector.txt"
    if pointer.is_file():
        token = pointer.read_text(encoding="utf-8").strip()
        if len(token) != 64 or any(c not in "0123456789abcdef" for c in token):
            raise ValueError("Final 模型索引不正確")
        engine = runs / "detectors" / token / "model.engine"
        if not engine.is_file():
            raise ValueError("已啟用的模型引擎找不到，請重新載入 ONNX")
        return engine, read_manifest(engine)
    # Compatibility for artifacts previously produced at these documented paths.
    for engine, names in ((obstacle_engine(runs), TEAM_OBJECTS), (runs / "final.engine", OBJECTS)):
        if engine.is_file():
            return engine, read_manifest(engine, names)
    return None


def pending(runs):
    runs = Path(runs)
    return ((runs / "pending-detector.onnx").is_file()
            or (obstacle_path(runs).is_file() and active_model(runs) is None)
            or (lane_available(runs) and not (lane_folder(runs) / "best_steering_model_xy_trt.pth").is_file()))


def import_obstacle(runs, name, content):
    if len(content) > MAX_MODEL_BYTES or not name.lower().endswith((".onnx", ".onnx.gz")):
        raise ValueError("請選 .onnx 或 .onnx.gz 模型")
    if name.lower().endswith(".gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(content)) as compressed:
            content = compressed.read(MAX_MODEL_BYTES + 1)
    if len(content) > MAX_MODEL_BYTES:
        raise ValueError("ONNX 解壓大小超過 64 MiB")
    onnx_labels(content)
    runs = Path(runs)
    runs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(runs)) as directory:
        candidate = Path(directory) / "model.onnx"
        candidate.write_bytes(content)
        candidate.replace(runs / "pending-detector.onnx")


def prepare(runs):
    runs = Path(runs)
    staged = runs / "pending-detector.onnx"
    if staged.is_file():
        token = hashlib.sha256(staged.read_bytes()).hexdigest()
        target = runs / "detectors" / token / "model.engine"
        print("建置 Final TensorRT 引擎", flush=True)
        prepare_detector(staged, target)
        with tempfile.TemporaryDirectory(dir=str(runs)) as directory:
            pointer = Path(directory) / "active-detector.txt"
            pointer.write_text(token + "\n", encoding="utf-8")
            pointer.replace(runs / pointer.name)
        staged.unlink()
    elif obstacle_path(runs).is_file() and active_model(runs) is None:
        prepare_detector(obstacle_path(runs), obstacle_engine(runs))
    folder = lane_folder(runs)
    if lane_available(runs) and not (folder / "best_steering_model_xy_trt.pth").is_file():
        from project7.team.road_following.deploy import build_trt

        print("建置 CoordConv TensorRT 權重", flush=True)
        build_trt(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    prepare(parser.parse_args().runs)


if __name__ == "__main__":
    main()
