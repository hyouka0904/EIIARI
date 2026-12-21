"""Prepare the installed Final perception models in the current JetBot environment."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import tempfile

from .deploy import prepare_detector

OBSTACLE_SHA256 = "cf1f7a19017575d6def518b887781a613b595a0d1ac2cb6f5559e2b1d2498558"
MAX_MODEL_BYTES = 16 * 1024 * 1024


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


def final_engine(runs):
    runs = Path(runs)
    canonical = runs / "final.engine"
    if canonical.is_file():
        return canonical
    engines = [p for p in runs.rglob("*.engine") if "team_v4" not in p.relative_to(runs).parts]
    return max(engines, key=lambda p: (p.stat().st_mtime, str(p))) if engines else None


def final_source(runs):
    runs = Path(runs)
    models = [p for p in runs.rglob("best.onnx") if "team_v4" not in p.relative_to(runs).parts]
    return max(models, key=lambda p: (p.stat().st_mtime, str(p))) if models else None


def pending(runs):
    return ((obstacle_path(runs).is_file() and not obstacle_engine(runs).is_file())
            or (final_engine(runs) is None and final_source(runs) is not None)
            or (lane_available(runs) and not (lane_folder(runs) / "best_steering_model_xy_trt.pth").is_file()))


def import_obstacle(runs, name, content):
    if len(content) > MAX_MODEL_BYTES or not name.lower().endswith((".onnx", ".onnx.gz")):
        raise ValueError("請選 Final 五類模型的 .onnx 或 .onnx.gz")
    if name.lower().endswith(".gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(content)) as compressed:
            content = compressed.read(MAX_MODEL_BYTES + 1)
    if len(content) > MAX_MODEL_BYTES or hashlib.sha256(content).hexdigest() != OBSTACLE_SHA256:
        raise ValueError("模型內容與 Final 五類模型校驗值不符")
    target = obstacle_path(runs)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(target.parent)) as directory:
        candidate = Path(directory) / target.name
        candidate.write_bytes(content)
        candidate.replace(target)


def prepare(runs):
    source = obstacle_path(runs)
    if source.is_file() and not obstacle_engine(runs).is_file():
        if hashlib.sha256(source.read_bytes()).hexdigest() != OBSTACLE_SHA256:
            raise ValueError("本機五類 ONNX 的校驗值不符")
        print("建置五類 TensorRT 引擎", flush=True)
        prepare_detector(source, obstacle_engine(runs), "team")
    source = final_source(runs)
    if final_engine(runs) is None and source is not None:
        print("建置八類 TensorRT 引擎", flush=True)
        prepare_detector(source, source.with_suffix(".engine"), "final")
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
