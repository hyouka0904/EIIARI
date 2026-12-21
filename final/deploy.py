"""Validate a Final ONNX and build a JetBot engine without moving motors."""
import argparse
import json
from pathlib import Path
import tempfile

from project6.yolo11n.yolo.yolo_to_onnx import check_onnx
from project7.team.runtime.build_engine import build_engine
from project7.team.runtime.trt_detector import TrtYOLO11

from .model_contract import manifest_path, onnx_labels


def prepare_detector(onnx, engine):
    classes = onnx_labels(Path(onnx).read_bytes())
    # The old Nano image may not have an ONNX Python wheel.
    try:
        check_onnx(onnx, classes)
    except ModuleNotFoundError as error:
        if error.name != "onnx":
            raise
        print("Nano 未裝 onnx，改用 TensorRT 載入及實際推論驗證。")
    destination = Path(engine)
    destination.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np
    with tempfile.TemporaryDirectory(dir=str(destination.parent)) as directory:
        candidate = Path(directory) / "final.engine"
        path = build_engine(onnx, candidate, fp16=True, workspace=256)
        detector = TrtYOLO11(path, num_classes=len(classes))
        try:
            detector.detect(np.zeros((240, 320, 3), dtype=np.uint8), .5)
        finally:
            detector.close()
        metadata = Path(directory) / "classes.json"
        metadata.write_text(json.dumps(classes) + "\n", encoding="utf-8")
        candidate.replace(destination)
        metadata.replace(manifest_path(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--engine", required=True)
    args = parser.parse_args()
    prepare_detector(args.onnx, args.engine)


if __name__ == "__main__":
    main()
