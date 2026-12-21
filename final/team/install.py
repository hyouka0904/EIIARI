"""Install the teammate Final v4 assets and build engines on the target JetBot."""
import argparse
from pathlib import Path
import re
import shutil
import sys
import subprocess
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--lane-weights", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "runs" / "team_v4"
    with ZipFile(args.bundle) as archive:
        prefix = "final_resnet_v4/models/"
        allowed = re.compile(r"lane/(?:manifest\.json|sanity/(?:expected\.json|[\w.-]+\.jpg))\Z")
        entries = [(entry, entry.filename[len(prefix):]) for entry in archive.infolist()
                   if entry.filename.startswith(prefix) and not entry.is_dir()]
        selected = [(entry, name) for entry, name in entries
                    if name == "objects/best.onnx" or allowed.fullmatch(name)]
        required = {"objects/best.onnx", "lane/manifest.json", "lane/sanity/expected.json"}
        if not required.issubset(name for _, name in selected):
            raise ValueError("ZIP 缺少 v4 偵測模型或循線校驗資料")
        for entry, name in selected:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
    subprocess.run([sys.executable, "-m", "final.deploy", "--detector", "team",
                    "--onnx", str(root / "objects" / "best.onnx"),
                    "--engine", str(root / "objects.engine")], check=True)
    if args.lane_weights is not None:
        lane = root / "lane"
        target = lane / "best_steering_model_xy.pth"
        if args.lane_weights.resolve() != target.resolve():
            shutil.copyfile(str(args.lane_weights), str(target))
        from project7.team.road_following.deploy import build_trt
        print(build_trt(lane))
    else:
        print("五類引擎已部署。取得循線原始權重後可用 --lane-weights 轉換 CoordConv。")


if __name__ == "__main__":
    main()
