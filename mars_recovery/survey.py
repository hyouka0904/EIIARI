"""Bounded camera survey using Studio's floor odometry."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

LIMIT = 2_000_000_000
RESERVE = 65_536


def stored_bytes(root):
    """Count logical and allocated bytes, whichever is larger per entry."""
    total = 0
    for directory, folders, files in os.walk(str(root), followlinks=False):
        for name in folders + files:
            info = os.lstat(os.path.join(directory, name))
            total += max(info.st_size, info.st_blocks * 512)
    return total


class Budget:
    def __init__(self, root, limit):
        self.root, self.limit = root, limit
        self.used = stored_bytes(root)
        self.block = max(4096, os.statvfs(str(root)).f_frsize)

    def write(self, path, data, closing=False):
        charge = (1 + math.ceil(len(data) / self.block)) * self.block
        reserve = 0 if closing else RESERVE
        free = os.statvfs(str(self.root))
        if (self.used + charge + reserve > self.limit
                or charge + reserve > free.f_bavail * free.f_frsize):
            return False
        stage = path.with_suffix(path.suffix + ".tmp")
        try:
            with stage.open("xb") as stream:
                stream.write(data)
            os.replace(str(stage), str(path))
        except OSError:
            remove_stage(stage)
            raise
        self.used += charge
        return True


def remove_stage(path):
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def collect(camera, odometry, encode, session, budget, duration, interval, radius):
    started = last_frame_at = time.monotonic()
    previous, last_saved = None, float("-inf")
    count, distance, last_pose = 0, 0.0, None
    while time.monotonic() - started < duration:
        now = time.monotonic()
        frame = camera.read()
        if frame is None or frame is previous:
            if now - last_frame_at >= 2:
                return "camera_stalled", count
            time.sleep(0.02)
            continue
        previous, last_frame_at = frame, now
        x, y, yaw, ok = odometry.update(frame)
        if not ok or not all(math.isfinite(value) for value in (x, y, yaw)):
            return "odometry_lost", count
        if last_pose is not None:
            distance += math.hypot(x - last_pose[0], y - last_pose[1])
        last_pose = (x, y)
        if distance > radius:
            return "distance_limit", count
        if now - last_saved < interval:
            continue
        record = {"elapsed_s": round(now - started, 3), "pose_m_rad": [x, y, yaw],
                  "distance_m": round(distance, 3), "inliers": odometry.inliers,
                  "image": "%05d.jpg" % count}
        image = session / record["image"]
        if not budget.write(image, encode(frame)):
            return "storage_limit", count
        if not budget.write(image.with_suffix(".json"), json_bytes(record)):
            image.unlink()
            return "storage_limit", count
        count += 1
        last_saved = now
    return "time_limit", count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Dedicated survey archive root")
    parser.add_argument("--camera", choices=("csi", "dummy"), default="csi")
    parser.add_argument("--budget-bytes", type=int, default=LIMIT)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--max-distance", type=float, default=2)
    parser.add_argument("--calibration", help="Existing Studio camera calibration file")
    parser.add_argument("--camera-height", type=float)
    parser.add_argument("--camera-pitch", type=float)
    args = parser.parse_args()
    if not (2 * RESERVE <= args.budget_bytes <= LIMIT
            and 0 < args.seconds <= 300 and 0.5 <= args.interval <= args.seconds
            and 0 < args.max_distance <= 10):
        parser.error("limits: 131072–2000000000 bytes, 0.5–300 s, 0–10 m")
    if args.camera == "csi" and not (
        args.calibration and args.camera_height and math.isfinite(args.camera_height) and args.camera_height > 0
        and args.camera_pitch is not None and 0 < args.camera_pitch < 90
    ):
        parser.error("CSI requires --calibration, --camera-height (metres) and --camera-pitch (degrees)")

    import cv2
    from studio.tasks.search.camera_model import CameraModel
    from studio.tasks.search.odometry import FloorOdometry

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project4"))
    from camera import open_camera

    model = (CameraModel.from_file(args.calibration, args.camera_height, args.camera_pitch)
             if args.camera == "csi" else CameraModel())
    def encode(frame):
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise OSError("JPEG encoding failed")
        return data.tobytes()

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".survey.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "A survey is already using this archive.\n")
        budget = Budget(args.output, args.budget_bytes)
        space = os.statvfs(str(args.output))
        if (budget.used + 2 * RESERVE > budget.limit
                or 2 * RESERVE > space.f_bavail * space.f_frsize):
            parser.exit(2, "Insufficient space for a new survey.\n")
        session = Path(tempfile.mkdtemp(prefix="survey-", dir=str(args.output)))
        budget.used += budget.block
        camera = None
        reason, count = "camera_error", None
        try:
            camera = open_camera(args.camera, width=model.size, height=model.size)
            reason, count = collect(camera, FloorOdometry(model), encode, session, budget,
                                    args.seconds, args.interval, args.max_distance)
        except KeyboardInterrupt:
            reason = "interrupted"
        except (OSError, RuntimeError, cv2.error) as error:
            print(str(error), file=sys.stderr)
            reason = "capture_error"
        finally:
            try:
                if camera is not None:
                    camera.stop()
            finally:
                if count is None:
                    count = sum(1 for _ in session.glob("*.json"))
                summary = {"stop_reason": reason, "observations": count,
                           "camera": args.camera, "base_location": "unknown"}
                if not budget.write(session / "summary.json", json_bytes(summary), closing=True):
                    print("Insufficient space for survey summary.", file=sys.stderr)
                print(json.dumps(dict(summary, session=str(session))))
    return 0 if reason in ("time_limit", "distance_limit") else 2


if __name__ == "__main__":
    raise SystemExit(main())
