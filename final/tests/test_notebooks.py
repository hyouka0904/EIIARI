"""Exercise the notebook callbacks with isolated data and no JetBot hardware."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np


def notebook(name):
    path = Path(__file__).resolve().parents[1] / (name + ".ipynb")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    scope = {}
    with patch("IPython.display.display"):
        exec(source.split('if globals().get("panel")')[0], scope)
    return scope


class PanelTests(unittest.TestCase):
    def test_hold_release_timeout_and_stop(self):
        ns = notebook("Capture")
        with TemporaryDirectory() as tmp:
            ns["CAPTURE"] = Path(tmp)
            panel = ns["CapturePanel"]()
            car = panel.car = Mock(active=False, preview=None, error=None)
            for key in panel.keys:
                panel.signal.value = "1:down:" + key
                panel.signal.value = "2:hold:" + key
                car.move.assert_called_with(key)
                panel.signal.value = "3:up:" + key
                car.move.assert_called_with(None)
            panel.signal.value = "4:down:w"
            panel.key_until = 0
            panel.signal.value = "5:hold:w"
            car.move.assert_called_with(None)
            panel.signal.value = "6:down:d"
            panel.stop_button.click()
            panel.signal.value = "7:hold:d"
            car.move.assert_called_with(None)
            panel.pending = True
            panel.signal.value = "8:down:w"
            car.move.assert_called_with(None)
            panel.close()
            self.assertFalse(panel.pending)

    def test_capture_does_not_reuse_fake_sign_label(self):
        ns = notebook("Capture")
        with TemporaryDirectory() as tmp:
            ns["CAPTURE"] = Path(tmp)
            panel = ns["CapturePanel"]()
            panel.sign.value = "decoy"
            self.assertEqual(panel.authenticity.value, "fake")
            panel.sign.value = "stop"
            self.assertEqual(panel.authenticity.value, "unknown")

    def test_can_navigate_past_corrupt_image(self):
        ns = notebook("Annotate")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "images/train"
            folder.mkdir(parents=True)
            (folder / "a.jpg").write_bytes(b"invalid")
            cv2.imwrite(str(folder / "b.jpg"), np.zeros((48, 64, 3), np.uint8))
            ns["root"].value = tmp
            ns["reload"]()
            self.assertIsNone(ns["frame"])
            self.assertFalse(ns["next_button"].disabled)
            ns["next_button"].click()
            self.assertIsNotNone(ns["frame"])
            ns["empty_button"].click()
            self.assertTrue((Path(tmp) / "labels/train/b.txt").is_file())

    def test_release_resets_start_controls(self):
        ns = notebook("Inference")
        with TemporaryDirectory() as tmp:
            ns["RUNS"] = ns["FILES"] = Path(tmp)
            panel = ns["MissionPanel"]()
            panel.car = Mock(active=False)
            panel.confirmed.value = True
            panel.start_button.disabled = False
            panel.trim.disabled = True
            self.assertTrue(panel.close())
            self.assertTrue(panel.start_button.disabled)
            self.assertFalse(panel.trim.disabled)
            self.assertFalse(panel.confirmed.value)

    def test_split_change_cannot_write_stale_image(self):
        ns = notebook("Annotate")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "images/train"
            folder.mkdir(parents=True)
            cv2.imwrite(str(folder / "photo.jpg"), np.zeros((48, 64, 3), np.uint8))
            ns["root"].value = tmp
            ns["reload"]()
            ns["split"].value = "val"
            self.assertIsNone(ns["frame"])
            self.assertTrue(ns["empty_button"].disabled)
            ns["save"](True)
            self.assertFalse((Path(tmp) / "labels/train/photo.txt").exists())

    def test_course_starts_without_map_and_finish_requires_new_confirmation(self):
        import time
        ns = notebook("Inference")
        with TemporaryDirectory() as tmp, patch("final.drive.TrtYOLO11") as model:
            ns["RUNS"] = Path(tmp)
            (ns["RUNS"] / "final.engine").touch()
            panel = ns["MissionPanel"]()
            panel.check_ready()
            self.assertIn("循線模型", panel.preflight.value)
            self.assertTrue(panel.start_button.disabled)
            folder = panel.lane_folder
            (folder / "sanity").mkdir(parents=True)
            for name in ("manifest.json", "best_steering_model_xy.pth", "sanity/expected.json",
                         "best_steering_model_xy_trt.pth"):
                (folder / name).touch()
            frame = np.zeros((240, 320, 3), np.uint8)
            car = panel.car = Mock(active=False, error=None, preview=frame, frame_at=time.monotonic())
            model.return_value.detect.return_value = (np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int))
            car.start_auto.return_value = True
            panel.confirmed.value = True
            self.assertFalse(panel.start_button.disabled)
            with patch("final.drive.TeamLane") as lane:
                lane.return_value.predict.return_value = (.0, .6)
                panel.start_button.click()
            car.start_auto.assert_called_once_with(panel.detector)
            car.active = True
            drive = panel.detector
            for t in (1., 1.1, 1.2):
                obs = (t, (240, 320), None, ((0., .6), None), [[130, 70, 190, 170]], [.95], [0])
                wheels = drive.command(obs, t, .15, .5, .17)[0]
            self.assertEqual(wheels, (0., 0.))
            panel.refresh()
            car.stop.assert_called_once()
            self.assertIn("已到終點", panel.status.value)
            car.active = False
            panel.refresh()
            self.assertFalse(panel.confirmed.value)
            self.assertTrue(panel.start_button.disabled)
            panel.close()

    def test_capture_point_and_multiple_yolo_tags_in_one_zip(self):
        from zipfile import ZipFile
        ns = notebook("Capture")
        with TemporaryDirectory() as tmp:
            ns["DATA"] = Path(tmp)
            ns["CAPTURE"] = Path(tmp) / "capture"
            panel = ns["CapturePanel"]()
            def click(x, y):
                panel.mark(dict(relativeX=x, relativeY=y, boundingRectWidth=320, boundingRectHeight=240))
            panel.draft = np.zeros((480, 640, 3), np.uint8)
            click(160, 180)
            panel.tag.value = 5
            click(16, 24)
            self.assertTrue(panel.save_buttons[0].disabled)
            panel.undo.click()
            self.assertIsNone(panel.first)
            click(32, 24)
            click(96, 72)
            panel.tag.value = 0
            click(240, 48)
            click(160, 96)
            panel.undo.click()
            self.assertEqual(len(panel.boxes), 1)
            click(240, 48)
            click(160, 96)
            panel.save_buttons[0].click()
            self.assertEqual(panel.total, 1)
            self.assertEqual(panel.boxes, [])
            panel.require_point.value = False
            for empty in (True, False):
                panel.draft = np.zeros((480, 640, 3), np.uint8)
                panel.draw()
                panel.empty.value = empty
                panel.save_buttons[0].click()
            panel.pack_button.click()
            with ZipFile(next(Path(tmp).glob("*.zip"))) as archive:
                self.assertEqual(len([p for p in archive.namelist() if p.endswith(".jpg")]), 3)
                self.assertIn("classes.txt", archive.namelist())
                labels = [p for p in archive.namelist() if p.endswith(".txt") and "/" in p]
                self.assertEqual(len(labels), 2)
                self.assertEqual(sum(not archive.read(p) for p in labels), 1)
                boxes = archive.read(next(p for p in labels if "/with_target/" in p)).splitlines()
                self.assertEqual([int(b.split()[0]) for b in boxes], [5, 0])
                np.testing.assert_allclose(list(map(float, boxes[0].split()[1:])), [.2, .2, .2, .2])
                path = next(p for p in archive.namelist() if "/with_target/" in p and p.endswith(".json"))
                self.assertEqual(json.loads(archive.read(path))["target"], [.5, .75])
                image = cv2.imdecode(np.frombuffer(archive.read(path[:-5] + ".jpg"), np.uint8), 1)
                self.assertFalse(image.any())

    def test_calibration_uses_only_detector_and_never_starts_motors(self):
        import time
        ns = notebook("Inference")
        with TemporaryDirectory() as tmp:
            ns["RUNS"] = Path(tmp)
            (ns["RUNS"] / "final.engine").touch()
            ns["TrtYOLO11"] = Mock()
            engine = ns["TrtYOLO11"].return_value
            engine.detect.return_value = (np.array([[30, 170, 170, 310]]), [.96], [0])
            panel = ns["MissionPanel"]()
            car = panel.car = Mock(active=False, error=None, frame_at=time.monotonic(),
                                   preview=np.zeros((480, 640, 3), np.uint8))
            panel.check_ready()
            panel.calibrate.click()
            panel.refresh()
            for text in ("停止牌", "96%", "140 px", "64.6%", "到達停車區"):
                self.assertIn(text, panel.readout.value)
            self.assertTrue(panel.start_button.disabled)
            panel.gates["real_stop"][2].value = 165
            car.preview = car.preview.copy()
            car.frame_at = time.monotonic()
            panel.refresh()
            self.assertIn("減速接近", panel.readout.value)
            car.start_auto.assert_not_called()
            car.stop.assert_called_once()
            panel.calibrate.click()
            engine.close.assert_called_once()
            self.assertIsNone(panel.calibrator)

    def test_keyboard_without_javascript_and_stop_ignores_repeat(self):
        ns = notebook("Capture")
        with TemporaryDirectory() as tmp:
            ns["CAPTURE"] = Path(tmp)
            panel = ns["CapturePanel"]()
            car = panel.car = Mock(active=False, error=None)
            car.move.return_value = (.153, .15)
            for code, key in (("KeyW", "w"), ("KeyA", "a"), ("KeyS", "s"), ("KeyD", "d"),
                              ("ArrowUp", "ArrowUp"), ("ArrowDown", "ArrowDown"),
                              ("ArrowLeft", "ArrowLeft"), ("ArrowRight", "ArrowRight")):
                panel.keyboard(dict(type="keydown", code=code, key="Process"))
                car.move.assert_called_with(key)
                self.assertIn("左輪", panel.input_status.value)
                panel.keyboard(dict(type="keyup", code=code))
                car.move.assert_called_with(None)
            panel.keyboard(dict(type="keydown", code="KeyW"))
            panel.keyboard(dict(type="mouseleave"))
            panel.keyboard(dict(type="keydown", code="KeyW", repeat=True))
            car.move.assert_called_with(None)
            panel.keyboard(dict(type="keydown", code="KeyW", ctrlKey=True))
            car.move.assert_called_with(None)
            panel.close()

    def test_camera_buttons_follow_live_image(self):
        ns = notebook("Capture")
        with TemporaryDirectory() as tmp:
            ns["CAPTURE"] = Path(tmp)
            panel = ns["CapturePanel"]()
            camera, image, buttons, directions = panel.view.children[:4]
            self.assertIs(camera, panel.camera)
            self.assertIs(image, panel.image)
            self.assertEqual(buttons.children, (panel.open_button, panel.stop_button, panel.close_button))
            self.assertIs(directions, panel.key_area)
            panel.car = Mock(active=False, error=None)
            panel.car.move.return_value = (.153, .15)
            panel.keyboard(dict(type="keydown", code="KeyW"))
            panel.keyboard(dict(type="keyup", code="KeyW"))
            self.assertIn("已停止", panel.input_status.value)
            self.assertIn("左輪 0.153", panel.input_status.value)
            panel.close()
