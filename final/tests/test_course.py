import unittest
from unittest.mock import patch

import numpy as np

from final.classes import OBJECTS
from final.drive import CourseDrive


class CourseTest(unittest.TestCase):
    def setUp(self):
        with patch("final.drive.TrtYOLO11"), patch("final.drive.TeamLane"):
            self.drive = CourseDrive("test.engine", lane_folder="mock", class_names=OBJECTS)

    def tick(self, t, *names, **kwargs):
        boxes = [kwargs.get("box", [130, 70, 190, 170])] * len(names)
        point = kwargs.get("lane", (0., .6))
        center = None if point is None else (point, kwargs.get("limits"))
        obs = (t, (240, 320), None, center, boxes, [kwargs.get("score", .9)] * len(names),
               [OBJECTS.index(n) for n in names])
        return self.drive.command(obs, t, .15, .5, .17)

    def test_no_route_timeout_and_no_motion_without_lane(self):
        self.assertGreater(min(self.tick(1.)[0]), 0)
        self.assertEqual(self.tick(1.1, lane=None)[0], (0., 0.))
        for i in range(140):
            self.assertGreater(min(self.tick(1.2 + i / 10.)[0]), 0)

    def test_fork_and_cone_do_not_override_model(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        frame[:, 16:24] = frame[:, 80:88] = frame[:, 232:240] = 255
        self.drive.detector.detect.return_value = (np.array([[130, 70, 190, 170]]),
                                                   np.array([.95]), np.array([5]))
        for t, x in ((1., -.45), (1.1, .45)):
            self.drive.team_lane.predict.return_value = (x, .6)
            with patch("final.drive.road.get_average_lines", return_value=[]):
                obs = self.drive.observe(frame, t)
            self.assertIs(self.drive.team_lane.predict.call_args[0][0], frame)
            self.assertIs(self.drive.detector.detect.call_args[0][0], frame)
            self.assertEqual(obs[3][0], (x, .6))
            with patch.object(self.drive.lane, "step", return_value=(.1, .15, "ok")) as step:
                wheels, _, _ = self.drive.command(obs, t, .15, .5, .17)
                step.assert_called_once_with((x, .6), t)
                np.testing.assert_allclose(wheels, (.07, .105))

    def test_cone_only_scales_both_wheels_or_stops(self):
        for x in (-.55, .55):
            self.drive.lane.reset()
            for i in range(6):
                wheels = self.tick(1. + i * .1 + (2 if x > 0 else 0), "cone", lane=(x, .6))[0]
            self.assertGreater((wheels[0] - wheels[1]) * x, 0)
            self.assertGreater(min(wheels), 0)
        self.assertEqual(self.tick(4., "cone", box=[120, 100, 200, 220])[0], (0., 0.))

    def test_tape_can_stop_but_cannot_clip_or_replace_prediction(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        self.drive.detector.detect.return_value = (np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int))
        lines = [[160, 479, 160, 240], [480, 479, 480, 240]]
        with patch("final.drive.road.get_average_lines", return_value=lines):
            self.drive.team_lane.predict.return_value = (.7, .6)
            obs = self.drive.observe(frame, 1.)
            self.assertEqual(obs[3][0], (.7, .6))
            self.assertEqual(self.drive.command(obs, 1., .15, .5, .17)[0], (0., 0.))
            self.drive.team_lane.predict.return_value = (float("nan"), .6)
            self.assertIsNone(self.drive.observe(frame, 1.1)[3])

    def test_finish_preempts_rail_or_cone_and_never_restarts(self):
        self.tick(1., "real_rail")
        self.tick(1.1, "real_rail")
        self.assertEqual(self.tick(1.2, "real_rail")[1], "rail")
        for t in (1.3, 1.4, 1.5):
            self.assertEqual(self.tick(t, "cone", "real_stop")[0], (0., 0.))
        self.assertTrue(self.drive.finished)
        self.assertEqual(self.tick(30.)[0], (0., 0.))

    def test_wrong_sign_low_confidence_or_small_box_do_not_finish(self):
        self.tick(1., "decoy_sign")
        self.tick(1.1, "real_stop", score=.3)
        self.tick(1.2, "real_stop", box=[10, 20, 20, 30])
        self.assertFalse(self.drive.finished)

    def test_model_requires_lane_finish_and_cone(self):
        for names in (("cone",), ("real_stop",)):
            with self.assertRaises(ValueError):
                CourseDrive("unused", class_names=names)
        with self.assertRaisesRegex(ValueError, "循線模型"):
            CourseDrive("unused")

    def test_pedestrian_reduces_speed_without_changing_wheel_ratio(self):
        with patch.object(self.drive.lane, "step", return_value=(.15, .09, "ok")):
            wheels, status, _ = self.tick(1., "real_pedestrian", box=[5, 10, 60, 90])
            self.assertEqual(status, "pedestrian")
            np.testing.assert_allclose(wheels, (.105, .063))

    def test_off_path_or_low_confidence_cone_does_not_change_speed(self):
        with patch.object(self.drive.lane, "step", return_value=(.15, .09, "ok")):
            for t, kw in ((1., dict(box=[5, 90, 60, 180])), (1.1, dict(score=.3))):
                self.assertEqual(self.tick(t, "cone", **kw)[0], (.15, .09))

    def test_blocked_and_vehicle_preempt_lane(self):
        self.assertEqual(self.tick(1., "vehicle")[0], (0., 0.))
        self.assertGreater(min(self.tick(1.1)[0]), 0)
        self.assertTrue(self.tick(1.2, "real_blocked")[2])
        self.assertEqual(self.tick(1.3)[0], (0., 0.))

    def test_distance_gates_no_legacy_stop_or_steering_change(self):
        with patch.object(self.drive.lane, "step", return_value=(.14, .10, "ok")):
            for i in range(4):
                # The old fixed threshold and the old middle-of-frame guard both fired here.
                wheels = self.tick(1. + i*.1, "real_stop", box=[134, 72, 186, 125])[0]
                np.testing.assert_allclose(wheels, (.098, .07))
            self.assertFalse(self.drive.finished)
            self.assertEqual(self.tick(1.4, "real_stop", box=[140, 10, 200, 80])[0], (.14, .10))
            self.assertFalse(self.drive.signs.hits)
            for t in (1.5, 1.6):
                self.assertGreater(min(self.tick(t, "real_stop")[0]), 0)
            self.assertEqual(self.tick(1.7, "real_stop")[0], (0., 0.))
            self.assertTrue(self.drive.finished)

    def test_duplicate_missing_and_unmatched_boxes_cannot_confirm(self):
        self.tick(1., "real_stop")
        self.tick(1., "real_stop")
        self.tick(1.1, "real_stop")
        self.assertFalse(self.drive.finished)
        self.tick(1.2)
        self.tick(1.3, "real_stop")
        self.tick(1.4, "real_stop")
        self.tick(1.5, "real_stop", box=[5, 70, 65, 170])
        self.assertEqual(self.drive.signs.hits["real_stop"], 1)
        self.tick(2.2, "real_stop", box=[5, 70, 65, 170])
        self.assertEqual(self.drive.signs.hits["real_stop"], 1)
        self.assertFalse(self.drive.finished)

    def test_rail_waits_once_then_releases_same_board(self):
        for t in (1., 1.1, 1.2):
            self.tick(t, "real_rail", box=[5, 60, 65, 150])
        for i in range(1, 50):
            self.assertEqual(self.tick(1.2 + i/10, "real_rail", box=[5, 60, 65, 150])[1], "rail")
        self.assertGreater(min(self.tick(6.3, "real_rail", box=[5, 60, 65, 150])[0]), 0)

    def test_custom_gates_and_emergency_brake(self):
        from final.signs import SignMonitor
        self.drive.signs = SignMonitor({"real_stop": (100, 40, 240, 90)}, 2)
        for t in (1., 1.1, 1.2):
            self.assertGreater(min(self.tick(t, "real_stop")[0]), 0)
        self.assertEqual(self.tick(1.3, "real_stop", box=[130, 90, 190, 200])[0], (0., 0.))
        self.assertFalse(self.drive.finished)
        for t in (1.4, 1.5):
            self.tick(t, "real_stop", box=[100, 90, 230, 220])
        self.assertTrue(self.drive.finished)
        with self.assertRaises(ValueError):
            SignMonitor({"real_stop": (128, 40, 80, 60)})

    def test_pedestrian_and_closure_have_independent_thresholds(self):
        from final.signs import SignMonitor
        self.drive.signs = SignMonitor(action_edges={"real_pedestrian": 180, "real_blocked": 120})
        self.assertEqual(self.tick(1., "real_pedestrian", box=[5, 10, 60, 90])[1], "follow")
        self.assertTrue(self.tick(1.1, "real_blocked", box=[5, 10, 60, 90])[2])
