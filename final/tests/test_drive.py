import unittest

import numpy as np
from unittest.mock import patch

from final.classes import OBJECTS, TEAM_OBJECTS
from final.drive import DeliveryDrive
from final.mission import RoadMap


class DriveTest(unittest.TestCase):
    def setUp(self):
        roads = RoadMap()
        for i, station in enumerate("ABCD"):
            roads.add_node(station, i, i, marker=station)
        roads.add_edge("A", "B", zone="green")
        roads.add_edge("A", "C", turn="left", cost=2)
        roads.add_edge("C", "B")
        roads.add_edge("B", "D")
        with patch("final.drive.TrtYOLO11"):
            self.driver = DeliveryDrive("unused.engine", roads, "A", "B", "D")

    def tick(self, now, marker=None, name=None, lane=320):
        boxes = [[130, 70, 190, 170]] if name else []
        scores = [.95] if name else []
        ids = [OBJECTS.index({"blocked": "real_blocked"}.get(name, name))] if name else []
        return self.driver.command((now, (240, 320), marker, lane, boxes, scores, ids),
                                   now, .12, .5, .15)

    def test_repeat_frame_cannot_confirm_start(self):
        self.tick(1., "A")
        self.assertEqual(self.tick(1., "A")[0], (0., 0.))
        self.assertIsNone(self.driver.edge)
        self.assertGreater(self.tick(1.1, "A")[0][0], 0)

    def test_vehicle_stop_preserves_only_unfinished_turn(self):
        self.tick(1., "A")
        self.tick(1.1, "A", "cone")
        for now in (1.2, 1.6):
            self.assertEqual(self.tick(now, name="vehicle")[0], (0., 0.))
            self.assertEqual(self.driver.turn_deadline, 0.)
        self.assertEqual(self.tick(1.8)[1], "left")
        self.assertAlmostEqual(self.driver.turn_deadline, 2.05)
        self.assertEqual(self.tick(2.06)[1], "free")

    def test_restart_after_vehicle_stop_ramps_from_rest(self):
        self.tick(1., "A")
        first = self.tick(1.1, "A")[0]
        self.assertGreater(self.tick(1.3)[0][0], first[0])
        self.assertEqual(self.tick(1.4, name="vehicle")[0], (0., 0.))
        self.assertEqual(self.tick(1.5)[0], first)

    def test_road_closure_is_latched(self):
        self.tick(1., "A")
        self.assertGreater(self.tick(1.1, "A")[0][0], 0)
        self.assertTrue(self.tick(1.2, "A", "blocked")[2])
        self.assertTrue(self.tick(1.3)[2])

    def test_next_marker_cannot_skip_start_localization(self):
        self.tick(1., "B")
        self.assertEqual(self.tick(1.1, "B")[0], (0., 0.))
        self.assertEqual(self.driver.mission.position, "A")
        self.tick(1.2, "A")
        self.assertGreater(self.tick(1.3, "A")[0][0], 0)
        self.tick(1.4, "D")
        self.assertTrue(self.tick(1.5, "D")[2])
        self.assertEqual(self.driver.mission.position, "A")

    def test_cone_forces_left_and_manual_pickup(self):
        self.tick(1., "A")
        wheels, status, fault = self.tick(1.1, "A", "cone")
        self.assertEqual(status, "left")
        self.assertLess(wheels[0], 0)
        self.assertFalse(fault)
        self.assertEqual(self.driver.mission.route, ["A", "C", "B"])
        self.tick(2., "C")
        self.tick(2.1, "C")
        self.tick(3., "B")
        self.assertEqual(self.tick(3.1, "B")[0], (0., 0.))
        self.assertEqual(self.driver.mission.phase, "await_pickup")
        self.driver.confirm(True)
        self.assertGreater(self.tick(3.2, "B")[0][0], 0)

    def test_teammate_model_brakes_for_cone_in_normal_segment(self):
        roads = self.driver.mission.roads
        roads.edges["A", "B"]["zone"] = ""
        with patch("final.drive.TrtYOLO11") as detector:
            self.driver = DeliveryDrive("team.engine", roads, "A", "B", "D")
        detector.assert_called_once_with("team.engine", num_classes=5)
        self.tick(1., "A")
        wheels, status, fault = self.driver.command(
            (1.1, (240, 320), "A", 320, [[130, 70, 190, 195]], [.95], [OBJECTS.index("cone")]),
            1.1, .12, .5, .15)
        self.assertEqual(wheels, (0., 0.))
        self.assertIn("角錐", status)
        self.assertTrue(fault)

    def test_target_on_sign_stops_and_requires_three_clear_frames(self):
        for x in (-.5, .5):
            with patch("final.drive.TrtYOLO11"), patch("final.drive.TeamLane"):
                driver = DeliveryDrive("unused.engine", self.driver.mission.roads, "A", "B", "D",
                                       lane_folder="lane")
            def run(t, boxes):
                obs = (t, (240, 320), "A", ((x, .2), 0.), boxes,
                       [.9] * len(boxes), [OBJECTS.index("real_pedestrian")] * len(boxes))
                return driver.command(obs, t, .15, .5, .15)[0]

            cx = 160 * (1 + x)
            for i in range(8):
                run(1 + .05 * i, [])
            self.assertEqual(run(1.4, [[cx-20, 90, cx+20, 170]]), (0., 0.))
            self.assertEqual(run(1.5, []), (0., 0.))
            self.assertEqual(run(1.6, []), (0., 0.))
            self.assertGreater(run(1.7, [[5, 20, 40, 90]])[0], 0.)

    def test_tape_target_on_sign_stops(self):
        self.tick(1., "A")
        self.assertEqual(self.tick(1.1, "A", "real_pedestrian")[0], (0., 0.))

    def test_coordconv_keeps_steering_at_low_power(self):
        roads = self.driver.mission.roads
        for power in (.03, .08, .15, .16):
            for x in (-.3, .3):
                with patch("final.drive.TrtYOLO11"), patch("final.drive.TeamLane"):
                    driver = DeliveryDrive("unused.engine", roads, "A", "B", "D", lane_folder="lane")
                for i in range(20):
                    now = i * .05
                    observation = (now, (240, 320), "A", ((x, .2), 0.), [], [], [])
                    wheels, status, fault = driver.command(observation, now, power, .5, .15)
                self.assertFalse(fault, status)
                self.assertGreater((wheels[0] - wheels[1]) * x, 0)
                self.assertAlmostEqual(max(wheels), power)
                self.assertAlmostEqual(min(wheels), .75 * power)

    def test_lane_geometry_constrains_model_before_motor_control(self):
        with patch("final.drive.TrtYOLO11"), patch("final.drive.TeamLane"):
            driver = DeliveryDrive("unused.engine", self.driver.mission.roads, "A", "B", "D",
                                   lane_folder="lane")
        driver.team_lane.predict.return_value = (.9, 0.)
        driver.detector.detect.return_value = (np.empty((0, 4)), np.array([]), np.array([], int))
        lines = [(64, 480, 192, 240), (576, 480, 448, 240)]
        frame = np.zeros((240, 320, 3), np.uint8)
        with patch("final.station.marker_id", return_value="A"), patch.object(driver.rail, "check", return_value=None), \
                patch("final.drive.road.get_average_lines", return_value=lines), \
                patch.object(driver.lane, "step", wraps=driver.lane.step) as step:
            for t in (1., 1.1):
                driver.command(driver.observe(frame, t), t, .15, .5, .15)
            self.assertAlmostEqual(step.call_args[0][0][0], .256)
            self.assertEqual(driver.lane_preview[1], (.9, 0.))

    def test_team_lane_uses_normalized_target_and_stops_on_invalid_prediction(self):
        roads = self.driver.mission.roads
        with patch("final.drive.TrtYOLO11"), patch("final.drive.TeamLane"):
            self.driver = DeliveryDrive("unused.engine", roads, "A", "B", "D", lane_folder="lane")
        self.tick(1., "A", lane=((.12, -.2), 0.))
        self.assertGreater(self.tick(1.1, "A", lane=((.12, -.2), 0.))[0][0], 0.)
        self.assertEqual(self.tick(1.2, "A", lane=((float("nan"), -.2), 0.))[0], (0., 0.))

    def test_installed_models_share_one_detector_and_class_dispatch(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from final.model_contract import manifest_path
        from final.prepare import obstacle_engine

        for legacy_name, names, expected in (
                ("five", TEAM_OBJECTS, "cone"), ("eight", OBJECTS, "unknown_sign"),
                ("subset", ("vehicle", "rail"), "real_rail")):
            with self.subTest(model=legacy_name), TemporaryDirectory() as directory, patch("final.drive.TrtYOLO11") as detector:
                runs = Path(directory)
                engine = obstacle_engine(runs) if legacy_name == "five" else runs / "final.engine"
                engine.parent.mkdir(parents=True, exist_ok=True)
                engine.touch()
                if legacy_name == "subset":
                    manifest_path(engine).write_text('["vehicle", "rail"]')
                drive = DeliveryDrive.from_installed_models(runs, self.driver.mission.roads, "A", "B", "D")
                detector.assert_called_once_with(engine, num_classes=len(names))
                detector.return_value.detect.return_value = (
                    np.asarray([[10, 30, 50, 90]]), np.asarray([.8]), np.asarray([len(names)-1]))
                with patch("final.station.marker_id"), patch("final.drive.road.get_average_lines"), \
                        patch("final.drive.road.lane_center"):
                    observation = drive.observe(np.zeros((240, 320, 3), dtype=np.uint8), 1.)
                self.assertEqual(observation[-1].tolist(), [OBJECTS.index(expected)])
                detector.return_value.detect.assert_called_once()

    def test_trim_only_reduces_forward_power(self):
        self.driver.motor_trim = .02
        with patch.object(self.driver, '_command') as command:
            for wheels, expected in [((.15, .15), (.15, .147)),
                                     ((-.1, .1), (-.1, .1)), ((0., 0.), (0., 0.))]:
                command.return_value = wheels, 'ok', False
                np.testing.assert_allclose(self.tick(1.)[0], expected)

    def test_intervening_vehicle_frame_breaks_marker_streak(self):
        self.tick(1., "A")
        self.tick(1.1, None, "vehicle")
        self.assertEqual(self.tick(1.2, "A")[0], (0., 0.))
        self.assertIsNone(self.driver.edge)
        self.assertGreater(self.tick(1.3, "A")[0][0], 0)
