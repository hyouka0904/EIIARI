import unittest

import numpy as np
from unittest.mock import patch

from final.classes import OBJECTS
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
        ids = [OBJECTS.index(name)] if name else []
        return self.driver.command((now, (240, 320), marker, lane, boxes, scores, ids),
                                   now, .12, .5, .15)

    def test_decoy_ignored_real_closure_is_latched(self):
        self.tick(1., "A")
        self.assertGreater(self.tick(1.1, "A", "decoy_sign")[0][0], 0)
        self.assertEqual(self.tick(1.2, "A", "unknown_sign")[0], (0., 0.))
        self.assertTrue(self.tick(1.3, "A", "real_blocked")[2])
        self.assertTrue(self.tick(1.4)[2])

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
            self.driver = DeliveryDrive("team.engine", roads, "A", "B", "D", detector_mode="team")
        detector.assert_called_once_with("team.engine", num_classes=5)
        self.tick(1., "A")
        wheels, status, fault = self.driver.command(
            (1.1, (240, 320), "A", 320, [[130, 70, 190, 195]], [.95], [4]),
            1.1, .12, .5, .15)
        self.assertEqual(wheels, (0., 0.))
        self.assertIn("角錐", status)
        self.assertTrue(fault)

    def test_team_lane_uses_normalized_target_and_stops_on_invalid_prediction(self):
        roads = self.driver.mission.roads
        with patch("final.drive.TrtYOLO11"), patch("final.drive.TeamLane"):
            self.driver = DeliveryDrive("unused.engine", roads, "A", "B", "D", lane_folder="lane")
        self.tick(1., "A", lane=((.12, -.2), 0.))
        self.assertGreater(self.tick(1.1, "A", lane=((.12, -.2), 0.))[0][0], 0.)
        self.assertEqual(self.tick(1.2, "A", lane=((float("nan"), -.2), 0.))[0], (0., 0.))

    def test_integrated_observation_keeps_only_teammate_cones(self):
        roads = self.driver.mission.roads
        primary = (np.asarray([[10, 30, 50, 90]]), np.asarray([.8]), np.asarray([4]))
        auxiliary = (np.asarray([[10, 30, 55, 90], [100, 70, 200, 170]]),
                     np.asarray([.9, .95]), np.asarray([0, 4]))
        with patch("final.drive.TrtYOLO11") as detector:
            detector.return_value.detect.return_value = primary
            self.driver = DeliveryDrive("final.engine", roads, "A", "B", "D", team_engine="team.engine")
            detector.return_value.detect.side_effect = [primary, auxiliary]
            with patch("final.station.marker_id"), patch("final.drive.road.get_average_lines"), \
                    patch("final.drive.road.lane_center"):
                observation = self.driver.observe(np.zeros((240, 320, 3), dtype=np.uint8), 1.)
        self.assertEqual(observation[-1].tolist(), [4, 5])
        self.assertEqual([c.kwargs["num_classes"] for c in detector.call_args_list], [8, 5])
