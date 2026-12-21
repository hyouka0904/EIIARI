"""Camera perception and competition rules for the Project 7 vehicle session."""
import math
import threading

import numpy as np

from project6.yolo11n import road
from project7.team.road_following.control import SteeringController
from project7.team.runtime.policy import AvoidancePolicy
from project7.team.runtime.trt_detector import TrtYOLO11
from project7.vehicle import MAX_FRAME_AGE, wheel_values

from .classes import DETECTOR_CLASSES, TEAM_OBJECTS
from .team.lane import TeamLane
from .mission import Delivery


class DeliveryDrive:
    def __init__(self, engine, roads, start, pickup, dropoff, turn_seconds=.35,
                 detector_mode="final", lane_folder=None, rail_fallback=False, line_gain=.05,
                 team_engine=None):
        if not .1 <= turn_seconds <= .75:
            raise ValueError("轉向時間須介於 0.1 和 0.75 秒")
        if any(not node["marker"] for node in roads.nodes.values()):
            raise ValueError("實車地圖須為各站點設定 QR 或 AprilTag")
        self.mission = Delivery(roads, start, pickup, dropoff)
        self.lock = threading.Lock()
        self.turn_seconds = turn_seconds
        self.classes = DETECTOR_CLASSES[detector_mode]
        self.team_lane = TeamLane(lane_folder) if lane_folder is not None else None
        self.rail = None
        if rail_fallback:
            from .team.rail import RailCheck
            self.rail = RailCheck()
        if self.team_lane is None:
            self.lane = SteeringController({"max_dt": MAX_FRAME_AGE})
        else:
            from .team.control import SteeringController as TeamSteering
            self.lane = TeamSteering({"max_dt": MAX_FRAME_AGE, "kp": .12, "kd": .002,
                                      "angle_alpha": .24, "sharp_inner": .055,
                                      "line_margin": .15, "line_gain": line_gain})
        self.detector = TrtYOLO11(engine, num_classes=len(self.classes))
        try:
            self.team_detector = (TrtYOLO11(team_engine, num_classes=len(TEAM_OBJECTS))
                                  if team_engine is not None else None)
        except Exception:
            self.detector.close()
            raise
        self.avoid = AvoidancePolicy(max_age=MAX_FRAME_AGE)
        self.actions = road.reset_actions()
        self.turn_deadline = 0
        self.edge = self.edge_started = None
        self.turn = None
        self.cone_bypass_edge = None
        self.marker_pending = None
        self.marker_hits = 0

    @classmethod
    def from_installed_models(cls, runs, roads, start, pickup, dropoff, **controls):
        from . import prepare as models

        primary = models.final_engine(runs)
        obstacle = models.obstacle_engine(runs)
        obstacle = obstacle if obstacle.is_file() else None
        if primary is None and obstacle is None:
            raise ValueError("請先準備 Final 模型")
        lane = models.lane_folder(runs)
        if not models.lane_available(runs) or not (lane / "best_steering_model_xy_trt.pth").is_file():
            lane = None
        return cls(primary or obstacle, roads, start, pickup, dropoff,
                   detector_mode="final" if primary else "team",
                   team_engine=obstacle if primary else None, lane_folder=lane,
                   rail_fallback=primary is None, **controls)

    def observe(self, frame, taken):
        from .station import marker_id

        marker = marker_id(frame, min_fraction=.12)
        if self.team_lane is None:
            center = road.lane_center(road.get_average_lines(frame, "project4_tape"))
        else:
            from .team.guide import pressure
            point = self.team_lane.predict(frame)
            if np.asarray(point).shape == (2,) and np.isfinite(point).all() and np.max(np.abs(point)) <= 1.25:
                center = point, pressure(frame, self.lane.config["line_margin"])
            else:
                tape = road.lane_center(road.get_average_lines(frame, "project4_tape"))
                center = None if tape is None else ((2 * tape / road.WORK_WIDTH - 1,
                                                     2 * road.LOOKAHEAD_FRACTION - 1), 0.)
        boxes, scores, classes = self.detector.detect(frame, .05)
        if self.team_detector is not None:
            team_boxes, team_scores, team_classes = self.team_detector.detect(frame, .05)
            cones = team_classes == TEAM_OBJECTS.index("cone")
            boxes = np.concatenate((boxes, team_boxes[cones]))
            scores = np.concatenate((scores, team_scores[cones]))
            classes = np.concatenate((classes, np.full(int(np.count_nonzero(cones)), self.classes.index("cone"))))
        if self.rail is not None and not any(int(index) == 2 and score >= .40
                                             for index, score in zip(classes, scores)):
            hit = self.rail.check(frame, taken)
            if hit:
                height, width = frame.shape[:2]
                box = np.asarray(hit["box"]) * [width, height, width, height]
                boxes = np.concatenate((boxes, box[None, :]))
                scores = np.append(scores, hit["confidence"])
                classes = np.append(classes, 2)
        return taken, frame.shape[:2], marker, center, boxes, scores, classes

    def confirm(self, pickup):
        with self.lock:
            if pickup:
                self.mission.confirm_pickup()
            else:
                self.mission.confirm_dropoff()

    def command(self, observation, now, power, threshold, turning):
        with self.lock:
            return self._command(observation, now, power, threshold, turning)

    def _command(self, observation, now, power, threshold, turning):
        taken, (height, width), marker, center, boxes, scores, classes = observation
        if not 0 <= now - taken <= MAX_FRAME_AGE:
            return (0., 0.), "相機或推論逾時", True
        if self.mission.halted:
            return (0., 0.), "道路封閉或任務已停止", True

        signs = []
        hazards = []
        unknown = False
        for box, score, index in zip(boxes, scores, classes):
            if score < threshold:
                continue
            name = self.classes[int(index)]
            if name == "unknown_sign" and road.sign_size(box, width, "longest") >= road.SIGN_SIZE_THRESHOLD:
                unknown = True
            if name.startswith("real_") or name in TEAM_OBJECTS[:4]:
                signs.append((box, (0, 2, 1, 3)[int(index)]))
            elif name in ("cone", "vehicle"):
                x1, y1, x2, y2 = box
                hazards.append((name, [x1 / width, y1 / height, x2 / width, y2 / height], score))
        sign_boxes, sign_classes = zip(*signs) if signs else ((), ())
        left, right, sign = road.apply_signs(1., 1., sign_boxes, sign_classes, width, now, self.actions)
        if sign == "blocked":
            self.mission.halted = True
            return (0., 0.), "道路封閉，保持停車", True
        if unknown:
            return (0., 0.), "路牌真偽待確認，保持停車", False
        if sign in ("stop", "rail"):
            return (0., 0.), sign, False

        if marker != self.marker_pending:
            self.marker_pending, self.marker_hits = marker, 0
        self.marker_hits += 1
        station = None
        if marker and self.marker_hits >= 2:
            station = self.mission.roads.marker_station(marker)
        mission = self.mission
        if mission.phase in ("await_pickup", "await_dropoff", "complete"):
            return (0., 0.), mission.phase, False
        if station and station != mission.position:
            if not self.edge or self.edge[0] != mission.position:
                return (0., 0.), "等待目前站點定位", False
            if station != self.edge[1]:
                return (0., 0.), "站點與目前路線不符，需停車確認", True
            mission.arrive(station)
        if mission.phase in ("await_pickup", "await_dropoff"):
            self.edge = None
            self.turn_deadline = 0
            self.lane.reset()
            return (0., 0.), mission.phase, False

        edge = tuple(mission.route[:2])
        if len(edge) != 2:
            return (0., 0.), "無可行路段", True
        segment = mission.roads.edges[edge]
        near = [(name, box, score) for name, box, score in hazards
                if box[3] >= .49 and box[2] > .38 and box[0] < .62]
        if any(name == "vehicle" for name, _, _ in near):
            return (0., 0.), "車輛占用行車走廊", False
        green_cone = segment["zone"] == "green" and bool(near)
        if green_cone:
            if station != mission.position:
                return (0., 0.), "綠區角錐：未確認位於轉向節點", True
            status = mission.encounter("cone")
            if mission.halted:
                return (0., 0.), status, True
            edge = tuple(mission.route[:2])
            segment = mission.roads.edges[edge]
            self.cone_bypass_edge = edge
        bypass_turning = (edge == self.cone_bypass_edge and
                          (green_cone or (self.turn and now < self.turn_deadline)))
        if not bypass_turning:
            from .team.cone import cone_in_path
            if any(name == "cone" and box[3] >= .75 and cone_in_path(box)
                   for name, box, _ in hazards):
                self.mission.halted = True
                return (0., 0.), "角錐進入行車走廊，請停車確認", True
        if edge != self.edge:
            if station != mission.position:
                return (0., 0.), "等待目前站點定位", False
            self.edge, self.edge_started = edge, now
            self.turn = segment["turn"] if segment["turn"] != "straight" else None
            self.turn_deadline = now + self.turn_seconds if self.turn else 0
            self.avoid.reset()
            self.lane.reset()
        if now - self.edge_started > 12:
            return (0., 0.), "路段定位逾時", True

        if self.turn and now < self.turn_deadline:
            factor = .7 if sign == "pedestrian" else 1.
            return wheel_values(self.turn, min(turning, .15) * factor, 0), self.turn, False
        self.turn, self.turn_deadline = None, 0
        if center is None or (self.team_lane is None and not math.isfinite(center)):
            self.lane.reset()
            return (0., 0.), "未取得車道，保持停車", False
        self.lane.config["max_speed"] = power
        self.lane.config["min_speed"] = min(.08, power)
        if self.team_lane is None:
            point = (2 * center / road.WORK_WIDTH - 1, 2 * road.LOOKAHEAD_FRACTION - 1)
            nominal_left, nominal_right, lane_status = self.lane.step(point, now)
        else:
            from .team.guide import guide_point
            point = guide_point(self.lane, *center)
            nominal_left, nominal_right, lane_status = self.lane.step(point, now)
        if lane_status != "ok":
            return (0., 0.), lane_status, False
        cones = [{"class_id": 4, "box": box, "confidence": score} for name, box, score in hazards if name == "cone"]
        self.avoid.confidence, self.avoid.turn_speed = threshold, min(turning, .15)
        a, b, status = self.avoid.step(cones, taken, now, (nominal_left, nominal_right))
        if self.avoid.turn:
            self.turn_deadline = self.avoid.started + self.avoid.timeout
        return (a * left, b * right), status, bool(self.avoid.fault)

    def close(self):
        try:
            self.detector.close()
        finally:
            if self.team_detector is not None:
                self.team_detector.close()
