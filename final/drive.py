"""Camera perception and competition rules for the Project 7 vehicle session."""
import math
import threading

import numpy as np

from project6.yolo11n import road
from project7.team.road_following.control import SteeringController
from project7.team.runtime.policy import AvoidancePolicy
from project7.team.runtime.trt_detector import TrtYOLO11
from project7.vehicle import MAX_FRAME_AGE, wheel_values

from .classes import OBJECTS, TEAM_OBJECTS
from .model_contract import canonical_labels
from .team.lane import TeamLane
from .team.cone import cone_in_path
from .mission import Delivery
from .signs import SignMonitor, DEFAULTS as DISTANCE_SIGNS


class _Drive:
    mission = None
    finished = False
    halted = False

    def __init__(self, engine, turn_seconds, lane_folder, line_gain, class_names, motor_trim):
        if turn_seconds is not None and not .1 <= turn_seconds <= .75:
            raise ValueError("轉向時間須介於 0.1 和 0.75 秒")
        self.lock = threading.Lock()
        self.turn_seconds = turn_seconds
        if not -.2 <= motor_trim <= .2:
            raise ValueError("左右輪配平超出範圍")
        self.motor_trim = motor_trim
        self.team_lane = TeamLane(lane_folder) if lane_folder is not None else None
        from .team.rail import RailCheck
        self.rail = RailCheck() if self.mission else None
        if self.team_lane is None:
            self.lane = SteeringController({"max_dt": MAX_FRAME_AGE})
        else:
            from .team.control import SteeringController as TeamSteering
            self.lane = TeamSteering({"max_dt": MAX_FRAME_AGE, "kp": .10, "kd": .015, "bias": .005,
                                      "angle_alpha": .24, "sharp_inner": .04})
            if self.mission:
                self.lane.config.update(line_margin=.15, line_gain=line_gain)
        names = canonical_labels(class_names)
        self.output_ids = np.asarray([OBJECTS.index(name) for name in names], dtype=np.int32)
        self.detector = TrtYOLO11(engine, num_classes=len(names))
        self.avoid = AvoidancePolicy(max_age=MAX_FRAME_AGE) if self.mission else None
        self.actions = road.reset_actions()
        self.turn_deadline = 0
        self.edge = self.edge_started = None
        self.turn = None
        self.remaining_turn = 0.
        self.last_capture = None
        self.lane_preview = None
        self.sign_clear_needed = 0
        self.cone_bypass_edge = None
        self.marker_pending = None
        self.marker_hits = 0

    @classmethod
    def from_installed_models(cls, runs, *route, **controls):
        from . import prepare as models

        installed = models.active_model(runs)
        if installed is None:
            raise ValueError("請先載入 Final 模型")
        engine, class_names = installed
        lane = models.lane_folder(runs)
        if not models.lane_available(runs) or not (lane / "best_steering_model_xy_trt.pth").is_file():
            lane = None
        return cls(engine, *route, lane_folder=lane, class_names=class_names, **controls)

    def warmup(self, frame):
        """Initialize the model on an image without issuing a motor command."""
        self.detector.detect(frame, .5)

    def observe(self, frame, taken):
        navigation = None
        if self.mission is not None:
            from .station import marker_id
            navigation = marker_id(frame, min_fraction=.12)
        center = self._observe_lane(frame)
        boxes, scores, classes = self.detector.detect(frame, .05)
        classes = self.output_ids[classes]
        if self.mission and not any(int(index) == 2 and score >= .40 for index, score in zip(classes, scores)):
            hit = self.rail.check(frame, taken)
            if hit:
                height, width = frame.shape[:2]
                box = np.asarray(hit["box"]) * [width, height, width, height]
                boxes = np.concatenate((boxes, box[None, :]))
                scores = np.append(scores, hit["confidence"])
                classes = np.append(classes, 2)
        return taken, frame.shape[:2], navigation, center, boxes, scores, classes

    def command(self, observation, now, power, threshold, turning):
        with self.lock:
            # Only count time during which the motors were commanded to turn.
            if self.remaining_turn:
                self.turn_deadline = now + self.remaining_turn
                self.remaining_turn = 0.
            wheels, status, fault = self._command(observation, now, power, threshold, turning)
            if wheels == (0., 0.):
                self.lane.reset()
                if self.turn and not fault:
                    self.remaining_turn = max(0., self.turn_deadline - now)
                self.turn_deadline = 0.
            elif self.avoid and self.avoid.turn:
                # The lane controller did not drive the wheels during avoidance.
                self.lane.reset()
            if min(wheels) > 0:
                left, right = wheels
                wheels = (left * (1 + min(0., self.motor_trim)),
                          right * (1 - max(0., self.motor_trim)))
            return wheels, status, fault

    def _command(self, observation, now, power, threshold, turning):
        taken, (height, width), navigation, center, boxes, scores, classes = observation
        if self.finished:
            return (0., 0.), "已到終點，保持停車", False
        if not 0 <= now - taken <= MAX_FRAME_AGE:
            return (0., 0.), "相機或推論逾時", True
        if self.halted or (self.mission and self.mission.halted):
            return (0., 0.), "道路封閉或任務已停止", True

        if self.last_capture is not None and taken <= self.last_capture:
            return (0., 0.), "等待新影格", False
        self.last_capture = taken
        if self.mission:
            marker = navigation
            if marker != self.marker_pending:
                self.marker_pending, self.marker_hits = marker, 0
            self.marker_hits += 1

        if self.mission is None:
            self.signs.update(taken, (height, width), boxes, scores, classes, threshold, now)
            if self.signs.finished:
                self.finished = True
                return (0., 0.), "已到終點，保持停車", False
        signs = []
        sign_boards = []
        cones = []
        unknown = False
        vehicle_in_path = False
        for box, score, index in zip(boxes, scores, classes):
            if score < threshold:
                continue
            name = OBJECTS[int(index)]
            if self.mission is None and name in DISTANCE_SIGNS:
                # Keep a last-resort path obstruction check, not the legacy sign timer.
                if box[3] >= .80 * height:
                    sign_boards.append(box)
                continue
            if name.startswith("real_") or name in ("decoy_sign", "unknown_sign"):
                sign_boards.append(box)
            if name == "unknown_sign" and road.sign_size(box, width, "longest") >= road.SIGN_SIZE_THRESHOLD:
                unknown = True
            if name.startswith("real_") and self.mission:
                signs.append((box, (0, 2, 1, 3)[int(index)]))
            elif name in ("cone", "vehicle"):
                x1, y1, x2, y2 = box
                if name == "vehicle":
                    vehicle_in_path |= y2 >= .49 * height and x2 > .38 * width and x1 < .62 * width
                    continue
                cones.append({"class_id": 4, "box": [x1 / width, y1 / height, x2 / width, y2 / height],
                              "confidence": score})
        if self.mission:
            sign_boxes, sign_classes = zip(*signs) if signs else ((), ())
            left, right, sign = road.apply_signs(1., 1., sign_boxes, sign_classes, width, now, self.actions)
        else:
            left = right = road.SLOW_FACTOR if self.signs.pedestrian else 1.
            sign = "pedestrian" if self.signs.pedestrian else "follow"
            if self.signs.blocked:
                sign = "blocked"
        if sign == "blocked":
            self.halted = True
            if self.mission:
                self.mission.halted = True
            return (0., 0.), "道路封閉，保持停車", True
        if self.mission is None and now < self.signs.rail_until:
            return (0., 0.), "rail", False
        if unknown:
            return (0., 0.), "路牌真偽待確認，保持停車", False
        if sign in ("stop", "rail"):
            return (0., 0.), sign, False
        if vehicle_in_path:
            return (0., 0.), "車輛占用行車走廊", False

        if self.mission:
            maneuver = self._maneuver(navigation, cones, sign, now, turning)
            if maneuver is not None:
                return maneuver
        if center is None or (self.team_lane is None and not math.isfinite(center)):
            return (0., 0.), "未取得車道，保持停車", False
        self.lane.config["max_speed"] = power
        if self.team_lane is None:
            self.lane.config["min_speed"] = min(.08, power)
            point = (2 * center / road.WORK_WIDTH - 1, 2 * road.LOOKAHEAD_FRACTION - 1)
        else:
            # Preserve the calibrated .12/.16 ratio at low power. Equal
            # speed bounds would clamp the steering differential to zero.
            self.lane.config["min_speed"] = min(.12, .75 * power)
            point, limits = center
            if self.mission is None and limits is not None and not limits[0] <= point[0] <= limits[1]:
                return (0., 0.), "目標超出白線安全區，保持停車", False
        # A board can occupy the intended path even after its traffic action
        # has expired. Check physical clearance independently of sign tracking.
        target_x = (point[0] + 1.) * width / 2.
        margin = .05 * width
        for x1, _, x2, bottom in sign_boards:
            if bottom >= .5 * height and x1 - margin <= target_x <= x2 + margin:
                self.sign_clear_needed = 3
                return (0., 0.), "循跡方向有近距離路牌，保持停車", False
        if self.sign_clear_needed:
            self.sign_clear_needed -= 1
            if self.sign_clear_needed:
                return (0., 0.), "確認路牌已離開循跡方向", False

        nominal_left, nominal_right, lane_status = self.lane.step(point, now)
        if lane_status != "ok":
            return (0., 0.), lane_status, False
        if self.mission is None:
            # Events may only scale both wheels together or stop the car.
            speed = min(left, right)
            if self.signs.slow:
                speed = min(speed, road.SLOW_FACTOR)
                sign = "路牌減速接近"
            for cone in cones:
                box = cone["box"]
                if not cone_in_path(box):
                    continue
                if box[3] >= .75 and box[0] - .05 <= target_x / width <= box[2] + .05:
                    return (0., 0.), "角錐擋住循線目標，保持停車", False
                speed = min(speed, road.SLOW_FACTOR)
                sign = "前方角錐，減速循線"
            return (nominal_left * speed, nominal_right * speed), sign, False
        self.avoid.confidence, self.avoid.turn_speed = threshold, min(turning, .15)
        a, b, status = self.avoid.step(cones, taken, now, (nominal_left, nominal_right))
        if self.avoid.turn:
            self.turn_deadline = self.avoid.started + self.avoid.timeout
        return (a * left, b * right), status, bool(self.avoid.fault)

    def close(self):
        self.detector.close()


class DeliveryDrive(_Drive):
    def __init__(self, engine, roads, start, pickup, dropoff, turn_seconds=.35,
                 lane_folder=None, line_gain=.05, class_names=TEAM_OBJECTS, motor_trim=0.):
        if any(not node["marker"] for node in roads.nodes.values()):
            raise ValueError("實車地圖須為各站點設定 QR 或 AprilTag")
        self.mission = Delivery(roads, start, pickup, dropoff)
        super().__init__(engine, turn_seconds, lane_folder, line_gain, class_names, motor_trim)

    def _observe_lane(self, frame):
        from .lane_guard import bounds
        lines = road.get_average_lines(frame, "project4_tape")
        raw = final = limits = None
        if self.team_lane is None:
            center = road.lane_center(lines)
            if center is not None:
                final = (2 * center / road.WORK_WIDTH - 1, 2 * road.LOOKAHEAD_FRACTION - 1)
        else:
            from .team.guide import pressure, guide_point
            point = self.team_lane.predict(frame)
            if np.asarray(point).shape == (2,) and np.isfinite(point).all() and np.max(np.abs(point)) <= 1.25:
                raw = tuple(point)
                final = guide_point(self.lane, raw, pressure(frame, self.lane.config["line_margin"]))
                limits = bounds(lines, (final[1] + 1) / 2)
                if limits:
                    final = (float(np.clip(final[0], *limits)), final[1])
            else:
                tape = road.lane_center(lines)
                if tape is not None:
                    final = (2 * tape / road.WORK_WIDTH - 1, 2 * road.LOOKAHEAD_FRACTION - 1)
            center = None if final is None else (final, 0.)
        self.lane_preview = frame, raw, final, limits
        return center

    def confirm(self, pickup):
        with self.lock:
            if pickup:
                self.mission.confirm_pickup()
            else:
                self.mission.confirm_dropoff()

    def _maneuver(self, marker, cones, sign, now, turning):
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
            self.turn = None
            return (0., 0.), mission.phase, False

        edge = tuple(mission.route[:2])
        if len(edge) != 2:
            return (0., 0.), "無可行路段", True
        segment = mission.roads.edges[edge]
        near = any(box[3] >= .49 and box[2] > .38 and box[0] < .62
                   for box in (cone["box"] for cone in cones))
        green_cone = segment["zone"] == "green" and near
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
            if any(cone["box"][3] >= .75 and cone_in_path(cone["box"]) for cone in cones):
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


class CourseDrive(_Drive):
    """CoordConv owns the steering target. Safety checks can veto motion."""

    def __init__(self, engine, lane_folder=None, class_names=TEAM_OBJECTS, motor_trim=0.,
                 sign_settings=None, confirm_frames=3, action_edges=None):
        self.signs = SignMonitor(sign_settings, confirm_frames, action_edges)
        require_course_labels(class_names)
        if lane_folder is None:
            raise ValueError("請先部署循線模型並完成 TensorRT 建置")
        super().__init__(engine, None, lane_folder, None, class_names, motor_trim)

    def warmup(self, frame):
        self.team_lane.predict(frame)
        super().warmup(frame)

    def _observe_lane(self, frame):
        from .lane_guard import bounds

        prediction = np.asarray(self.team_lane.predict(frame))
        if (prediction.shape != (2,) or not np.isfinite(prediction).all()
                or np.max(np.abs(prediction)) > 1. or prediction[1] >= .96):
            self.lane_preview = frame, None, None, None
            return None
        target = tuple(map(float, prediction))
        lines = road.get_average_lines(frame, "project4_tape")
        limits = bounds(lines, (target[1] + 1) / 2)
        self.lane_preview = frame, target, target, limits
        return target, limits


def require_course_labels(names):
    missing = {"real_stop", "cone"} - set(canonical_labels(names))
    if missing:
        raise ValueError("賽道模型缺少必要類別：" + "、".join(sorted(missing)))
