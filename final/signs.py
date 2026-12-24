"""Course sign proximity in image coordinates, independent of steering."""
from project6.yolo11n import road
from .classes import OBJECTS

# Long edge in pixels at 640px frame width, bottom in percent of frame height.
DEFAULTS = {"real_stop": (80, 40, 128, 60), "real_rail": (64, 35, 104, 55)}
ACTION_DEFAULTS = {"real_pedestrian": 77, "real_blocked": 77}
NAMES = {"real_stop": "停止牌", "real_rail": "平交道", "real_pedestrian": "行人牌",
         "real_blocked": "道路封閉", "unknown_sign": "未知牌", "decoy_sign": "干擾圖卡"}
STAGES = ("遠處循線", "減速接近", "到達停車區")


class SignMonitor:
    def __init__(self, settings=None, frames=3, action_edges=None):
        self.action_edges = dict(ACTION_DEFAULTS)
        self.action_edges.update(action_edges or {})
        if not all(0 < edge <= 640 for edge in self.action_edges.values()):
            raise ValueError("路牌觸發長邊須介於 1 和 640 px")
        self.settings = dict(DEFAULTS)
        self.settings.update(settings or {})
        for name, (slow, top, stop, bottom) in self.settings.items():
            if not (0 < slow < stop <= 640 and 0 <= top <= bottom <= 100):
                raise ValueError(NAMES[name] + "的停車框須大於減速框，停車框底不得低於減速門檻數值")
        if not 2 <= frames <= 8:
            raise ValueError("請設定 2 到 8 幀確認")
        self.frames = frames
        self.previous = {}
        self.hits = {}
        self.last = None
        self.readout = "尚未偵測到路牌"
        self.rail_until = 0.
        self.rail_seen = None
        self.finished = self.slow = self.blocked = self.pedestrian = False

    def update(self, taken, shape, boxes, scores, classes, threshold, now=None):
        now = taken if now is None else now
        height, width = shape
        if self.last is not None and taken <= self.last:
            return
        if self.last is not None and taken - self.last > .5:
            self.previous.clear()
        self.last = taken
        best = {}
        for box, score, index in zip(boxes, scores, classes):
            name = OBJECTS[int(index)]
            if name not in NAMES:
                continue
            x1, y1, x2, y2 = map(float, box)
            w, h = x2 - x1, y2 - y1
            edge = max(w, h) * 640 / width
            bottom = y2 * 100 / height
            stage = 0
            if name in self.settings:
                slow, low, stop, high = self.settings[name]
                if edge >= slow and bottom >= low:
                    stage = 1
                if edge >= stop and bottom >= high:
                    stage = 2
            rank = (score >= threshold, stage, edge, score)
            if name not in best or rank > best[name][0]:
                best[name] = (rank, (x1, y1, x2, y2), w, h, bottom)
        current, hits, lines = {}, {}, []
        self.slow = self.pedestrian = False
        for name, ((valid, stage, edge, score), box, w, h, bottom) in best.items():
            description = "低於信心門檻" if not valid else ""
            if valid and name in self.action_edges:
                triggered = edge >= self.action_edges[name]
                description = "達觸發門檻" if triggered else "遠處循線"
                if name == "real_blocked":
                    self.blocked |= triggered
                elif name == "real_pedestrian":
                    self.pedestrian = triggered
            if valid and name in self.settings:
                description = STAGES[stage]
                if stage == 2:
                    current[name] = box
                    same = name in self.previous and road.box_iou(self.previous[name], box) >= .30
                    hits[name] = self.hits[name] + 1 if same else 1
                    description += " {}/{}".format(min(hits[name], self.frames), self.frames)
                self.slow |= stage >= 1
            lines.append("{} {:.0%}　寬 {:.0f} px　高 {:.0f} px　框底 {:.1f}%　{}".format(
                NAMES[name], score, w, h, bottom, description))
        self.readout = "\n".join(lines) or "尚未偵測到路牌"
        self.previous, self.hits = current, hits
        if hits.get("real_stop", 0) >= self.frames:
            self.finished = True
        if self.rail_seen is not None and taken - self.rail_seen > 1.:
            self.rail_seen = None
        if self.rail_seen is None and hits.get("real_rail", 0) >= self.frames and now >= self.rail_until:
            self.rail_until = now + road.RAIL_SECONDS
            self.rail_seen = taken
        if self.rail_seen is not None and "real_rail" in best and best["real_rail"][0][0]:
            self.rail_seen = taken
