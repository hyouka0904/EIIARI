"""Validate two tape edges at the same height as the predicted target."""
from project6.yolo11n import road


def bounds(lines, y):
    if len(lines) != 2 or not .5 <= y <= .95:
        return None
    def edges(row):
        return [(x1 + (row * road.WORK_HEIGHT - y1) * (x2 - x1) / (y2 - y1))
                / road.WORK_WIDTH for x1, y1, x2, y2 in lines]
    left, right = edges(y)
    near_left, near_right = edges(.95)
    width = right - left
    if not (0 <= left < right <= 1 and .18 <= width <= .95
            and width <= near_right - near_left + .03):
        return None
    margin = width * .18
    return 2 * (left + margin) - 1, 2 * (right - margin) - 1


def overlay(packet):
    import cv2
    frame, raw, point, limits = packet
    view = frame.copy()
    h, w = view.shape[:2]
    if limits:
        y = int((point[1] + 1) * h / 2)
        left, right = [int((x + 1) * w / 2) for x in limits]
        cv2.line(view, (left, y), (right, y), (0, 255, 0), 2)
    for xy, radius, color in ((raw, 10, (255, 255, 0)), (point, 5, (0, 255, 255))):
        if xy is not None:
            pos = (int((xy[0]+1)*w/2), int((xy[1]+1)*h/2))
            cv2.circle(view, pos, radius, color, 2)
    return view
