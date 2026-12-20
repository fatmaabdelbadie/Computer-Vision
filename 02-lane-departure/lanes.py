import cv2
import numpy as np

LANE_W_M = 3.6


def roi_mask(shape, top=0.48, top_w=0.12, bottom_w=0.98):
    h, w = shape[:2]
    pts = np.array([
        [w * (0.5 - bottom_w / 2), h],
        [w * (0.5 - top_w / 2), h * top],
        [w * (0.5 + top_w / 2), h * top],
        [w * (0.5 + bottom_w / 2), h],
    ], np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return mask, pts


def edges(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(blur, 50, 150)


def fit_side(segs, y_top, y_bot):
    if len(segs) == 0:
        return None
    xs, ys, ws = [], [], []
    for x1, y1, x2, y2 in segs:
        L = np.hypot(x2 - x1, y2 - y1)
        xs += [x1, x2]
        ys += [y1, y2]
        ws += [L * (y1 / y_bot) ** 6, L * (y2 / y_bot) ** 6]
    m, b = np.polyfit(ys, xs, 1, w=ws)
    return np.array([m * y_bot + b, m * y_top + b])


class LaneTracker:
    def __init__(self, alpha=0.6, depart_m=0.6):
        self.alpha = alpha
        self.depart_m = depart_m
        self.left = None
        self.right = None
        self.miss = 0

    def _smooth(self, old, new):
        if new is None:
            return old
        if old is None:
            return new
        if abs(new[0] - old[0]) > 120:
            return old
        return (1 - self.alpha) * old + self.alpha * new

    def update(self, frame):
        h, w = frame.shape[:2]
        e = edges(frame)
        mask, roi = roi_mask(frame.shape)
        e = cv2.bitwise_and(e, mask)
        lines = cv2.HoughLinesP(e, 1, np.pi / 180, 30, minLineLength=25, maxLineGap=60)
        left, right = [], []
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                if x2 == x1:
                    continue
                s = (y2 - y1) / (x2 - x1)
                if abs(s) < 0.4:
                    continue
                mid = (x1 + x2) / 2
                if s < 0 and mid < w * 0.55:
                    left.append((x1, y1, x2, y2))
                elif s > 0 and mid > w * 0.45:
                    right.append((x1, y1, x2, y2))
        y_top, y_bot = int(h * 0.62), h
        lf, rf = fit_side(left, y_top, y_bot), fit_side(right, y_top, y_bot)
        self.miss = self.miss + 1 if (lf is None or rf is None) else 0
        self.left = self._smooth(self.left, lf)
        self.right = self._smooth(self.right, rf)
        found = lf is not None and rf is not None
        if self.left is None or self.right is None:
            return dict(found=found, offset=None, roi=roi, y=(y_top, y_bot), edges=e)
        lane_px = self.right[0] - self.left[0]
        center = (self.left[0] + self.right[0]) / 2
        offset = (w / 2 - center) * LANE_W_M / lane_px
        return dict(found=found, offset=offset, roi=roi, y=(y_top, y_bot), edges=e,
                    depart=abs(offset) > self.depart_m)


def draw_hud(frame, st, tracker, t=0):
    out = frame.copy()
    h, w = out.shape[:2]
    if st["offset"] is None:
        return out
    y_top, y_bot = st["y"]
    L, R = tracker.left, tracker.right
    color = (40, 40, 230) if st["depart"] else (60, 200, 60)
    poly = np.array([[L[0], y_bot], [L[1], y_top], [R[1], y_top], [R[0], y_bot]], np.int32)
    layer = out.copy()
    cv2.fillPoly(layer, [poly], color)
    out = cv2.addWeighted(layer, 0.35, out, 0.65, 0)
    cv2.line(out, (int(L[0]), y_bot), (int(L[1]), y_top), (0, 255, 255), 6)
    cv2.line(out, (int(R[0]), y_bot), (int(R[1]), y_top), (0, 255, 255), 6)

    gx, gy, gw = w - 260, 30, 220
    cv2.rectangle(out, (gx, gy), (gx + gw, gy + 46), (25, 25, 25), -1)
    cv2.line(out, (gx + 10, gy + 23), (gx + gw - 10, gy + 23), (200, 200, 200), 2)
    for frac in (0.0, 0.5, 1.0):
        x = int(gx + 10 + frac * (gw - 20))
        cv2.line(out, (x, gy + 10), (x, gy + 36), (200, 200, 200), 2)
    car_x = int(gx + gw / 2 + np.clip(st["offset"] / (LANE_W_M / 2), -1, 1) * (gw / 2 - 10))
    cv2.rectangle(out, (car_x - 8, gy + 12), (car_x + 8, gy + 34), color, -1)
    cv2.putText(out, f"offset {st['offset']:+.2f} m", (gx, gy + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if st["depart"] and (t // 4) % 2 == 0:
        side = "RIGHT" if st["offset"] > 0 else "LEFT"
        cv2.rectangle(out, (20, 20), (430, 80), (0, 0, 200), -1)
        cv2.putText(out, f"LANE DEPARTURE {side}", (35, 62), cv2.FONT_HERSHEY_DUPLEX, 0.95, (255, 255, 255), 2)
    return out
