import cv2
import numpy as np


class BayMonitor:
    def __init__(self, bays, entrance, edge_th=0.004, var_th=16.0, hold=8):
        self.bays = bays
        self.entrance = np.array(entrance, float)
        self.edge_th = edge_th
        self.var_th = var_th
        self.hold = hold
        self.masks = []
        self.state = np.zeros(len(bays), bool)
        self.count = np.zeros(len(bays), int)
        self.mog = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=True)
        self.shape = None

    def _build(self, shape):
        self.shape = shape
        for b in self.bays:
            m = np.zeros(shape[:2], np.uint8)
            cv2.fillPoly(m, [np.array(b["poly"], np.int32)], 255)
            self.masks.append(cv2.erode(m, np.ones((19, 19), np.uint8)))

    def features(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 60, 140)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        feats = []
        for m in self.masks:
            inside = m > 0
            ed = edges[inside].mean() / 255
            sd = gray[inside].std()
            sat = hsv[..., 1][inside].mean()
            feats.append((ed, sd, sat))
        return feats

    def update(self, frame):
        if self.shape is None:
            self._build(frame.shape)
        fg = self.mog.apply(frame)
        moving = [float((fg[m > 0] == 255).mean()) > 0.01 for m in self.masks]
        raw = np.array([ed > self.edge_th or sd > self.var_th for ed, sd, _ in self.features(frame)])
        flip = raw != self.state
        self.count = np.where(flip, self.count + 1, 0)
        change = (self.count >= self.hold) | (flip & ~np.array(moving))
        self.state = np.where(change, raw, self.state)
        self.count[change] = 0
        return raw, self.state.copy(), moving

    def best_free(self):
        free = [i for i, s in enumerate(self.state) if not s]
        if not free:
            return None
        cents = [np.mean(self.bays[i]["poly"], 0) for i in free]
        return free[int(np.argmin([np.linalg.norm(c - self.entrance) for c in cents]))]


def draw(frame, mon, raw, state, moving, t=None):
    out = frame.copy()
    layer = out.copy()
    for i, b in enumerate(mon.bays):
        p = np.array(b["poly"], np.int32)
        col = (0, 200, 255) if moving[i] else ((50, 50, 230) if state[i] else (60, 200, 60))
        cv2.fillPoly(layer, [p], col)
    out = cv2.addWeighted(layer, 0.3, out, 0.7, 0)
    for i, b in enumerate(mon.bays):
        p = np.array(b["poly"], np.int32)
        cv2.polylines(out, [p], True, (50, 50, 230) if state[i] else (60, 200, 60), 3)
        cv2.putText(out, b["id"], (p[0][0] + 8, p[0][1] + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    best = mon.best_free()
    if best is not None:
        c = np.mean(mon.bays[best]["poly"], 0).astype(int)
        e = mon.entrance.astype(int)
        cv2.arrowedLine(out, tuple(e), tuple(c), (255, 255, 0), 5, tipLength=0.05)
        cv2.circle(out, tuple(c), 30, (255, 255, 0), 4)
    free = int((~state).sum())
    cv2.rectangle(out, (out.shape[1] - 300, 250), (out.shape[1] - 20, 330), (25, 25, 25), -1)
    cv2.putText(out, f"FREE {free}/{len(state)}", (out.shape[1] - 285, 302), cv2.FONT_HERSHEY_DUPLEX, 1.2, (60, 230, 60), 2)
    if best is not None:
        cv2.putText(out, f"go to {mon.bays[best]['id']}", (out.shape[1] - 285, 324), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
    return out
