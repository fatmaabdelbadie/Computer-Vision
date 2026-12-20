import json
import cv2
import numpy as np

W, H = 1280, 720
BAY_W, BAY_H = 100, 190
N_PER_ROW = 11
ENTRANCE = (40, 360)


def bays():
    out = []
    x0 = 90
    for row, y0 in enumerate((40, H - 40 - BAY_H)):
        for i in range(N_PER_ROW):
            x = x0 + i * BAY_W
            out.append({"id": f"{'AB'[row]}{i + 1}", "poly": [[x, y0], [x + BAY_W, y0], [x + BAY_W, y0 + BAY_H], [x, y0 + BAY_H]]})
    return out


class Lot:
    def __init__(self, n_frames=360, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n = n_frames
        self.bays = bays()
        r = self.rng
        tex = r.normal(0, 1, (H, W)).astype(np.float32)
        tex = cv2.GaussianBlur(tex, (0, 0), 1.2) * 10 + cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 25) * 40
        self.base = np.stack([95 + tex, 98 + tex, 100 + tex], -1)
        for b in self.bays:
            p = np.array(b["poly"], np.int32)
            cv2.polylines(self.base, [p], True, (235, 235, 235), 4)
        for k in range(0, W, 120):
            cv2.arrowedLine(self.base, (k + 20, H // 2), (k + 80, H // 2), (200, 200, 200), 4, tipLength=0.4)
        self.schedule = []
        for b in self.bays:
            ivs, t = [], int(r.integers(-40, 60))
            while t < n_frames:
                stay = int(r.integers(40, 160))
                if t + stay > 0:
                    ivs.append((max(t, -999), t + stay, tuple(int(c) for c in r.integers(30, 230, 3)), r.uniform(-6, 6, 2)))
                t += stay + int(r.integers(15, 90))
            self.schedule.append(ivs)
        self.peds = [(int(r.integers(0, n_frames)), r.uniform(0, W), r.choice([-1, 1])) for _ in range(25)]

    def truth(self, t):
        return [any(a <= t < b for a, b, _, _ in ivs) for ivs in self.schedule]

    def settled(self, t, margin=10):
        return [not any(abs(t - a) < margin or abs(t - b) < margin for a, b, _, _ in ivs) for ivs in self.schedule]

    def draw_car(self, img, poly, color, jitter, slide):
        x0, y0 = poly[0]
        top = y0 < H // 2
        cx = x0 + BAY_W / 2 + jitter[0]
        cy = y0 + BAY_H / 2 + jitter[1] + (slide if top else -slide)
        w, h = 66, 150
        rect = ((cx, cy), (w, h), float(jitter[0]))
        box = cv2.boxPoints(rect).astype(np.int32)
        cv2.fillPoly(img, [box + np.array([5, 7])], (40, 40, 40))
        cv2.fillPoly(img, [box], color)
        shade = tuple(int(c * 0.55) for c in color)
        cv2.rectangle(img, (int(cx - 26), int(cy - 45)), (int(cx + 26), int(cy - 15)), (60, 50, 45), -1)
        cv2.rectangle(img, (int(cx - 24), int(cy + 35)), (int(cx + 24), int(cy + 55)), (60, 50, 45), -1)
        cv2.rectangle(img, (int(cx - 22), int(cy - 12)), (int(cx + 22), int(cy + 30)), shade, -1)

    def frame(self, t):
        img = self.base.copy()
        for b, ivs in zip(self.bays, self.schedule):
            for a, e, col, jit in ivs:
                if a <= t < e:
                    slide = 0
                    if t - a < 8:
                        slide = (8 - (t - a)) * 18
                    elif e - t < 8:
                        slide = (8 - (e - t)) * 18
                    self.draw_car(img, b["poly"], col, jit, slide)
        for t0, x, d in self.peds:
            if 0 <= t - t0 < 50:
                py = int((H // 2 + d * 16 * (t - t0)) % H)
                px = int(x + 20 * np.sin((t - t0) / 5))
                cv2.circle(img, (px, py), 11, (40, 60, 90), -1)
                cv2.circle(img, (px, py - 4), 6, (60, 90, 140), -1)
        sun = 0.75 + 0.3 * np.sin(2 * np.pi * t / self.n)
        img = img * sun
        cx = (t * 7) % (W + 600) - 300
        cloud = np.zeros((H, W), np.float32)
        cv2.ellipse(cloud, (int(cx), 260), (260, 160), 20, 0, 360, 1, -1)
        img *= (1 - 0.35 * cv2.GaussianBlur(cloud, (0, 0), 50))[..., None]
        img += self.rng.normal(0, 3, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)


def save_bays(path):
    json.dump({"entrance": ENTRANCE, "bays": bays()}, open(path, "w"), indent=1)
