import json
import os
import cv2
import numpy as np
from court import L, Wd, court_lines, TEAM_BGR

rng = np.random.default_rng(21)
OUT = "samples"
IW, IH = 1280, 720


def camera(shift=0.0, tilt=0.0):
    world = np.float32([[0, 0], [L, 0], [L, Wd], [0, Wd]])
    img = np.float32([[300 + shift, 250 + tilt], [990 + shift, 245 + tilt], [1240 + shift, 640], [40 + shift, 650]])
    return cv2.getPerspectiveTransform(world, img)


def wpts(H, pts):
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


def render(H, players):
    img = np.zeros((IH, IW, 3), np.float32)
    y = np.arange(IH)[:, None, None]
    img[:] = 35 + 0.05 * y
    for r in range(0, 240, 12):
        for c in range(0, IW, 18):
            img[r:r + 9, c:c + 14] = rng.uniform(40, 120, 3)
    apron = wpts(H, [[-2.5, -2.5], [L + 2.5, -2.5], [L + 2.5, Wd + 2.5], [-2.5, Wd + 2.5]]).astype(np.int32)
    cv2.fillPoly(img, [apron], (90, 110, 120))
    court = wpts(H, [[0, 0], [L, 0], [L, Wd], [0, Wd]]).astype(np.int32)
    cv2.fillPoly(img, [court], (150, 95, 40))
    segs, arcs = court_lines()
    for a, b in segs:
        p = wpts(H, [a, b]).astype(int)
        cv2.line(img, tuple(p[0]), tuple(p[1]), (245, 245, 245), 3)
    for c, r, a0, a1 in arcs:
        t = np.radians(np.linspace(a0, a1, 80))
        p = wpts(H, np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], 1)).astype(np.int32)
        cv2.polylines(img, [p], False, (245, 245, 245), 3)
    img += cv2.GaussianBlur(rng.normal(0, 6, (IH, IW, 1)).astype(np.float32), (0, 0), 1.5)[..., None]

    for team, (x, yw) in sorted(players, key=lambda p: p[1][1]):
        foot = wpts(H, [[x, yw]])[0]
        s = np.linalg.norm(wpts(H, [[x, yw]])[0] - wpts(H, [[x + 1, yw]])[0])
        fx, fy = foot
        legs, torso, wid = 0.9 * s, 0.6 * s, 0.25 * s
        cv2.ellipse(img, (int(fx), int(fy)), (int(wid * 1.4), int(wid * 0.4)), 0, 0, 360, (90, 60, 30), -1)
        cv2.rectangle(img, (int(fx - wid * 0.6), int(fy - legs)), (int(fx + wid * 0.6), int(fy)), (60, 80, 120), -1)
        cv2.rectangle(img, (int(fx - wid), int(fy - legs - torso)), (int(fx + wid), int(fy - legs)), TEAM_BGR[team], -1)
        cv2.circle(img, (int(fx), int(fy - legs - torso - 0.12 * s)), max(2, int(0.13 * s)), (90, 120, 170), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0) + rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def formation():
    red = [(3, 10), (12, 5), (12, 15), (19, 10), (24, 6)]
    yel = [(37, 10), (28, 4), (27, 14), (21, 13), (16, 9)]
    jit = lambda p: (float(np.clip(p[0] + rng.normal(0, 1.5), 1, L - 1)), float(np.clip(p[1] + rng.normal(0, 1.2), 1, Wd - 1)))
    return [("red", jit(p)) for p in red] + [("yellow", jit(p)) for p in yel]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    truth = {}
    for i, (sh, tl) in enumerate(((0, 0), (-25, 15), (30, -10)), 1):
        H = camera(sh, tl)
        players = formation()
        cv2.imwrite(f"{OUT}/court_{i}.jpg", render(H, players), [cv2.IMWRITE_JPEG_QUALITY, 92])
        truth[f"court_{i}.jpg"] = {"players": players, "corners_img": wpts(H, [[0, 0], [L, 0], [L, Wd], [0, Wd]]).tolist()}
    json.dump(truth, open(f"{OUT}/truth.json", "w"), indent=1)
    print("wrote", len(truth), "broadcast frames")
