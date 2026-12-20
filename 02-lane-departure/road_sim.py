import cv2
import numpy as np

W, H = 960, 540
F = 700.0
CAM_H = 1.4
HORIZON = 230
LANE_W = 3.6


def project(X, Z):
    return W / 2 + F * X / Z, HORIZON + F * CAM_H / Z


def road_frame(t, night=False, seed=0):
    rng = np.random.default_rng(seed + t)
    offset = 0.85 * np.sin(t / 22.0) + 0.25 * np.sin(t / 7.0)
    curve = 0.0012 * np.sin(t / 60.0)
    travelled = t * 1.2

    img = np.zeros((H, W, 3), np.uint8)
    sky = np.linspace(1, 0.6, HORIZON)[:, None, None] * np.array([235, 200, 150])
    img[:HORIZON] = sky.astype(np.uint8)
    img[HORIZON:] = (70, 120, 80)

    Z = np.linspace(3.2, 120, 400)

    def lane_x(base, z=Z):
        return base - offset + curve * z ** 2

    lx, ly = project(lane_x(-LANE_W * 1.6), Z)
    rx, ry = project(lane_x(LANE_W * 1.6), Z)
    poly = np.vstack([np.stack([lx, ly], 1), np.stack([rx, ry], 1)[::-1]]).astype(np.int32)
    cv2.fillPoly(img, [poly], (85, 85, 88))

    for k in range(14):
        zs = 6 + ((k * 9.7 - travelled * 0.8) % 120)
        sx, sy = project(lane_x(-LANE_W * 1.1, zs), zs)
        cv2.ellipse(img, (int(sx), int(sy)), (int(F * 1.5 / zs), int(F * 0.25 / zs) + 1), 0, 0, 360, (60, 60, 62), -1)

    def draw_marking(base, dashed):
        for z0 in np.arange(3.2, 110, 0.8):
            z1 = z0 + 0.8
            if dashed and ((z0 + travelled) % 12) > 6:
                continue
            x0, y0 = project(lane_x(base, z0), z0)
            x1, y1 = project(lane_x(base, z1), z1)
            th = max(1, int(F * 0.15 / z0))
            cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), (235, 235, 235), th)

    draw_marking(-LANE_W / 2, False)
    draw_marking(LANE_W / 2, True)
    draw_marking(LANE_W * 1.5, True)

    img = img.astype(np.float32)
    if night:
        img *= 0.22
        yy, xx = np.mgrid[0:H, 0:W]
        cone = np.exp(-(((xx - W / 2) / 260.0) ** 2) - (((yy - H) / 230.0) ** 2))
        img *= (1 + 3.2 * cone)[..., None]
        img[:HORIZON] *= 0.4
    img += rng.normal(0, 7 if night else 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), offset


def make_clip(n=240, night=False, seed=0):
    return [road_frame(t, night, seed) for t in range(n)]
