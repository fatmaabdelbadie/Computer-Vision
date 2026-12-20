import cv2
import numpy as np
from ar import DICT, MARKER_M, EXHIBITS

PX_PER_M = 1000
WALL_W, WALL_H = 2.4, 1.2
MARKER_POS = {0: (-0.85, -0.25), 1: (-0.15, 0.25), 2: (0.45, -0.25), 3: (1.0, 0.25)}


def put_text(img, text, org, font, scale, color, thickness):
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.putText(m, text, org, font, scale, 255, thickness)
    img[m > 0] = color


def wall_texture(seed=0):
    rng = np.random.default_rng(seed)
    w, h = int(WALL_W * PX_PER_M), int(WALL_H * PX_PER_M)
    tex = np.full((h, w, 3), (205, 215, 225), np.float32)
    tex += cv2.GaussianBlur(rng.normal(0, 12, (h, w)).astype(np.float32), (0, 0), 4)[..., None]
    for x in range(0, w, 300):
        cv2.line(tex, (x, 0), (x, h), (180, 190, 200), 3)
    s = int(MARKER_M * PX_PER_M)
    for i, (mx, my) in MARKER_POS.items():
        cx, cy = int((mx + WALL_W / 2) * PX_PER_M), int((my + WALL_H / 2) * PX_PER_M)
        m = cv2.aruco.generateImageMarker(DICT, i, s)
        pad = 25
        cv2.rectangle(tex, (cx - s // 2 - pad, cy - s // 2 - pad), (cx + s // 2 + pad, cy + s // 2 + pad), (255, 255, 255), -1)
        tex[cy - s // 2:cy - s // 2 + s, cx - s // 2:cx - s // 2 + s] = m[..., None]
        put_text(tex, EXHIBITS[i]["title"], (cx - s // 2 - pad, cy + s // 2 + pad + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 60), 2)
    return np.clip(tex, 0, 255).astype(np.uint8)


def camera_path(n):
    poses = []
    for k in range(n):
        u = k / max(1, n - 1)
        cam = np.array([-0.9 + 1.8 * u, 0.12 * np.sin(4 * np.pi * u), -1.6 - 0.4 * np.cos(2 * np.pi * u)])
        target = np.array([0.6 * (u - 0.5), 0.0, 0.0])
        z = target - cam
        z /= np.linalg.norm(z)
        x = np.cross([0, 1, 0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])
        poses.append((R, -R @ cam))
    return poses


def render(tex, R, t, K, size, rng):
    w, h = size
    S = np.array([[1 / PX_PER_M, 0, -WALL_W / 2], [0, 1 / PX_PER_M, -WALL_H / 2], [0, 0, 1]])
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ S
    bg = np.full((h, w, 3), (70, 80, 90), np.float32)
    img = cv2.warpPerspective(tex, Hm, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32)
    mask = cv2.warpPerspective(np.ones(tex.shape[:2], np.float32), Hm, (w, h))[..., None]
    img = img * mask + bg * (1 - mask)
    img = cv2.GaussianBlur(img, (3, 3), 0.8) + rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def marker_truth(R, t, i):
    mx, my = MARKER_POS[i]
    return R @ np.array([mx, my, 0.0]) + t
