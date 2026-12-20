import os
import cv2
import numpy as np

rng = np.random.default_rng(7)
OUT = "samples"


def make_page(w=840, h=1188):
    page = np.full((h, w, 3), 248, np.uint8)
    cv2.putText(page, "CSE381 - Computer Vision", (60, 110), cv2.FONT_HERSHEY_DUPLEX, 1.4, (30, 30, 30), 2)
    cv2.putText(page, "Lecture Notes: Homography & Warping", (60, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 60), 2)
    cv2.line(page, (60, 195), (w - 60, 195), (0, 0, 0), 2)
    words = ["pixel", "kernel", "edge", "corner", "SIFT", "RANSAC", "inlier", "warp", "camera", "matrix", "gradient", "blur"]
    y = 250
    for _ in range(14):
        x = 60
        while x < w - 160:
            wd = words[rng.integers(len(words))]
            cv2.putText(page, wd, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
            x += 22 * len(wd) + 18
        y += 42
    cv2.rectangle(page, (60, 870), (w - 60, 1060), (0, 0, 0), 2)
    for i in range(1, 4):
        cv2.line(page, (60, 870 + 47 * i), (w - 60, 870 + 47 * i), (0, 0, 0), 1)
    cv2.line(page, (w // 2, 870), (w // 2, 1060), (0, 0, 0), 1)
    cv2.putText(page, "x' = H x", (90, 905), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 160), 2)
    t = np.linspace(0, 3 * np.pi, 120)
    sig = np.stack([w - 330 + 90 * t / np.pi, 1120 + 18 * np.sin(2 * t)], 1).astype(np.int32)
    cv2.polylines(page, [sig], False, (140, 40, 0), 2)
    return page


def make_desk(w, h):
    x = np.linspace(0, 1, w)[None, :]
    y = np.linspace(0, 1, h)[:, None]
    grain = np.sin(40 * x + 6 * np.sin(8 * y) + rng.normal(0, 0.3, (h, w)))
    base = np.stack([60 + 25 * grain, 95 + 30 * grain, 140 + 35 * grain], -1)
    return np.clip(base + rng.normal(0, 6, (h, w, 3)), 0, 255).astype(np.uint8)


def shoot(page, corners, size=(1200, 1600), light=0.6, shadow=True):
    W, H = size
    desk = make_desk(W, H)
    src = np.float32([[0, 0], [page.shape[1], 0], [page.shape[1], page.shape[0]], [0, page.shape[0]]])
    M = cv2.getPerspectiveTransform(src, np.float32(corners))
    warped = cv2.warpPerspective(page, M, (W, H))
    mask = cv2.warpPerspective(np.full(page.shape[:2], 255, np.uint8), M, (W, H))
    img = np.where(mask[..., None] > 0, warped, desk).astype(np.float32)
    gx = np.linspace(light, 1.0, W)[None, :, None]
    img *= gx
    if shadow:
        sh = np.zeros((H, W), np.float32)
        cv2.ellipse(sh, (int(W * 0.25), int(H * 0.7)), (420, 260), 30, 0, 360, 1, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 60)
        img *= (1 - 0.45 * sh)[..., None]
    img = cv2.GaussianBlur(img, (3, 3), 0) + rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def camera_corners(rx, ry, rz, dist, sx=0.0, sy=0.0, f=1350, size=(1200, 1600)):
    w, h = 0.210, 0.297
    obj = np.float32([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])
    R, _ = cv2.Rodrigues(np.radians([rx, ry, rz]).astype(np.float64))
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]])
    pts, _ = cv2.projectPoints(obj, R, np.array([sx, sy, dist]), K, None)
    return pts.reshape(4, 2)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    page = make_page()
    shots = [
        (camera_corners(-28, 6, 4, 0.42), 0.7, True),
        (camera_corners(15, -25, -12, 0.45, 0.01), 0.5, True),
        (camera_corners(-35, 0, 0, 0.40, 0, 0.02), 0.8, False),
        (camera_corners(22, 30, 18, 0.47), 0.45, True),
    ]
    for i, (c, light, sh) in enumerate(shots, 1):
        cv2.imwrite(f"{OUT}/doc_{i}.jpg", shoot(page, c, light=light, shadow=sh), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {len(shots)} photos to {OUT}/")
