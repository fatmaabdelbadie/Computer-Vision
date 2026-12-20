import json
import os
import cv2
import numpy as np

rng = np.random.default_rng(3)
OUT = "samples"


def put_text(img, text, org, font, scale, color, thickness):
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.putText(m, text, org, font, scale, 255, thickness)
    img[m > 0] = color


def landmark_scene(w=3400, h=900):
    y = np.linspace(0, 1, h)[:, None, None]
    img = ((1 - y) * np.array([235, 190, 120]) + y * np.array([250, 225, 200])) * np.ones((1, w, 1))
    img = img.astype(np.float32)
    ground = int(h * 0.62)
    sand = np.array([120, 185, 225], np.float32)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (h - ground, w)).astype(np.float32), (0, 0), 3)
    img[ground:] = sand + 28 * noise[..., None]
    cv2.circle(img, (2700, 140), 70, (180, 245, 255), -1)

    for cx, base, hgt in ((700, 900, 420), (1350, 620, 300), (1850, 420, 210)):
        tri = np.array([[cx - base // 2, ground + 30], [cx + base // 2, ground + 30], [cx, ground + 30 - hgt]], np.int32)
        cv2.fillPoly(img, [tri], (95, 160, 205))
        cv2.fillPoly(img, [np.array([tri[1], tri[2], [cx + base // 8, ground + 30]], np.int32)], (70, 125, 170))
        for r in range(ground + 30 - hgt, ground + 30, 14):
            half = (r - (ground + 30 - hgt)) * base / (2 * hgt)
            cv2.line(img, (int(cx - half), r), (int(cx + half), r), (80, 140, 185), 1)
            for bx in np.arange(cx - half + (r % 28) / 2, cx + half, 26):
                cv2.line(img, (int(bx), r), (int(bx), r + 13), (75, 135, 180), 1)

    for x in (250, 2250, 2450, 3150):
        cv2.line(img, (x, ground + 40), (x + 15, ground - 220), (40, 70, 100), 14)
        for a in np.linspace(0, 2 * np.pi, 9)[:-1]:
            tip = (int(x + 15 + 110 * np.cos(a)), int(ground - 220 + 55 * np.sin(a) + 30))
            cv2.line(img, (x + 15, ground - 220), tip, (50, 120, 60), 10)

    bx = 2600
    cv2.rectangle(img, (bx, ground - 260), (bx + 520, ground + 40), (215, 215, 220), -1)
    for i in range(6):
        for j in range(4):
            cv2.rectangle(img, (bx + 25 + i * 82, ground - 235 + j * 70), (bx + 80 + i * 82, ground - 190 + j * 70), (120, 80, 40), -1)
    put_text(img, "MSA", (bx + 170, ground - 270), cv2.FONT_HERSHEY_DUPLEX, 2.8, (40, 40, 160), 6)

    for _ in range(260):
        p = (int(rng.integers(0, w)), int(rng.integers(ground + 20, h)))
        cv2.circle(img, p, int(rng.integers(3, 12)), tuple(float(c) for c in sand * rng.uniform(0.55, 0.85)), -1)
    for _ in range(40):
        p = (int(rng.integers(0, w)), int(rng.integers(20, ground - 300)))
        cv2.ellipse(img, p, (int(rng.integers(40, 110)), int(rng.integers(12, 25))), 0, 0, 360, (250, 245, 245), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def views(scene, n=5, vw=900, overlap=0.4):
    step = int(vw * (1 - overlap))
    h = scene.shape[0]
    out = []
    for i in range(n):
        x0 = 60 + i * step
        crop = scene[:, x0:x0 + vw].copy()
        j = rng.uniform(-25, 25, (4, 2)).astype(np.float32)
        src = np.float32([[0, 0], [vw, 0], [vw, h], [0, h]])
        M = cv2.getPerspectiveTransform(src, src + j)
        crop = cv2.warpPerspective(crop, M, (vw, h), borderMode=cv2.BORDER_REFLECT)
        gain = rng.uniform(0.8, 1.2)
        crop = np.clip(crop.astype(np.float32) * gain + rng.normal(0, 3, crop.shape), 0, 255).astype(np.uint8)
        out.append(crop)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    scene = landmark_scene()
    vs = views(scene)
    perm = rng.permutation(len(vs))
    names = {}
    for k, idx in enumerate(perm):
        fname = f"shot_{chr(97 + k)}.jpg"
        cv2.imwrite(f"{OUT}/{fname}", vs[idx], [cv2.IMWRITE_JPEG_QUALITY, 90])
        names[fname] = int(idx)
    with open(f"{OUT}/true_order.json", "w") as f:
        json.dump(names, f, indent=2)
    print("shuffled shots:", names)
