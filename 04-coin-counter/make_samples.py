import json
import os
import cv2
import numpy as np
from coins import DENOMS, REF_MM

rng = np.random.default_rng(11)
OUT = "samples"
PX_MM = 6.0
GOLD = np.array([60, 170, 215], np.float32)
SILVER = np.array([195, 195, 190], np.float32)


def put_text(img, text, org, font, scale, color, thickness):
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.putText(m, text, org, font, scale, 255, thickness)
    img[m > 0] = color


def draw_coin(img, cx, cy, r, metal):
    yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inside = d <= r
    core = d <= 0.66 * r
    if metal == "bimetal":
        col_core, col_ring = SILVER, GOLD
    elif metal == "brass":
        col_core = col_ring = GOLD
    else:
        col_core = col_ring = SILVER
    ang = np.arctan2(yy - cy, xx - cx)
    shade = 0.82 + 0.25 * np.cos(ang + 0.8) * (d / r)
    rel = 1 + 0.06 * np.sin(d / 2.2) + 0.05 * rng.normal(0, 1, d.shape)
    for mask, col in ((inside & ~core, col_ring), (core, col_core)):
        img[mask] = (col * (shade * rel)[..., None])[mask]
    rim = (d > r - 3) & inside
    img[rim] *= 0.7
    put_text(img, "EG", (int(cx - r * 0.45), int(cy + r * 0.2)), cv2.FONT_HERSHEY_SIMPLEX, r / 45, (60, 60, 60), 2)


def scene(n_coins, px_mm):
    H, W = 900, 1200
    img = np.full((H, W, 3), (205, 208, 212), np.float32)
    img += cv2.GaussianBlur(rng.normal(0, 8, (H, W, 1)).astype(np.float32), (0, 0), 2)[..., None]
    global PX_MM
    PX_MM = px_mm
    side = int(REF_MM * PX_MM)
    cv2.rectangle(img, (W - side - 40, H - side - 40), (W - 40, H - 40), (170, 70, 20), -1)
    placed, truth = [], []
    names = list(DENOMS)
    tries = 0
    while len(placed) < n_coins and tries < 5000:
        tries += 1
        name = names[rng.integers(len(names))]
        r = DENOMS[name]["diam_mm"] * PX_MM / 2
        x, y = rng.uniform(r + 20, W - side - 80), rng.uniform(r + 20, H - r - 20)
        if all(np.hypot(x - px, y - py) > r + pr + 2 for px, py, pr in placed):
            shadow = np.zeros((H, W), np.float32)
            cv2.circle(shadow, (int(x + 6), int(y + 8)), int(r), 1, -1)
            img *= (1 - 0.35 * cv2.GaussianBlur(shadow, (0, 0), 5))[..., None]
            draw_coin(img, x, y, r, DENOMS[name]["metal"])
            placed.append((x, y, r))
            truth.append(name)
    gx = np.linspace(0.85, 1.08, W)[None, :, None]
    img = img * gx + rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), truth


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    truth = {}
    for i, (n, pxmm) in enumerate(((9, 6.0), (14, 4.6), (18, 5.2), (12, 7.0), (22, 4.2)), 1):
        img, t = scene(n, pxmm)
        cv2.imwrite(f"{OUT}/coins_{i}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        truth[f"coins_{i}.jpg"] = t
    json.dump(truth, open(f"{OUT}/truth.json", "w"), indent=1)
    print("wrote", len(truth), "photos")
