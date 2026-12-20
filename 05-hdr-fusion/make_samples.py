import json
import os
import cv2
import numpy as np

rng = np.random.default_rng(8)
OUT = "samples"
W, H = 1100, 700


def put_text(img, text, org, font, scale, color, thickness):
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.putText(m, text, org, font, scale, 255, thickness)
    img[m > 0] = color


def desert_radiance():
    rad = np.zeros((H, W, 3), np.float32)
    y = np.linspace(0, 1, H)[:, None]
    sky = np.array([9.0, 6.0, 3.0])
    rad[:int(H * 0.45)] = sky * (1 - 0.5 * y[:int(H * 0.45), :, None])
    yy, xx = np.mgrid[0:H, 0:W]
    sun = np.exp(-((xx - 880) ** 2 + (yy - 110) ** 2) / (2 * 35 ** 2))
    rad += (sun * 400)[..., None]
    sand = np.array([1.4, 3.0, 4.2]) * 2.5
    noise = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2)
    rad[int(H * 0.45):] = sand * (1 + 0.15 * noise[int(H * 0.45):, :, None])

    wall = np.zeros((H, W), np.uint8)
    cv2.rectangle(wall, (90, 150), (560, 640), 1, -1)
    rad[wall > 0] = np.array([0.05, 0.07, 0.09])
    for i in range(5):
        for j in range(6):
            x0, y0 = 120 + j * 72, 190 + i * 85
            rad[y0:y0 + 55, x0:x0 + 48] = np.array([0.012, 0.03, 0.05]) * (1 + j * 0.2)
    put_text(rad, "SHADE", (160, 620), cv2.FONT_HERSHEY_DUPLEX, 1.8, (0.25, 0.25, 0.25), 3)
    arch = np.zeros((H, W), np.float32)
    cv2.ellipse(arch, (760, 470), (120, 160), 0, 180, 360, 1, -1)
    cv2.rectangle(arch, (640, 470), (880, 640), 1, -1)
    rad[arch > 0] = np.array([0.6, 1.4, 2.2])
    for k in range(30):
        x = 610 + k * 10
        rad[460:650, x:x + 3] *= 0.4
    put_text(rad, "MSA", (690, 560), cv2.FONT_HERSHEY_DUPLEX, 1.6, (0.15, 0.25, 0.4), 3)
    return rad


def capture(rad, t, person_x=None):
    r = rad.copy()
    if person_x is not None:
        cv2.ellipse(r, (person_x, 520), (28, 80), 0, 0, 360, (0.4, 0.3, 0.9), -1)
        cv2.circle(r, (person_x, 425), 20, (0.3, 0.5, 0.8), -1)
    x = r * t
    x = x + rng.normal(0, 0.002, x.shape)
    img = np.clip(x, 0, 1) ** (1 / 2.2)
    return (img * 255).astype(np.uint8)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rad = desert_radiance()
    times = [1 / 500, 1 / 60, 1 / 8, 1.0, 8.0]
    meta = {}
    for i, (t, px) in enumerate(zip(times, (960, 975, 990, 1005, 1020))):
        name = f"exp_{i}.jpg"
        img = capture(rad, t * 0.25, px)
        sh = (int(rng.integers(-3, 4)), int(rng.integers(-3, 4)))
        img = np.roll(img, sh, axis=(0, 1))
        cv2.imwrite(f"{OUT}/{name}", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        meta[name] = t
    json.dump(meta, open(f"{OUT}/exposures.json", "w"), indent=1)
    np.save(f"{OUT}/true_radiance.npy", (rad * 0.25).astype(np.float32)[::4, ::4])
    print("bracket:", {k: f"1/{round(1 / v)}s" if v < 1 else f"{v}s" for k, v in meta.items()})
