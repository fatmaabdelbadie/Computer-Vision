import os
import sys
import cv2
import numpy as np
from isp import bayer_masks, vignette_map, CCM

rng = np.random.default_rng(9)
OUT = "samples"

CHECKER = [(115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
           (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
           (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
           (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52)]


def test_scene(w=960, h=640):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (40, 40, 40)
    pw, ph = 100, 90
    for i, rgb in enumerate(CHECKER):
        r, c = divmod(i, 6)
        x, y = 30 + c * (pw + 12), 30 + r * (ph + 12)
        cv2.rectangle(img, (x, y), (x + pw, y + ph), rgb[::-1], -1)
    for k in range(60):
        x = 730 + k * 3
        cv2.line(img, (x, 30), (x, 230), (255, 255, 255) if k % 2 else (0, 0, 0), 1)
    yy, xx = np.mgrid[0:200, 0:200]
    zone = 127 + 127 * np.cos((xx ** 2 + yy ** 2) / 260.0)
    img[250:450, 730:930] = zone[..., None].astype(np.uint8)
    grad = np.linspace(0, 255, w - 60).astype(np.uint8)
    img[460:500, 30:w - 30] = grad[None, :, None]
    cv2.putText(img, "Build-Your-Own ISP", (40, 570), cv2.FONT_HERSHEY_DUPLEX, 1.6, (255, 255, 255), 2)
    cv2.putText(img, "black level > shading > demosaic > WB > CCM > gamma", (40, 615), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 220, 255), 2)
    return img


def srgb_to_linear(img8):
    x = img8.astype(np.float32) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def simulate_raw(srgb8, illum=(1.0, 0.85, 0.45), black=256, white=4095, iso_noise=0.0015):
    lin = srgb_to_linear(srgb8)
    rgb = lin[..., ::-1].reshape(-1, 3) @ np.linalg.inv(CCM).T
    cam = np.clip(rgb.reshape(lin.shape)[..., ::-1], 0, 1)
    cam = cam * np.array(illum[::-1])[None, None, :] * 0.85
    h, w = cam.shape[:2]
    cam *= vignette_map(h, w)[..., None]
    r, g, b = bayer_masks(h, w)
    mosaic = cam[..., 2] * r + cam[..., 1] * g + cam[..., 0] * b
    mosaic = mosaic + rng.normal(0, 1, mosaic.shape) * np.sqrt(iso_noise ** 2 + 0.0002 * mosaic)
    return np.clip(black + mosaic * (white - black), 0, white).astype(np.uint16)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    scene = test_scene() if len(sys.argv) < 2 else cv2.imread(sys.argv[1])
    cv2.imwrite(f"{OUT}/ground_truth.png", scene)
    for name, ill in (("tungsten", (1.0, 0.85, 0.45)), ("daylight", (0.8, 1.0, 0.85)), ("shade", (0.6, 0.9, 1.0))):
        np.save(f"{OUT}/raw_{name}.npy", simulate_raw(scene, illum=ill))
    print("wrote 12-bit RGGB raw files for 3 illuminants")
