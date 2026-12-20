import argparse
import glob
import os
import cv2
import numpy as np
from PIL import Image
import isp


def strip(stages, width=320):
    tiles = []
    for name in isp.STAGES:
        v = isp.visual(name, stages[name])
        v = cv2.resize(v, (width, int(v.shape[0] * width / v.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.rectangle(v, (0, 0), (width, 30), (0, 0, 0), -1)
        cv2.putText(v, name, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(v)
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    return np.vstack(rows), tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="samples")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    gt_path = os.path.join(args.input, "ground_truth.png")
    gt = cv2.imread(gt_path) if os.path.exists(gt_path) else None

    natural = None
    if gt is not None:
        natural = np.ones(gt.shape[:2], bool)
        natural[:460, 715:] = False
        natural = natural[..., None].repeat(3, 2)
    neutrals = [(30 + c * 112, 30 + 3 * 102, 100, 90) for c in range(1, 5)]
    print(f"{'raw file':<16}{'demosaic':<10}{'WB':<13}{'gains (B,G,R)':<20}{'PSNR dB':>8}{'gray err':>10}")
    for p in sorted(glob.glob(os.path.join(args.input, "raw_*.npy"))):
        raw = np.load(p)
        name = os.path.splitext(os.path.basename(p))[0]
        for dm in ("bilinear", "malvar"):
            for wb in ("none", "gray-world", "white-patch"):
                st, gains = isp.run(raw, demosaic=dm, wb=wb)
                final = isp.to8(st["gamma + tone"])
                score = isp.psnr(final, gt, natural) if gt is not None else float("nan")
                ang = isp.neutral_angle(final, neutrals)
                print(f"{name:<16}{dm:<10}{wb:<13}{str(np.round(gains, 2)):<20}{score:>8.2f}{ang:>7.2f} deg")
        st, _ = isp.run(raw, demosaic="malvar", wb="white-patch")
        board, tiles = strip(st)
        cv2.imwrite(f"{args.out}/{name}_stages.jpg", board, [cv2.IMWRITE_JPEG_QUALITY, 92])
        frames = [Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB)) for t in tiles]
        frames[0].save(f"{args.out}/{name}_walkthrough.gif", save_all=True, append_images=frames[1:], duration=900, loop=0)
        cv2.imwrite(f"{args.out}/{name}_final.png", isp.to8(st["sharpen"]))

    if gt is not None:
        raw = np.load(os.path.join(args.input, "raw_daylight.npy"))
        a, _ = isp.run(raw, demosaic="bilinear", wb="white-patch")
        b, _ = isp.run(raw, demosaic="malvar", wb="white-patch")
        y0, x0, s = 30, 720, 200
        crops = [cv2.resize(img[y0:y0 + s, x0:x0 + s], (400, 400), interpolation=cv2.INTER_NEAREST)
                 for img in (gt, isp.to8(a["gamma + tone"]), isp.to8(b["gamma + tone"]))]
        for c, t in zip(crops, ("ground truth", "bilinear: zipper/moire", "edge-aware")):
            cv2.putText(c, t, (10, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imwrite(f"{args.out}/demosaic_zoom.png", np.hstack(crops))


if __name__ == "__main__":
    main()
