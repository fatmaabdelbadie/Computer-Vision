import argparse
import glob
import os
import cv2
import numpy as np
from PIL import Image
from scanner import detect_page, warp_page, enhance, sharpness, true_aspect


def panel(orig, quad, page, out, h=480):
    vis = orig.copy()
    cv2.polylines(vis, [quad.astype(np.int32)], True, (0, 255, 0), 6)
    for p in quad.astype(int):
        cv2.circle(vis, tuple(p), 14, (0, 0, 255), -1)
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    tiles = [cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h)) for t in (vis, page, out)]
    return np.hstack([np.pad(t, ((0, 0), (0, 10), (0, 0)), constant_values=255) for t in tiles])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="samples")
    ap.add_argument("--mode", choices=["bw", "gray", "color"], default="bw")
    ap.add_argument("--detector", choices=["auto", "hough"], default="auto")
    ap.add_argument("--out", default="results")
    ap.add_argument("--pdf", default="results/scans.pdf")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.input, "*.jpg")) + glob.glob(os.path.join(args.input, "*.png"))) if os.path.isdir(args.input) else [args.input]
    os.makedirs(args.out, exist_ok=True)
    pages, focals = [], []
    print(f"{'file':<14}{'method':<12}{'h/w':>6}{'focal':>8}  {'format':<10}{'size':<12}{'sharpness':>10}")
    for p in paths:
        img = cv2.imread(p)
        quad, method = detect_page(img, force=args.detector)
        ratio, f = true_aspect(quad, img.shape)
        if f:
            focals.append(f)
        page, fmt, _ = warp_page(img, quad, np.median(focals) if focals else None)
        out = enhance(page, args.mode)
        s = sharpness(page)
        flag = "  <- retake, blurry" if s < 60 else ""
        name = os.path.splitext(os.path.basename(p))[0]
        print(f"{name:<14}{method:<12}{ratio or float("nan"):>6.3f}{f or float("nan"):>8.0f}  {fmt:<10}{f'{page.shape[1]}x{page.shape[0]}':<12}{s:>10.1f}{flag}")
        cv2.imwrite(f"{args.out}/{name}_scan.png", out)
        cv2.imwrite(f"{args.out}/{name}_panel.jpg", panel(img, quad, page, out))
        pages.append(Image.fromarray(out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).convert("RGB"))
    if pages:
        pages[0].save(args.pdf, save_all=True, append_images=pages[1:])
        print(f"PDF with {len(pages)} pages -> {args.pdf}")


if __name__ == "__main__":
    main()
