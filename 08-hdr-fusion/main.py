import argparse
import glob
import json
import os
import cv2
import numpy as np
import hdr


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(out, text, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="samples")
    ap.add_argument("--times", default=None, help="json file {filename: seconds}")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    times_file = args.times or os.path.join(args.input, "exposures.json")
    tmap = json.load(open(times_file))
    names = sorted(tmap, key=tmap.get)
    imgs = [cv2.imread(os.path.join(args.input, n)) for n in names]
    times = [tmap[n] for n in names]
    imgs = hdr.align_mtb(imgs)

    rad_ghost, _ = hdr.merge(imgs, times, deghost=False)
    rad, masks = hdr.merge(imgs, times, deghost=True)
    cv2.imwrite(f"{args.out}/radiance.hdr", rad)

    global_tm = hdr.reinhard(rad)
    local_tm = hdr.local_detail(rad)
    ghosty = hdr.local_detail(rad_ghost)
    mertens = np.clip(cv2.createMergeMertens().process(imgs) * 255, 0, 255).astype(np.uint8)
    for n, im in (("tonemap_reinhard", global_tm), ("tonemap_local", local_tm), ("no_deghost", ghosty), ("opencv_mertens", mertens)):
        cv2.imwrite(f"{args.out}/{n}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 93])

    mid = imgs[len(imgs) // 2]
    print(f"dynamic range captured : {hdr.dynamic_range_stops(rad):.1f} stops")
    print(f"well-exposed pixels    : middle exposure {100 * hdr.well_exposed_fraction(mid):.1f}% -> "
          f"HDR local {100 * hdr.well_exposed_fraction(local_tm):.1f}% | Reinhard {100 * hdr.well_exposed_fraction(global_tm):.1f}%")
    ghost_px = sum(float((m < 0.5).mean()) for m in masks) / (len(masks) - 1)
    print(f"ghost-suppressed area  : {100 * ghost_px:.2f}% of pixels per frame")

    truth = os.path.join(args.input, "true_radiance.npy")
    if os.path.exists(truth):
        gt = np.load(truth)
        est = rad[::4, ::4][:gt.shape[0], :gt.shape[1]]
        ok = (gt.mean(2) > 1e-3) & (gt.mean(2) < 50)
        err = np.abs(np.log2(est.mean(2)[ok] + 1e-6) - np.log2(gt.mean(2)[ok] + 1e-6))
        print(f"radiance error vs truth: median {np.median(err):.3f} stops")

    small = lambda im: cv2.resize(im, (440, 280))
    row1 = np.hstack([small(label(im, f"{'1/' + str(round(1 / t)) if t < 1 else str(int(t))}s")) for im, t in zip(imgs, times)])
    row2 = np.hstack([cv2.resize(label(ghosty, "merged, no deghost"), (733, 466)),
                      cv2.resize(label(local_tm, "merged + deghost + local TM"), (733, 466)),
                      cv2.resize(label(global_tm, "Reinhard global TM"), (734, 466))])
    cv2.imwrite(f"{args.out}/comparison.jpg", np.vstack([row1, row2]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
