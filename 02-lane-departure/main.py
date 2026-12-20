import argparse
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from lanes import LaneTracker, draw_hud
from road_sim import make_clip


def save_gif(frames, path, step=4, width=420):
    imgs = []
    for f in frames[::step]:
        h = int(f.shape[0] * width / f.shape[1])
        imgs.append(Image.fromarray(cv2.cvtColor(cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)).quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=120, loop=0)


def run(frames, gts=None):
    tr = LaneTracker()
    outs, est, found = [], [], []
    for t, f in enumerate(frames):
        st = tr.update(f)
        outs.append(draw_hud(f, st, tr, t))
        est.append(np.nan if st["offset"] is None else st["offset"])
        found.append(st["found"])
    est = np.array(est)
    report = {"detect_rate": float(np.mean(found))}
    if gts is not None:
        gts = np.array(gts)
        ok = ~np.isnan(est)
        report["mae_m"] = float(np.mean(np.abs(est[ok] - gts[ok])))
        gt_dep, pr_dep = np.abs(gts) > 0.6, np.abs(np.nan_to_num(est)) > 0.6
        tp = np.sum(gt_dep & pr_dep)
        report["alert_precision"] = float(tp / max(1, pr_dep.sum()))
        report["alert_recall"] = float(tp / max(1, gt_dep.sum()))
    return outs, est, report


def read_video(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (960, 540)))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="real dashcam clip; omit to use the built-in simulator")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.video:
        outs, _, rep = run(read_video(args.video))
        save_gif(outs, f"{args.out}/custom.gif")
        print(rep)
        return

    plt.figure(figsize=(10, 4))
    for name, night in (("day", False), ("night", True)):
        clip = make_clip(240, night=night, seed=1 if night else 0)
        frames, gts = zip(*clip)
        outs, est, rep = run(list(frames), list(gts))
        save_gif(outs, f"{args.out}/lane_{name}.gif")
        cv2.imwrite(f"{args.out}/lane_{name}_frame.jpg", outs[60])
        print(f"{name:>5}: detection {rep['detect_rate']*100:.1f}% | offset MAE {rep['mae_m']*100:.1f} cm | "
              f"alert precision {rep['alert_precision']*100:.1f}% recall {rep['alert_recall']*100:.1f}%")
        if name == "day":
            plt.plot(gts, "k--", label="ground truth")
        plt.plot(est, label=f"estimated ({name})")
    plt.axhspan(0.6, 1.3, color="red", alpha=0.08)
    plt.axhspan(-1.3, -0.6, color="red", alpha=0.08)
    plt.xlabel("frame")
    plt.ylabel("offset from lane centre (m)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{args.out}/offset_tracking.png", dpi=110)


if __name__ == "__main__":
    main()
