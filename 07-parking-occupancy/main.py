import argparse
import json
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from lot_sim import Lot, save_bays, ENTRANCE, bays
from occupancy import BayMonitor, draw


def frames_from(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        while True:
            ok, f = cap.read()
            if not ok:
                return
            yield f, None
    lot = Lot(args.frames, seed=args.seed)
    for t in range(args.frames):
        yield lot.frame(t), (lot.truth(t), lot.settled(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="fixed-camera clip of a real car park")
    ap.add_argument("--bays", default="bays.json")
    ap.add_argument("--frames", type=int, default=360)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if not os.path.exists(args.bays):
        save_bays(args.bays)
    cfg = json.load(open(args.bays))
    mon = BayMonitor(cfg["bays"], cfg["entrance"])

    raws, smooth, truths, settled, gif = [], [], [], [], []
    for t, (f, gt) in enumerate(frames_from(args)):
        raw, st, moving = mon.update(f)
        raws.append(raw)
        smooth.append(st)
        if gt is not None:
            truths.append(gt[0])
            settled.append(gt[1])
        if t % 6 == 0:
            vis = draw(f, mon, raw, st, moving)
            gif.append(Image.fromarray(cv2.cvtColor(cv2.resize(vis, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)).quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        if t == 150:
            cv2.imwrite(f"{args.out}/snapshot.jpg", draw(f, mon, raw, st, moving))
    gif[0].save(f"{args.out}/parking.gif", save_all=True, append_images=gif[1:], duration=110, loop=0)

    raws, smooth = np.array(raws), np.array(smooth)
    flick = lambda a: int(np.abs(np.diff(a.astype(int), axis=0)).sum())
    print(f"frames {len(raws)} | bays {raws.shape[1]}")
    if truths:
        gt = np.array(truths)
        ok = np.array(settled)
        ok[:10] = False
        print(f"raw per-bay accuracy      : {100 * (raws == gt)[ok].mean():.2f}%  (excluding +-10 frames around arrivals/departures)")
        print(f"smoothed per-bay accuracy : {100 * (smooth == gt)[ok].mean():.2f}%")
        print(f"state flips  raw {flick(raws)} | smoothed {flick(smooth)} | true {flick(gt)}")

    names = [b["id"] for b in cfg["bays"]]
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), gridspec_kw={"height_ratios": [2, 1]})
    ax[0].imshow(smooth.T, aspect="auto", cmap="RdYlGn_r", interpolation="nearest")
    ax[0].set_yticks(range(len(names)), names, fontsize=7)
    ax[0].set_title("bay occupancy over time (red = occupied)")
    rate = smooth.mean(1) * 100
    ax[1].plot(rate, label="detected")
    if truths:
        ax[1].plot(np.array(truths).mean(1) * 100, "k--", lw=1, label="ground truth")
    ax[1].set_ylabel("occupancy %")
    ax[1].set_xlabel("frame")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(f"{args.out}/occupancy_timeline.png", dpi=110)
    print(f"peak occupancy {rate.max():.0f}% at frame {int(rate.argmax())}")


if __name__ == "__main__":
    main()
