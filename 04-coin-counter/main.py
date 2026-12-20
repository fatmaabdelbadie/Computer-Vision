import argparse
import glob
import json
import os
from collections import Counter
import cv2
from coins import count, annotate, DENOMS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="samples")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(args.input, "*.jpg"))) if os.path.isdir(args.input) else [args.input]
    truth_file = os.path.join(args.input, "truth.json") if os.path.isdir(args.input) else ""
    truth = json.load(open(truth_file)) if os.path.exists(truth_file) else {}

    tot_true = tot_hit = tot_hit_size = 0
    for p in paths:
        img = cv2.imread(p)
        coins, px_mm, rect = count(img)
        vis, total, tally = annotate(img, coins, rect)
        name = os.path.basename(p)
        cv2.imwrite(os.path.join(args.out, name.replace(".jpg", "_counted.jpg")), vis)
        line = f"{name:<14} scale {px_mm:.2f} px/mm | {len(coins):>2} coins | total {total:6.2f} EGP"
        if name in truth:
            t = Counter(truth[name])
            hits = sum(min(t[k], tally.get(k, 0)) for k in DENOMS)
            true_total = sum(DENOMS[k]["value"] * v for k, v in t.items())
            tot_true += sum(t.values())
            tot_hit += hits
            size_only = Counter(c["name"] for c in count(img, use_metal=False)[0])
            tot_hit_size += sum(min(t[k], size_only.get(k, 0)) for k in DENOMS)
            line += f" (true {true_total:.2f}) | per-coin acc {hits}/{sum(t.values())}"
        print(line)
    if tot_true:
        print(f"denomination accuracy  size only: {100 * tot_hit_size / tot_true:.1f}%  |  size + metal: {100 * tot_hit / tot_true:.1f}%  ({tot_true} coins)")


if __name__ == "__main__":
    main()
