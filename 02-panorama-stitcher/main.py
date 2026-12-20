import argparse
import glob
import json
import os
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import stitcher as st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="samples")
    ap.add_argument("--blend", choices=["feather", "multiband", "both"], default="both")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(args.input, "*.jpg")) + glob.glob(os.path.join(args.input, "*.png")))
    names = [os.path.basename(p) for p in paths]
    imgs = [cv2.imread(p) for p in paths]
    t0 = time.time()
    feats = st.features(imgs)
    inl, Hs = st.match_graph(feats)
    ref, parent, edges = st.spanning_tree(inl)
    Hr = st.homographies_to_ref(ref, parent, Hs)
    order = st.left_to_right(imgs, Hr)
    print("reference image :", names[ref])
    print("recovered order :", " -> ".join(names[i] for i in order))
    for i, j, k in edges:
        print(f"  link {names[i]} <-> {names[j]}: {k} RANSAC inliers")

    truth_path = os.path.join(args.input, "true_order.json")
    if os.path.exists(truth_path):
        truth = json.load(open(truth_path))
        rec = [truth[names[i]] for i in order]
        ok = rec == sorted(rec) or rec == sorted(rec, reverse=True)
        print("order matches ground truth:", ok)

    warped, masks = st.warp_all(imgs, Hr)
    gains = st.gain_compensation(warped, masks, ref, parent)
    print("exposure gains  :", {names[i]: round(g, 3) for i, g in gains.items()})
    results = {}
    if args.blend in ("feather", "both"):
        results["feather"] = st.crop_valid(st.feather({k: v.copy() for k, v in warped.items()}, masks))
    if args.blend in ("multiband", "both"):
        results["multiband"] = st.crop_valid(st.multiband(warped, masks))
    for k, pano in results.items():
        cv2.imwrite(f"{args.out}/panorama_{k}.jpg", pano, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"panorama ({k}) : {pano.shape[1]}x{pano.shape[0]} px")
    print(f"total time      : {time.time() - t0:.1f}s")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1, 2.2]})
    ax[0].imshow(inl, cmap="magma")
    ax[0].set_xticks(range(len(names)), names, rotation=45)
    ax[0].set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax[0].text(j, i, inl[i, j], ha="center", va="center", color="w" if inl[i, j] < inl.max() / 2 else "k", fontsize=8)
    ax[0].set_title("pairwise RANSAC inliers")
    strip = np.hstack([cv2.resize(imgs[i], (240, int(imgs[i].shape[0] * 240 / imgs[i].shape[1]))) for i in order])
    ax[1].imshow(cv2.cvtColor(strip, cv2.COLOR_BGR2RGB))
    ax[1].set_title("auto-ordered shots")
    ax[1].axis("off")
    plt.tight_layout()
    plt.savefig(f"{args.out}/match_graph.png", dpi=110)


if __name__ == "__main__":
    main()
