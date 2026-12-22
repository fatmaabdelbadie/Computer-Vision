import argparse
import glob
import os
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import backbone
from head import SoftmaxHead, knn_proba, confusion
from leaf import (CLASSES, COLORS, LABELS, load_plantvillage, split, plantvillage_mask, foliage_mask, isolate,
                  classical_features, yellow_fraction, tiles, gray_world, field_augment)


def standardize(a, b):
    mu, sd = a.mean(0), a.std(0) + 1e-6
    return (a - mu) / sd, (b - mu) / sd


def scan(img, net, head, win=192, stride=96, wb=True, min_conf=0.55):
    s = 1008 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    src = gray_world(img) if wb else img
    mask = foliage_mask(img)
    boxes = tiles(img, mask, win, stride)
    votes = np.zeros(mask.shape + (len(CLASSES),), np.float32)
    if boxes:
        crops = [isolate(src[y:y + win, x:x + win], mask[y:y + win, x:x + win]) for x, y, _ in boxes]
        probs = head.predict_proba(backbone.features(net, [c[..., ::-1] for c in crops]))
        for (x, y, _), p in zip(boxes, probs):
            votes[y:y + win, x:x + win] += p
    total = votes.sum(-1)
    covered = (total > 0) & (mask > 0)
    conf = votes.max(-1) / np.maximum(total, 1e-6)
    label = np.where(conf >= min_conf, votes.argmax(-1), len(CLASSES))
    overlay = img.copy()
    for k, c in enumerate(CLASSES):
        sel = covered & (label == k)
        overlay[sel] = (0.5 * overlay[sel] + 0.5 * np.array(COLORS[c])).astype(np.uint8)
    edge = cv2.morphologyEx(covered.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    unsure = covered & (label == len(CLASSES))
    overlay[unsure] = (0.6 * overlay[unsure] + 0.4 * np.array([90, 90, 90])).astype(np.uint8)
    overlay[edge] = (255, 255, 255)
    share = {c: float(np.mean(label[covered] == k)) if covered.any() else 0.0 for k, c in enumerate(CLASSES + ["uncertain"])}
    return img, overlay, share, float(covered.mean()), yellow_fraction(img, mask)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--campus", default="samples/campus")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "campus"), exist_ok=True)

    x, y, species = load_plantvillage(224)
    masks = np.array([plantvillage_mask(i) for i in x])
    iso = np.array([isolate(i, m) for i, m in zip(x, masks)])
    tr, te = split(y)
    print(f"PlantVillage subset: {len(y)} leaves, {len(set(species))} crops, 5 symptom groups -> train {len(tr)} / test {len(te)}")

    small = [cv2.resize(i, (128, 128), interpolation=cv2.INTER_AREA) for i in iso]
    small_m = [cv2.resize(m, (128, 128), interpolation=cv2.INTER_NEAREST) for m in masks]
    cf = np.array([classical_features(i, m) for i, m in zip(small, small_m)])
    ctr, cte = standardize(cf[tr], cf[te])
    p_knn = knn_proba(ctr, y[tr], cte, k=5, classes=5).argmax(1)

    net = backbone.load()
    feat_path = os.path.join("data", "cnn_features.npy")
    if os.path.exists(feat_path) and len(np.load(feat_path)) == len(y):
        f = np.load(feat_path)
    else:
        f = backbone.features(net, [i[..., ::-1] for i in iso])
        np.save(feat_path, f)
    lin = SoftmaxHead(l2=1e-3, epochs=60).fit(f[tr], y[tr])
    mlp = SoftmaxHead(hidden=256, l2=1e-3, epochs=60).fit(f[tr], y[tr])
    rows = [("Colour + LBP texture, kNN (k=5)", p_knn), ("MobileNetV2 frozen + softmax head", lin.predict(f[te])),
            ("MobileNetV2 frozen + MLP head", mlp.predict(f[te]))]
    lines = [f"{'model':36s} {'acc':>7s}  per-class recall"]
    for name, p in rows:
        m = confusion(y[te], p, 5)
        rec = np.diag(m) / m.sum(1)
        lines.append(f"{name:36s} {np.mean(p == y[te]) * 100:6.2f}%  " + " ".join(f"{c[:8]}={r:.2f}" for c, r in zip(CLASSES, rec)))
    lines.append(f"accuracy delta CNN vs classical: {(np.mean(rows[1][1] == y[te]) - np.mean(p_knn == y[te])) * 100:+.2f} points")

    held = species == "potato"
    if held.any():
        keep = ~held
        lo = SoftmaxHead(l2=1e-3, epochs=60).fit(f[keep], y[keep])
        acc_lo = np.mean(lo.predict(f[held]) == y[held])
        lines.append(f"unseen-crop test (potato removed from training, {held.sum()} potato leaves): {acc_lo * 100:.1f}%")

    m = confusion(y[te], rows[1][1], 5)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(m, cmap="Greens")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, m[i, j], ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xticks(range(5), [c.replace("_", "\n") for c in CLASSES], fontsize=8)
    ax.set_yticks(range(5), [c.replace("_", " ") for c in CLASSES], fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("MobileNetV2 + softmax head, PlantVillage test split")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "confusion.png"), dpi=110)
    plt.close(fig)

    rng = np.random.default_rng(5)
    aug_path = os.path.join("data", "cnn_field_aug.npy")
    reps = 2
    if os.path.exists(aug_path) and len(np.load(aug_path)) == reps * len(y):
        fa = np.load(aug_path)
    else:
        aug = [field_augment(i, m, rng) for _ in range(reps) for i, m in zip(x, masks)]
        fa = backbone.features(net, [i[..., ::-1] for i in aug])
        np.save(aug_path, fa)
    ya = np.tile(y, reps)
    tra = np.concatenate([tr + k * len(y) for k in range(reps)])
    field = SoftmaxHead(l2=1e-3, epochs=60).fit(np.vstack([f[tr], fa[tra]]), np.concatenate([y[tr], ya[tra]]))
    tea = np.concatenate([te + k * len(y) for k in range(reps)])
    lines.append(f"field-augmented head: {np.mean(field.predict(f[te]) == y[te]) * 100:.2f}% on whole leaves, "
                 f"{np.mean(field.predict(fa[tea]) == ya[tea]) * 100:.2f}% on sunlit leaf fragments "
                 f"(lab-only head: {np.mean(lin.predict(fa[tea]) == ya[tea]) * 100:.2f}%)")
    lab_head = SoftmaxHead(l2=1e-3, epochs=60).fit(f, y)
    head = SoftmaxHead(l2=1e-3, epochs=60).fit(np.vstack([f, fa]), np.concatenate([y, ya]))
    photos = sorted(glob.glob(os.path.join(a.campus, "*.jpg")) + glob.glob(os.path.join(a.campus, "*.png")))
    report = ["photo,leaf_area," + ",".join(CLASSES) + ",uncertain,yellow_pixels,lab_only_healthy"]
    panels = []
    lines.append(f"campus scan ({len(photos)} photos): share of scanned leaf area per class")
    for p in photos:
        img, overlay, share, area, yellow = scan(cv2.imread(p), net, head)
        _, lab_overlay, lab_share, _, _ = scan(cv2.imread(p), net, lab_head, wb=False, min_conf=0.0)
        name = os.path.splitext(os.path.basename(p))[0]
        cv2.imwrite(os.path.join(a.out, "campus", f"{name}_health.jpg"), np.hstack([img, overlay]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        report.append(f"{name},{area:.3f}," + ",".join(f"{share[c]:.3f}" for c in CLASSES + ["uncertain"]) + f",{yellow:.3f},{lab_share['healthy']:.3f}")
        top = sorted(share.items(), key=lambda kv: -kv[1])[:2]
        lines.append(f"  {name}: " + ", ".join(f"{c} {v * 100:.0f}%" for c, v in top) + f" | yellow pixels {yellow * 100:.0f}%"
                     f" | lab-only model: healthy {lab_share['healthy'] * 100:.0f}%, mildew {lab_share['mildew_mold'] * 100:.0f}%")
        panels.append((name, overlay, share))
        if name == os.path.splitext(os.path.basename(photos[0]))[0]:
            cv2.imwrite(os.path.join(a.out, "before_after_adaptation.jpg"), np.hstack([lab_overlay, overlay]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    open(os.path.join(a.out, "campus_report.csv"), "w").write("\n".join(report) + "\n")

    if panels:
        cols = 5
        rows_n = -(-len(panels) // cols)
        fig, axes = plt.subplots(rows_n, cols, figsize=(3.2 * cols, 4.4 * rows_n))
        for ax, (name, ov, share) in zip(np.ravel(axes), panels):
            ax.imshow(ov[..., ::-1])
            ax.set_title(f"{name}\nhealthy {share['healthy'] * 100:.0f}%  uncertain {share['uncertain'] * 100:.0f}%", fontsize=10)
            ax.axis("off")
        for ax in np.ravel(axes)[len(panels):]:
            ax.axis("off")
        fig.legend(handles=[Patch(color=np.array(COLORS[c][::-1]) / 255, label=LABELS[c]) for c in CLASSES] +
                   [Patch(color=(0.45, 0.45, 0.45), label="uncertain")], loc="lower center", ncol=6, fontsize=10)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(os.path.join(a.out, "campus_health_maps.jpg"), dpi=80)
        plt.close(fig)

    text = "\n".join(lines)
    print(text)
    open(os.path.join(a.out, "metrics.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
