import argparse
import os
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import backbone
from head import SoftmaxHead
from xray import DATA, load, enhance, classical_features, phone_capture, roc, threshold_for_sensitivity, report


def cached(net, name, imgs):
    path = os.path.join(DATA, f"cnn_{name}.npy")
    if os.path.exists(path):
        return np.load(path)
    f = backbone.features(net, list(imgs))
    np.save(path, f)
    return f


def weights(y):
    c = np.bincount(y)
    return len(y) / (2 * c)


def occlusion(img, prob_fn, patch=20, stride=10):
    logit = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / np.clip(1 - q, 1e-6, 1))
    p0 = prob_fn(img[None])[0]
    base = logit(p0)
    h, w = img.shape
    coords = [(y, x) for y in range(0, h - patch + 1, stride) for x in range(0, w - patch + 1, stride)]
    batch = np.repeat(img[None], len(coords), 0)
    for k, (y, x) in enumerate(coords):
        batch[k, y:y + patch, x:x + patch] = int(img.mean())
    drop = base - logit(prob_fn(batch))
    heat = np.zeros((h, w))
    cnt = np.zeros((h, w))
    for d, (y, x) in zip(drop, coords):
        heat[y:y + patch, x:x + patch] += d
        cnt[y:y + patch, x:x + patch] += 1
    return p0, heat / np.maximum(cnt, 1)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensitivity", type=float, default=0.97)
    ap.add_argument("--image", help="score your own chest X-ray image")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(3)

    d = load()
    (xtr, ytr), (xva, yva), (xte, yte) = d["train"], d["val"], d["test"]
    print(f"PneumoniaMNIST 128px: train {len(ytr)} (normal {np.sum(ytr == 0)}, pneumonia {np.sum(ytr == 1)}), "
          f"val {len(yva)}, test {len(yte)}")
    etr, eva, ete = enhance(xtr), enhance(xva), enhance(xte)

    ctr, cva, cte = classical_features(etr), classical_features(eva), classical_features(ete)
    classical = SoftmaxHead(l2=1e-3, epochs=60, class_weight=weights(ytr)).fit(ctr, ytr)

    net = backbone.load()
    ftr, fva, fte = cached(net, "train", etr), cached(net, "val", eva), cached(net, "test", ete)
    heads = {
        "linear": SoftmaxHead(l2=1e-3, epochs=25, class_weight=weights(ytr)).fit(ftr, ytr),
        "mlp": SoftmaxHead(hidden=256, l2=1e-3, epochs=25, class_weight=weights(ytr)).fit(ftr, ytr),
    }
    val_auc = {k: roc(yva, h.predict_proba(fva)[:, 1])[2] for k, h in heads.items()}
    best = max(val_auc, key=val_auc.get)
    cnn = heads[best]

    s_cls = classical.predict_proba(cte)[:, 1]
    s_cnn = cnn.predict_proba(fte)[:, 1]
    thr = threshold_for_sensitivity(yva, cnn.predict_proba(fva)[:, 1], a.sensitivity)
    rows = [("Classical: HOG + intensity, linear", s_cls, 0.5),
            (f"MobileNetV2 frozen + {best} head", s_cnn, 0.5),
            (f"  + screening threshold {thr:.2f}", s_cnn, thr)]
    lines = [f"{'model':38s} {'AUC':>6s} {'acc':>6s} {'sens':>6s} {'spec':>6s} {'prec':>6s}"]
    reports = []
    for name, s, t in rows:
        r = report(yte, (s >= t).astype(int))
        reports.append(r)
        lines.append(f"{name:38s} {roc(yte, s)[2]:6.3f} {r['acc']:6.3f} {r['sens']:6.3f} {r['spec']:6.3f} {r['prec']:6.3f}")
    lines.append(f"AUC delta CNN vs classical: {roc(yte, s_cnn)[2] - roc(yte, s_cls)[2]:+.3f}")
    fn = reports[2]["cm"][1, 0]
    lines.append(f"screening mode: {fn} of {np.sum(yte == 1)} pneumonia cases missed, "
                 f"{reports[2]['cm'][0, 1]} of {np.sum(yte == 0)} normals sent for review")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for name, s, _ in rows[:2]:
        f, t, auc = roc(yte, s)
        ax[0].plot(f, t, label=f"{name.strip()} (AUC {auc:.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[0].set_xlabel("false positive rate")
    ax[0].set_ylabel("sensitivity")
    ax[0].legend(fontsize=8, loc="lower right")
    ax[0].set_title("ROC, test set")
    for k, (r, title) in enumerate([(reports[1], "threshold 0.50"), (reports[2], f"screening threshold {thr:.2f}")]):
        a_ = ax[k + 1]
        a_.imshow(r["cm"], cmap="Blues")
        for i in range(2):
            for j in range(2):
                a_.text(j, i, r["cm"][i, j], ha="center", va="center", fontsize=16,
                        color="white" if r["cm"][i, j] > r["cm"].max() / 2 else "black")
        a_.set_xticks([0, 1], ["normal", "pneumonia"])
        a_.set_yticks([0, 1], ["normal", "pneumonia"])
        a_.set_xlabel("predicted")
        a_.set_ylabel("true")
        a_.set_title(f"{title}: sens {r['sens']:.2f}, spec {r['spec']:.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "roc_confusion.png"), dpi=110)
    plt.close(fig)

    def prob(imgs, head=cnn):
        return head.predict_proba(backbone.features(net, list(enhance(imgs))))[:, 1]

    aug = np.array([phone_capture(i, rng, rng.uniform(0.3, 1.0)) for i in xtr])
    faug = cached(net, "train_phone", enhance(aug))
    robust = SoftmaxHead(hidden=256 if best == "mlp" else 0, l2=1e-3, epochs=25,
                         class_weight=weights(np.concatenate([ytr, ytr]))).fit(np.vstack([ftr, faug]), np.concatenate([ytr, ytr]))
    lines.append("phone-capture stress test (photo of a monitor: perspective, glare, moire, blur, JPEG):")
    lines.append(f"  {'strength':>8s} {'AUC original head':>18s} {'AUC + phone augmentation':>25s}")
    examples = []
    for strength in (0.0, 0.5, 1.0):
        r2 = np.random.default_rng(11)
        xs = xte if strength == 0 else np.array([phone_capture(i, r2, strength) for i in xte])
        f = backbone.features(net, list(enhance(xs))) if strength else fte
        lines.append(f"  {strength:8.1f} {roc(yte, cnn.predict_proba(f)[:, 1])[2]:18.3f} {roc(yte, robust.predict_proba(f)[:, 1])[2]:25.3f}")
        examples.append(xs[5])

    fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
    for a_, img, s in zip(ax, examples, (0.0, 0.5, 1.0)):
        a_.imshow(img, cmap="gray")
        a_.set_title(f"capture strength {s}")
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "phone_capture.png"), dpi=110)
    plt.close(fig)

    pred = (s_cnn >= thr).astype(int)
    pick = [np.where((yte == 1) & (pred == 1))[0][:2], np.where((yte == 0) & (pred == 0))[0][:1],
            np.where((yte == 0) & (pred == 1))[0][:1]]
    picks = [(i, t) for idx, t in zip(pick, ["pneumonia, flagged", "normal, cleared", "normal, flagged"]) for i in idx]
    maps = [occlusion(xte[i], prob) for i, _ in picks]
    vmax = max(np.percentile(np.clip(h, 0, None), 99.5) for _, h in maps)
    fig, ax = plt.subplots(2, len(picks), figsize=(3.2 * len(picks), 6.4))
    for k, ((i, title), (p, heat)) in enumerate(zip(picks, maps)):
        ax[0, k].imshow(xte[i], cmap="gray")
        ax[0, k].set_title(f"{title}\np(pneumonia) = {p:.2f}", fontsize=10)
        ax[1, k].imshow(xte[i], cmap="gray")
        ax[1, k].imshow(np.clip(heat, 0, None), cmap="jet", alpha=0.45, vmin=0, vmax=vmax)
        ax[1, k].set_title("occlusion: drop in log-odds of pneumonia", fontsize=9)
        for a_ in ax[:, k]:
            a_.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "occlusion_maps.png"), dpi=110)
    plt.close(fig)

    if a.image:
        img = cv2.resize(cv2.imread(a.image, cv2.IMREAD_GRAYSCALE), (128, 128), interpolation=cv2.INTER_AREA)
        p = prob(img[None], robust)[0]
        lines.append(f"{a.image}: p(pneumonia) = {p:.2f} -> {'REVIEW' if p >= thr else 'normal'}")

    text = "\n".join(lines)
    print(text)
    open(os.path.join(a.out, "metrics.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
