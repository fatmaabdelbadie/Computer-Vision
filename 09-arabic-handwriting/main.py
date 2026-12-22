import argparse
import os
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from arabic import ALPHABET, FAMILIES, DATA, load_ahcd, center, hog, cnn_input, compose, binarize, segment, decode, lexicon
from head import SoftmaxHead, knn_proba, confusion
import backbone

plt.rcParams["font.family"] = "Arial"


def cached_features(net, name, imgs, size):
    path = os.path.join(DATA, f"cnn_{name}_{size}.npy")
    if os.path.exists(path):
        return np.load(path)
    f = backbone.features(net, cnn_input(imgs), size)
    np.save(path, f)
    return f


def family_share(y, p):
    fam = {c: i for i, f in enumerate(FAMILIES) for c in f}
    wrong = y != p
    same = [fam.get(ALPHABET[a], -1) == fam.get(ALPHABET[b], -2) for a, b in zip(y[wrong], p[wrong])]
    return np.mean(same) if same else 0.0


def macro_f1(m):
    tp = np.diag(m)
    prec = tp / np.maximum(m.sum(0), 1)
    rec = tp / np.maximum(m.sum(1), 1)
    return np.mean(2 * prec * rec / np.maximum(prec + rec, 1e-9))


def plot_confusion(m, path):
    mm = m / m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(mm, cmap="magma_r", vmin=0, vmax=0.15)
    ax.set_xticks(range(28), list(ALPHABET), fontsize=11)
    ax.set_yticks(range(28), list(ALPHABET), fontsize=11)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(28):
        for j in range(28):
            if i != j and m[i, j] >= 4:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=7, color="white")
    ax.set_title("Letter confusions (off-diagonal counts)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_errors(x, y, p, path, n=24):
    idx = np.where(y != p)[0][:n]
    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    for a, i in zip(axes.ravel(), idx):
        a.imshow(255 - x[i], cmap="gray")
        a.set_title(f"{ALPHABET[y[i]]} → {ALPHABET[p[i]]}", fontsize=14)
        a.axis("off")
    for a in axes.ravel()[len(idx):]:
        a.axis("off")
    fig.suptitle("Misread letters (true → predicted)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def read_word(img, model):
    b, g = binarize(img)
    segs = segment(b, g)
    if not segs:
        return b, [], None
    probs = model([s[0] for s in segs])
    return b, segs, probs


def plot_words(samples, path):
    fig, axes = plt.subplots(len(samples), 1, figsize=(9, 1.6 * len(samples)))
    for a, (img, segs, truth, raw, fixed) in zip(axes, samples):
        vis = cv2.cvtColor(255 - img, cv2.COLOR_GRAY2RGB)
        for _, (x0, y0, x1, y1) in segs:
            cv2.rectangle(vis, (int(x0) - 1, int(y0) - 1), (int(x1) + 1, int(y1) + 1), (0, 150, 255), 1)
        a.imshow(vis)
        ok = "" if fixed == truth else "(wrong)"
        a.set_title(f"true {truth}   |   letters {raw}   |   lexicon {fixed} {ok}", fontsize=12)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="photo of handwritten isolated Arabic letters (dark ink on light paper)")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--words", type=int, default=500)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(7)

    d = load_ahcd()
    (xtr_raw, ytr), (xte_raw, yte) = d["train"], d["test"]
    xtr = np.array([center(i) for i in xtr_raw])
    xte = np.array([center(i) for i in xte_raw])
    print(f"AHCD: {len(xtr)} train / {len(xte)} test letters, 28 classes, 60 writers")

    rows = []
    t = time.time()
    htr, hte = hog(xtr), hog(xte)
    p_knn = knn_proba(htr, ytr, hte, k=5).argmax(1)
    rows.append(("HOG + kNN (k=5)", p_knn, time.time() - t))

    net = backbone.load()
    t = time.time()
    ftr = cached_features(net, "train", xtr, a.size)
    fte = cached_features(net, "test", xte, a.size)
    t_feat = time.time() - t

    t = time.time()
    lin = SoftmaxHead(epochs=30).fit(ftr, ytr)
    rows.append(("MobileNetV2 frozen + softmax head", lin.predict(fte), time.time() - t + t_feat))

    t = time.time()
    mlp = SoftmaxHead(hidden=512, l2=1e-3, epochs=30).fit(ftr, ytr)
    rows.append(("MobileNetV2 frozen + MLP head", mlp.predict(fte), time.time() - t + t_feat))

    t = time.time()
    ctr, cte = np.hstack([ftr, htr * 4]), np.hstack([fte, hte * 4])
    fused = SoftmaxHead(hidden=512, l2=1e-3, epochs=30).fit(ctr, ytr)
    p_fused = fused.predict(cte)
    rows.append(("MobileNetV2 + HOG fused, MLP head", p_fused, time.time() - t + t_feat))

    lines = [f"{'model':38s} {'acc':>7s} {'macroF1':>8s} {'dot-family errors':>18s}"]
    for name, p, _ in rows:
        m = confusion(yte, p, 28)
        lines.append(f"{name:38s} {np.mean(p == yte) * 100:6.2f}% {macro_f1(m):8.3f} {family_share(yte, p) * 100:17.1f}%")
    best = max(rows, key=lambda r: np.mean(r[1] == yte))
    lines.append(f"delta CNN-best vs classical baseline: {(np.mean(best[1] == yte) - np.mean(p_knn == yte)) * 100:+.2f} points")

    m = confusion(yte, best[1], 28)
    plot_confusion(m, os.path.join(a.out, "confusion.png"))
    plot_errors(xte, yte, best[1], os.path.join(a.out, "errors.png"))
    off = m.copy()
    np.fill_diagonal(off, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(-off.ravel())[:6], off.shape))[0]
    lines.append("top confusions: " + ", ".join(f"{ALPHABET[i]}→{ALPHABET[j]} ({off[i, j]})" for i, j in pairs))

    def model(glyphs):
        g = np.array(glyphs)
        f = backbone.features(net, cnn_input(g), a.size)
        return fused.predict_proba(np.hstack([f, hog(g) * 4]))

    words = lexicon()
    pool = [xte_raw[yte == k] for k in range(28)]
    seg_ok = raw_ok = lex_ok = chars = char_ok = 0
    demo = []
    for i in range(a.words):
        w = words[rng.integers(len(words))]
        img = compose(w, pool, rng)
        b, segs, probs = read_word(img, model)
        if len(segs) != len(w):
            continue
        seg_ok += 1
        raw, fixed = decode(probs, words)
        raw_ok += raw == w
        lex_ok += fixed == w
        chars += len(w)
        char_ok += sum(x == y for x, y in zip(raw, w))
        if len(demo) < 7 and (len(demo) < 5 or raw != w):
            demo.append((img, segs, w, raw, fixed))
    plot_words(demo, os.path.join(a.out, "word_reader.png"))
    lines += [
        f"word reader on {a.words} words built from unseen test-set handwriting ({len(words)}-word lexicon):",
        f"  segmentation correct        {seg_ok / a.words * 100:6.2f}%",
        f"  character accuracy in words {char_ok / max(chars, 1) * 100:6.2f}%",
        f"  word accuracy, letters only {raw_ok / max(seg_ok, 1) * 100:6.2f}%",
        f"  word accuracy, + lexicon    {lex_ok / max(seg_ok, 1) * 100:6.2f}%",
    ]

    if a.image:
        img = cv2.imread(a.image)
        b, segs, probs = read_word(img, model)
        raw, fixed = decode(probs, words) if probs is not None else ("", "")
        lines.append(f"{a.image}: letters {raw} | lexicon {fixed}")
        plot_words([(b, segs, fixed, raw, fixed)], os.path.join(a.out, "my_word.png"))

    report = "\n".join(lines)
    print(report)
    open(os.path.join(a.out, "metrics.txt"), "w", encoding="utf-8").write(report + "\n")


if __name__ == "__main__":
    main()
