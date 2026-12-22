import glob
import re
import os
import cv2
import numpy as np

CLASSES = ["healthy", "spots_blight", "yellowing_virus", "mildew_mold", "mite_damage"]
COLORS = {"healthy": (60, 200, 60), "spots_blight": (40, 40, 230), "yellowing_virus": (0, 215, 255),
          "mildew_mold": (230, 230, 230), "mite_damage": (200, 60, 200)}
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pv")
GRAY = 128
LABELS = {"healthy": "healthy", "spots_blight": "spots / blight", "yellowing_virus": "yellowing / virus",
          "mildew_mold": "white coating (mildew or dust)", "mite_damage": "mite stippling"}


def load_plantvillage(size=128):
    x, y, species = [], [], []
    for k, c in enumerate(CLASSES):
        for p in sorted(glob.glob(os.path.join(DATA, c, "*.jpg"))):
            img = cv2.imread(p)
            if img is None:
                continue
            x.append(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))
            y.append(k)
            species.append(re.match(r"[a-z]+", os.path.basename(p)).group(0))
    return np.array(x), np.array(y), np.array(species)


def split(y, test=0.3, seed=0):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for k in np.unique(y):
        idx = rng.permutation(np.where(y == k)[0])
        n = int(len(idx) * test)
        te += list(idx[:n])
        tr += list(idx[n:])
    return np.array(tr), np.array(te)


def plantvillage_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    _, m = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8) * 255
    return m


def foliage_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    b, g, r = [img[..., i].astype(int) for i in range(3)]
    exg = 2 * g - r - b
    m = (h >= 22) & (h <= 88) & (s >= 55) & (v >= 45) & (exg > 12)
    m = m.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def isolate(img, mask):
    out = np.full_like(img, GRAY)
    out[mask > 0] = img[mask > 0]
    return out


def uniform_lbp_table():
    table = np.full(256, 58, np.int32)
    k = 0
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
            table[code] = k
            k += 1
    return table


LBP = uniform_lbp_table()


def lbp_hist(gray, mask):
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, np.int32)
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for i, (dy, dx) in enumerate(offs):
        code |= (g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] >= c).astype(np.int32) << i
    m = mask[1:-1, 1:-1] > 0
    h = np.bincount(LBP[code[m]], minlength=59).astype(np.float32)
    return h / max(h.sum(), 1)


def classical_features(img, mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = mask > 0
    if m.sum() < 20:
        m = np.ones(mask.shape, bool)
    px = hsv[m]
    hh = np.histogram(px[:, 0], 18, (0, 180))[0]
    sh = np.histogram(px[:, 1], 8, (0, 256))[0]
    vh = np.histogram(px[:, 2], 8, (0, 256))[0]
    color = np.concatenate([hh, sh, vh]).astype(np.float32) / len(px)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[m].astype(np.float32)
    moments = np.concatenate([lab.mean(0), lab.std(0)]) / 128
    return np.concatenate([color, moments, lbp_hist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mask.astype(np.uint8))])


def yellow_fraction(img, mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = mask > 0
    h, s = hsv[..., 0][m], hsv[..., 1][m]
    return float(np.mean((h >= 18) & (h <= 29) & (s > 90))) if m.any() else 0.0


def tiles(img, mask, win, stride, min_fill=0.45):
    out = []
    H, W = mask.shape
    for y in range(0, H - win + 1, stride):
        for x in range(0, W - win + 1, stride):
            f = (mask[y:y + win, x:x + win] > 0).mean()
            if f >= min_fill:
                out.append((x, y, f))
    return out


def gray_world(img):
    f = img.astype(np.float32)
    mean = f.reshape(-1, 3).mean(0)
    return np.clip(f * (mean.mean() / mean), 0, 255).astype(np.uint8)


def field_augment(img, mask, rng, size=224):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return img
    i = rng.integers(len(xs))
    w = int(img.shape[0] * rng.uniform(0.4, 0.7))
    x0 = int(np.clip(xs[i] - w // 2, 0, img.shape[1] - w))
    y0 = int(np.clip(ys[i] - w // 2, 0, img.shape[0] - w))
    crop = isolate(img[y0:y0 + w, x0:x0 + w], mask[y0:y0 + w, x0:x0 + w])
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    leaf = cv2.resize(mask[y0:y0 + w, x0:x0 + w], (size, size), interpolation=cv2.INTER_NEAREST) > 0
    cast = np.array([rng.uniform(0.85, 1.0), 1.0, rng.uniform(1.0, 1.2)])
    crop[leaf] = np.clip(255 * ((crop[leaf] * cast / 255) ** rng.uniform(0.7, 1.2)) * rng.uniform(0.85, 1.35), 0, 255)
    if rng.random() < 0.5:
        crop = cv2.GaussianBlur(crop, (0, 0), rng.uniform(0.5, 1.5))
    return crop.astype(np.uint8)
