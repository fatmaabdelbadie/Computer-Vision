import os
import urllib.request
import cv2
import numpy as np

URL = "https://zenodo.org/api/records/10519652/files/pneumoniamnist_128.npz/content"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def load():
    path = os.path.join(DATA, "pneumoniamnist_128.npz")
    if not os.path.exists(path):
        os.makedirs(DATA, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    d = np.load(path)
    return {s: (d[f"{s}_images"], d[f"{s}_labels"].ravel().astype(int)) for s in ("train", "val", "test")}


def enhance(imgs):
    return np.array([CLAHE.apply(i) for i in imgs])


def classical_features(imgs):
    out = []
    for i in imgs:
        g = cv2.resize(i, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        hist = np.histogram(g, 32, (0, 256))[0] / g.size
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        mag, ang = np.hypot(gx, gy), np.arctan2(gy, gx) % np.pi
        cells = []
        for y in range(0, 64, 16):
            for x in range(0, 64, 16):
                m, a = mag[y:y + 16, x:x + 16].ravel(), ang[y:y + 16, x:x + 16].ravel()
                h = np.bincount((a / np.pi * 8).astype(int).clip(0, 7), m, 8)
                cells.append(h / (np.linalg.norm(h) + 1e-6))
                cells.append([g[y:y + 16, x:x + 16].mean() / 255, g[y:y + 16, x:x + 16].std() / 255])
        out.append(np.concatenate([hist] + [np.ravel(c) for c in cells]))
    return np.array(out)


def phone_capture(img, rng, strength=1.0):
    h, w = img.shape
    s = 0.06 * strength
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = (src + rng.uniform(-s, s, (4, 2)) * [w, h]).astype(np.float32)
    g = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[0:h, 0:w]
    gx, gy = rng.uniform(0, w), rng.uniform(0, h)
    glare = 60 * strength * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * (0.25 * w) ** 2))
    moire = 6 * strength * np.sin(2 * np.pi * (xx * 0.21 + yy * 0.17))
    g = g.astype(np.float32) * rng.uniform(0.8, 1.05) + glare + moire
    g = cv2.GaussianBlur(np.clip(g, 0, 255).astype(np.uint8), (0, 0), 0.6 + 0.8 * strength)
    g = g + rng.normal(0, 4 * strength, g.shape)
    ok, enc = cv2.imencode(".jpg", np.clip(g, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(70 - 30 * strength)])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)


def roc(y, score):
    order = np.argsort(-score)
    ys = y[order]
    tpr = np.concatenate([[0], np.cumsum(ys) / ys.sum()])
    fpr = np.concatenate([[0], np.cumsum(1 - ys) / (1 - ys).sum()])
    return fpr, tpr, np.trapezoid(tpr, fpr)


def threshold_for_sensitivity(y, score, target):
    pos = np.sort(score[y == 1])
    return pos[int(np.floor((1 - target) * len(pos)))]


def report(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {"acc": (tp + tn) / len(y), "sens": tp / max(tp + fn, 1), "spec": tn / max(tn + fp, 1),
            "prec": tp / max(tp + fp, 1), "cm": np.array([[tn, fp], [fn, tp]])}
