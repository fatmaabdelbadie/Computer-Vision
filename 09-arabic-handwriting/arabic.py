import io
import os
import urllib.request
import zipfile
import cv2
import numpy as np

ALPHABET = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
NAMES = ["alif", "baa", "taa", "thaa", "jeem", "haa", "khaa", "dal", "thal", "raa", "zay", "seen", "sheen", "sad",
         "dad", "tah", "zah", "ain", "ghain", "faa", "qaf", "kaf", "lam", "meem", "noon", "heh", "waw", "yaa"]
FAMILIES = ["بتث", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "فق"]
URL = "https://github.com/mloey/Arabic-Handwritten-Characters-Dataset/raw/master/Arabic%20Handwritten%20Characters%20Dataset%20CSV.zip"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
NORMALIZE = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي"})

LEXICON = """مصر القاهرة الجيزة اسوان الاقصر دمياط طنطا المنصورة الفيوم بنها سوهاج قنا الغردقة رشيد النيل الهرم
جامعة هندسة حاسوب صورة كاميرا لون ظل عين شبكة بيانات تعلم خوارزمية مكتبة طالب استاذ محاضرة امتحان درجة قلم
كتاب ورقة نخلة زهرة شمس قمر بحر غزال ثعلب فراشة حديقة مسجد كنيسة سفينة قطار طريق خريطة ضابط ظرف غرفة ثلج
ذهب زيت سكر خبز فول طعمية كشري عصير شاي قهوة بطيخ مانجو برتقال ليمون جمل حصان فيل نمر اسد""".split()


def norm_word(w):
    return "".join(c for c in w.translate(NORMALIZE) if c in ALPHABET)


def lexicon():
    words = sorted({norm_word(w) for w in LEXICON})
    return [w for w in words if len(w) >= 2]


def load_ahcd():
    os.makedirs(DATA, exist_ok=True)
    zpath = os.path.join(DATA, "ahcd_csv.zip")
    if not os.path.exists(zpath):
        urllib.request.urlretrieve(URL, zpath)
    z = zipfile.ZipFile(zpath)
    read = lambda name: np.loadtxt(io.TextIOWrapper(z.open(name)), delimiter=",")
    out = {}
    for split, n in (("train", 13440), ("test", 3360)):
        x = read(f"csv{split.title()}Images {n}x1024.csv").reshape(-1, 32, 32).transpose(0, 2, 1).astype(np.uint8)
        y = read(f"csv{split.title()}Label {n}x1.csv").astype(int) - 1
        out[split] = (x, y)
    return out


def center(glyph, size=32, box=24):
    ys, xs = np.nonzero(glyph > 40)
    if len(xs) == 0:
        return np.zeros((size, size), np.uint8)
    g = glyph[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = box / max(g.shape)
    g = cv2.resize(g, (max(1, round(g.shape[1] * s)), max(1, round(g.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), np.uint8)
    y0, x0 = (size - g.shape[0]) // 2, (size - g.shape[1]) // 2
    out[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g
    return out


def hog(imgs, cell=8, bins=9):
    x = np.asarray(imgs, np.float32)
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    gx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
    gy[:, 1:-1, :] = x[:, 2:, :] - x[:, :-2, :]
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180
    pos = ang / (180 / bins)
    lo = np.floor(pos).astype(int) % bins
    hi = (lo + 1) % bins
    wh = pos - np.floor(pos)
    n, h, w = x.shape
    ch, cw = h // cell, w // cell
    hist = np.zeros((n, ch, cw, bins), np.float32)
    cy = (np.arange(h) // cell)[None, :, None].repeat(n, 0).repeat(w, 2)
    cx = (np.arange(w) // cell)[None, None, :].repeat(n, 0).repeat(h, 1)
    ni = np.arange(n)[:, None, None].repeat(h, 1).repeat(w, 2)
    np.add.at(hist, (ni, cy, cx, lo), mag * (1 - wh))
    np.add.at(hist, (ni, cy, cx, hi), mag * wh)
    blocks = np.concatenate([hist[:, i:ch - 1 + i, j:cw - 1 + j] for i in (0, 1) for j in (0, 1)], -1)
    blocks /= np.linalg.norm(blocks, axis=-1, keepdims=True) + 1e-6
    blocks = np.minimum(blocks, 0.2)
    blocks /= np.linalg.norm(blocks, axis=-1, keepdims=True) + 1e-6
    return blocks.reshape(n, -1)


def cnn_input(imgs):
    return [255 - cv2.copyMakeBorder(i, 4, 4, 4, 4, cv2.BORDER_CONSTANT) for i in imgs]


def compose(word, pool, rng):
    tiles = []
    for c in word:
        cands = pool[ALPHABET.index(c)]
        g = cands[rng.integers(len(cands))]
        ys, xs = np.nonzero(g > 40)
        tiles.append(g[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    h = 70
    gaps = rng.integers(3, 10, len(tiles))
    w = sum(t.shape[1] for t in tiles) + gaps.sum() + 16
    canvas = np.zeros((h, w), np.uint8)
    x = w - 8
    for t, gap in zip(tiles, gaps):
        y = int(np.clip(h // 2 - t.shape[0] // 2 + rng.integers(-4, 5), 0, h - t.shape[0]))
        x -= t.shape[1]
        canvas[y:y + t.shape[0], x:x + t.shape[1]] = np.maximum(canvas[y:y + t.shape[0], x:x + t.shape[1]], t)
        x -= gap
    return canvas


def binarize(img):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, b = cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (b > 0).mean() > 0.5:
        return 255 - b, 255 - g
    return b, g


def segment(binary, gray=None, min_area=4):
    n, lab, st, _ = cv2.connectedComponentsWithStats(binary, 8)
    comps = [(st[i, 0], st[i, 0] + st[i, 2], i) for i in range(1, n) if st[i, 4] >= min_area]
    comps.sort()
    groups = []
    for x0, x1, i in comps:
        if groups and x0 <= groups[-1][1] + 1:
            groups[-1][1] = max(groups[-1][1], x1)
            groups[-1][2].append(i)
        else:
            groups.append([x0, x1, [i]])
    out = []
    for x0, x1, ids in groups[::-1]:
        mask = np.isin(lab, ids).astype(np.uint8) * 255
        if gray is not None:
            mask = np.where(mask > 0, np.maximum(gray, 1), 0).astype(np.uint8)
        ys, xs = np.nonzero(mask)
        crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        out.append((center(crop), (xs.min(), ys.min(), xs.max(), ys.max())))
    return out


def decode(probs, words):
    raw = "".join(ALPHABET[i] for i in probs.argmax(1))
    logp = np.log(probs + 1e-6)
    best, score = raw, -np.inf
    for w in words:
        if len(w) != len(probs):
            continue
        s = sum(logp[i, ALPHABET.index(c)] for i, c in enumerate(w))
        if s > score:
            best, score = w, s
    return raw, best
