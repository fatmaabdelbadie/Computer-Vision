import cv2
import numpy as np

GAMMA = 2.2


def linearize(img8):
    return (img8.astype(np.float32) / 255.0) ** GAMMA


def hat_weight(img8):
    z = img8.astype(np.float32) / 255.0
    w = 1 - np.abs(2 * z - 1) ** 1.5
    return np.clip(w, 1e-4, 1)


def align_mtb(imgs):
    out = list(imgs)
    cv2.createAlignMTB().process(out, out)
    return out


def ghost_mask(imgs, times, ref, stops=0.8):
    def usable(im):
        z = im.astype(np.float32).mean(2) / 255
        return (z > 0.08) & (z < 0.92)

    log_ref = np.log2(linearize(imgs[ref]).mean(2) / times[ref] + 1e-6)
    ok_ref = usable(imgs[ref])
    masks = []
    for i, (im, t) in enumerate(zip(imgs, times)):
        if i == ref:
            masks.append(np.ones(im.shape[:2], np.float32))
            continue
        log_i = np.log2(linearize(im).mean(2) / t + 1e-6)
        ghost = (np.abs(log_i - log_ref) > stops) & ok_ref & usable(im)
        ghost = cv2.morphologyEx(ghost.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        ghost = cv2.dilate(ghost, np.ones((15, 15), np.uint8))
        masks.append(1 - cv2.GaussianBlur(ghost.astype(np.float32), (0, 0), 5))
    return masks


def merge(imgs, times, deghost=True):
    ref = len(imgs) // 2
    gm = ghost_mask(imgs, times, ref) if deghost else [np.ones(imgs[0].shape[:2], np.float32)] * len(imgs)
    num = 0
    den = 1e-8
    for im, t, g in zip(imgs, times, gm):
        w = hat_weight(im) * g[..., None] * t
        num = num + w * linearize(im) / t
        den = den + w
    rad = num / den
    sat_all = np.all([im.max(2) > 250 for im in imgs], 0)
    rad[sat_all] = linearize(imgs[int(np.argmin(times))])[sat_all] / min(times)
    return rad.astype(np.float32), gm


def luminance(rad):
    return 0.0722 * rad[..., 0] + 0.7152 * rad[..., 1] + 0.2126 * rad[..., 2]


def reinhard(rad, key=0.18, white=None):
    Lw = luminance(rad)
    lavg = np.exp(np.mean(np.log(Lw + 1e-6)))
    Lm = key / lavg * Lw
    Lwhite = white or np.percentile(Lm, 99.5)
    Ld = Lm * (1 + Lm / Lwhite ** 2) / (1 + Lm)
    out = rad * (Ld / (Lw + 1e-8))[..., None]
    return np.clip(255 * np.clip(out, 0, 1) ** (1 / GAMMA), 0, 255).astype(np.uint8)


def local_detail(rad, sigma=12, compress=0.35):
    Lw = luminance(rad) + 1e-6
    logL = np.log10(Lw)
    base = cv2.bilateralFilter(logL.astype(np.float32), 9, 0.4, sigma)
    detail = logL - base
    new_log = compress * (base - base.max()) + detail
    Lo = 10 ** new_log
    out = rad / Lw[..., None] * Lo[..., None]
    out /= np.percentile(out, 99.5)
    return np.clip(255 * np.clip(out, 0, 1) ** (1 / GAMMA), 0, 255).astype(np.uint8)


def dynamic_range_stops(rad):
    L = luminance(rad)
    lo, hi = np.percentile(L[L > 0], [0.5, 99.5])
    return float(np.log2(hi / lo))


def well_exposed_fraction(img8):
    g = cv2.cvtColor(img8, cv2.COLOR_BGR2GRAY)
    return float(((g > 15) & (g < 240)).mean())
