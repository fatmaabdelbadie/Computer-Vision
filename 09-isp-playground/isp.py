import cv2
import numpy as np

STAGES = ["raw mosaic", "black level", "lens shading", "demosaic", "denoise", "white balance", "color matrix", "gamma + tone", "sharpen"]

CCM = np.array([[1.60, -0.45, -0.15],
                [-0.25, 1.45, -0.20],
                [-0.05, -0.55, 1.60]], np.float32)


def bayer_masks(h, w):
    r = np.zeros((h, w), bool)
    g = np.zeros((h, w), bool)
    b = np.zeros((h, w), bool)
    r[0::2, 0::2] = True
    g[0::2, 1::2] = True
    g[1::2, 0::2] = True
    b[1::2, 1::2] = True
    return r, g, b


def black_level(raw, black=256, white=4095):
    return np.clip((raw.astype(np.float32) - black) / (white - black), 0, 1)


def vignette_map(h, w, strength=0.45):
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    return 1 - strength * r2 / 2


def lens_shading(x, strength=0.45):
    return x / vignette_map(*x.shape, strength)


def demosaic_bilinear(x):
    h, w = x.shape
    r, g, b = bayer_masks(h, w)
    k_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
    k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4
    out = np.zeros((h, w, 3), np.float32)
    for c, (m, k) in enumerate(((b, k_rb), (g, k_g), (r, k_rb))):
        out[..., c] = cv2.filter2D(x * m, -1, k, borderType=cv2.BORDER_REFLECT)
    return out


def demosaic_malvar(x):
    v = np.clip(x * 65535, 0, 65535).astype(np.uint16)
    return cv2.cvtColor(v, cv2.COLOR_BayerBG2BGR_EA).astype(np.float32) / 65535


def denoise(rgb, strength=0.02):
    if strength <= 0:
        return rgb
    return cv2.bilateralFilter(rgb.astype(np.float32), 5, strength, 3)


def gray_world(img):
    means = img.reshape(-1, 3).mean(0)
    gains = means[1] / np.maximum(means, 1e-6)
    return img * gains, gains


def white_patch(img, pct=99):
    tops = np.percentile(img.reshape(-1, 3), pct, axis=0)
    gains = tops[1] / np.maximum(tops, 1e-6)
    return img * gains, gains


def color_matrix(img):
    rgb = img[..., ::-1].reshape(-1, 3) @ CCM.T
    return np.clip(rgb.reshape(img.shape)[..., ::-1], 0, None)


def srgb_gamma(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def tone(x, exposure=1.0):
    x = x * exposure
    return x / (1 + 0.15 * x)


def sharpen(img8, amount=0.6):
    blur = cv2.GaussianBlur(img8, (0, 0), 1.2)
    return cv2.addWeighted(img8, 1 + amount, blur, -amount, 0)


def to8(x):
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def run(raw, demosaic="bilinear", wb="gray-world", exposure=1.0, shading=0.45, nr=0.02):
    st = {}
    st["raw mosaic"] = raw.astype(np.float32) / 4095
    x = black_level(raw)
    st["black level"] = x
    x = lens_shading(x, shading)
    st["lens shading"] = x
    rgb = demosaic_bilinear(x) if demosaic == "bilinear" else demosaic_malvar(x)
    st["demosaic"] = rgb
    rgb = denoise(rgb, nr)
    st["denoise"] = rgb
    if wb == "gray-world":
        rgb, gains = gray_world(rgb)
    elif wb == "white-patch":
        rgb, gains = white_patch(rgb)
    else:
        gains = np.ones(3)
    st["white balance"] = rgb
    rgb = color_matrix(rgb)
    st["color matrix"] = rgb
    out = srgb_gamma(tone(rgb, exposure))
    st["gamma + tone"] = out
    st["sharpen"] = sharpen(to8(out)).astype(np.float32) / 255
    return st, gains


def visual(name, img):
    if img.ndim == 2:
        h, w = img.shape
        r, g, b = bayer_masks(h, w)
        v = np.zeros((h, w, 3), np.float32)
        v[..., 2][r] = img[r]
        v[..., 1][g] = img[g]
        v[..., 0][b] = img[b]
        return to8(srgb_gamma(v * 2))
    if name in ("gamma + tone", "sharpen"):
        return to8(img)
    return to8(srgb_gamma(img))


def psnr(a, b, mask=None):
    e = (a.astype(np.float32) - b.astype(np.float32)) ** 2
    mse = e[mask].mean() if mask is not None else e.mean()
    return 10 * np.log10(255 ** 2 / max(mse, 1e-9))


def neutral_angle(img, patches):
    errs = []
    for x, y, w, h in patches:
        v = img[y + 10:y + h - 10, x + 10:x + w - 10].reshape(-1, 3).mean(0).astype(np.float64)
        errs.append(np.degrees(np.arccos(np.clip(v.sum() / (np.linalg.norm(v) * np.sqrt(3)), -1, 1))))
    return float(np.mean(errs))
