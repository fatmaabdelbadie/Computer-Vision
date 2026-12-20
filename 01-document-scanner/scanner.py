import cv2
import numpy as np

A4_RATIO = 297 / 210
ID_RATIO = 85.6 / 54.0


def order_corners(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def edge_map(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    v = np.median(blur)
    edges = cv2.Canny(blur, int(max(0, 0.66 * v)), int(min(255, 1.33 * v)))
    return cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)


def contour_corners(edges, min_area):
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:10]:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx) and cv2.contourArea(approx) > min_area:
            return approx.reshape(4, 2).astype(np.float32)
    return None


def intersect(l1, l2):
    r1, t1 = l1
    r2, t2 = l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, [r1, r2])


def extreme_pair(group):
    ref = np.array([np.cos(group[0][1]), np.sin(group[0][1])])
    aligned = []
    for r, t in group:
        n = np.array([np.cos(t), np.sin(t)])
        if n @ ref < 0:
            r, t = -r, t - np.pi
        aligned.append((r, t))
    aligned.sort(key=lambda l: l[0])
    return aligned[0], aligned[-1]


def hough_corners(edges):
    lines = cv2.HoughLines(edges, 1, np.pi / 360, 60)
    if lines is None:
        return None
    lines = lines.reshape(-1, 2)
    if len(lines) < 4:
        return None
    feats = np.float32(np.c_[np.cos(2 * lines[:, 1]), np.sin(2 * lines[:, 1])])
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    _, lab, _ = cv2.kmeans(feats, 2, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    horiz = [l for l, k in zip(lines, lab.ravel()) if k == 0]
    vert = [l for l, k in zip(lines, lab.ravel()) if k == 1]
    if len(horiz) < 2 or len(vert) < 2:
        return None
    pts = [intersect(h, v) for h in extreme_pair(horiz) for v in extreme_pair(vert)]
    if any(p is None for p in pts):
        return None
    return np.array(pts, dtype=np.float32)


def paper_mask(bgr):
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
    th = cv2.threshold(cv2.GaussianBlur(sat, (7, 7), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th)
    if n < 2:
        return th
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(lab == big, 255, 0).astype(np.uint8)


def detect_page(img, work_h=600, force=None):
    scale = work_h / img.shape[0]
    small = cv2.resize(img, (int(img.shape[1] * scale), work_h))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = edge_map(gray)
    min_area = 0.15 * small.shape[0] * small.shape[1]
    quad = None if force == "hough" else contour_corners(edges, min_area)
    method = "contour"
    if quad is None:
        boundary = cv2.Canny(paper_mask(small), 50, 150)
        quad = hough_corners(boundary)
        method = "hough"
    if quad is None:
        h, w = small.shape[:2]
        quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        method = "full-frame"
    return order_corners(quad / scale), method


def snap_ratio(ratio, tol=0.06):
    for name, r in (("A4", A4_RATIO), ("ID-card", ID_RATIO)):
        for target in (r, 1 / r):
            if abs(ratio - target) / target < tol:
                return name, target
    return "free", ratio


def true_aspect(quad, shape):
    c = np.array([shape[1] / 2, shape[0] / 2])
    tl, tr, br, bl = [np.append(p - c, 1.0) for p in quad]
    m1, m2, m3, m4 = tl, tr, bl, br
    k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
    k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1
    if abs(n2[2] * n3[2]) < 1e-9:
        return None, None
    f2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / (n2[2] * n3[2])
    if f2 <= 0:
        return None, None
    w2 = (n2[0] ** 2 + n2[1] ** 2) / f2 + n2[2] ** 2
    h2 = (n3[0] ** 2 + n3[1] ** 2) / f2 + n3[2] ** 2
    return float(np.sqrt(h2 / w2)), float(np.sqrt(f2))


def aspect_known_focal(quad, shape, f):
    c = np.array([shape[1] / 2, shape[0] / 2], np.float32)
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    Hm = cv2.getPerspectiveTransform(unit, (quad - c).astype(np.float32))
    Kinv = np.diag([1 / f, 1 / f, 1.0])
    return float(np.linalg.norm(Kinv @ Hm[:, 1]) / np.linalg.norm(Kinv @ Hm[:, 0]))


def warp_page(img, quad, f_hint=None):
    tl, tr, br, bl = quad
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    ratio, _ = true_aspect(quad, img.shape)
    if ratio is None:
        ratio = aspect_known_focal(quad, img.shape, f_hint or 0.8 * max(img.shape[:2]))
    fmt, r = snap_ratio(ratio)
    h = int(round(w * r))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    H = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_CUBIC), fmt, H


def remove_shadow(plane):
    bg = cv2.medianBlur(cv2.dilate(plane, np.ones((7, 7), np.uint8)), 31)
    diff = 255 - cv2.absdiff(plane, bg)
    return cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)


def enhance(page, mode="bw"):
    if mode == "color":
        planes = [remove_shadow(p) for p in cv2.split(page)]
        return cv2.merge(planes)
    gray = remove_shadow(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY))
    if mode == "gray":
        return gray
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 12)


def sharpness(img):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
