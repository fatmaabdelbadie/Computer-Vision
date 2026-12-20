import cv2
import numpy as np

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
MARKER_M = 0.15

EXHIBITS = {
    0: {"title": "Great Pyramid", "lines": ["Giza, c. 2560 BC", "146 m original height", "2.3 M stone blocks"], "shape": "pyramid", "color": (0, 200, 255)},
    1: {"title": "Engineering Bldg", "lines": ["CSE labs - 2nd floor", "CV lab: room 214", "open 9:00-17:00"], "shape": "cube", "color": (255, 160, 0)},
    2: {"title": "Rosetta Stone", "lines": ["196 BC decree", "3 scripts", "key to hieroglyphs"], "shape": "obelisk", "color": (120, 220, 120)},
    3: {"title": "Library", "lines": ["120k volumes", "quiet zone", "open till 21:00"], "shape": "axes", "color": (200, 120, 255)},
}


def default_K(w, h, fov_deg=62):
    f = (w / 2) / np.tan(np.radians(fov_deg / 2))
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)


def marker_object_points(s=MARKER_M):
    return np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0], [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0]], np.float32)


def detect(gray):
    det = cv2.aruco.ArucoDetector(DICT, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    return corners, ids


def poses(corners, ids, K, dist):
    out = {}
    if ids is None:
        return out
    obj = marker_object_points()
    for c, i in zip(corners, ids.ravel()):
        if int(i) not in EXHIBITS:
            continue
        ok, rvec, tvec = cv2.solvePnP(obj, c.reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            out[int(i)] = (rvec, tvec, c.reshape(4, 2))
    return out


def shape_geometry(kind, s=MARKER_M, t=0.0):
    a = s / 2
    if kind == "pyramid":
        base = [[-a, -a, 0], [a, -a, 0], [a, a, 0], [-a, a, 0]]
        pts = np.array(base + [[0, 0, 1.1 * s]], np.float32)
        faces = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [0, 1, 2, 3]]
    elif kind == "cube":
        c, sn = np.cos(t), np.sin(t)
        R = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
        b = np.array([[-a, -a, 0], [a, -a, 0], [a, a, 0], [-a, a, 0]]) * 0.7
        pts = np.vstack([b, b + [0, 0, 0.7 * s]]) @ R.T
        pts = pts.astype(np.float32)
        faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    elif kind == "obelisk":
        w = a * 0.35
        b = [[-w, -w, 0], [w, -w, 0], [w, w, 0], [-w, w, 0]]
        tp = [[-w * 0.6, -w * 0.6, 1.5 * s], [w * 0.6, -w * 0.6, 1.5 * s], [w * 0.6, w * 0.6, 1.5 * s], [-w * 0.6, w * 0.6, 1.5 * s]]
        pts = np.array(b + tp + [[0, 0, 1.75 * s]], np.float32)
        faces = [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8]]
    else:
        return None, None
    return pts, faces


def draw_shape(img, kind, rvec, tvec, K, dist, color, t=0.0):
    if kind == "axes":
        cv2.drawFrameAxes(img, K, dist, rvec, tvec, MARKER_M * 0.9, 4)
        return
    pts, faces = shape_geometry(kind, t=t)
    R, _ = cv2.Rodrigues(rvec)
    cam = (R @ pts.T + tvec).T
    proj, _ = cv2.projectPoints(pts, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2).astype(np.int32)
    order = sorted(range(len(faces)), key=lambda f: -np.mean(cam[faces[f], 2]))
    light = np.array([0.3, -0.5, -0.8])
    light /= np.linalg.norm(light)
    layer = img.copy()
    for f in order:
        idx = faces[f]
        p = cam[idx]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        n /= np.linalg.norm(n) + 1e-9
        shade = 0.45 + 0.55 * abs(n @ light)
        cv2.fillConvexPoly(layer, proj[idx], tuple(int(c * shade) for c in color))
        cv2.polylines(layer, [proj[idx]], True, (30, 30, 30), 2)
    cv2.addWeighted(layer, 0.88, img, 0.12, 0, img)


def info_card(ex, w=420, h=230):
    card = np.full((h, w, 3), 250, np.uint8)
    cv2.rectangle(card, (0, 0), (w, 62), ex["color"], -1)
    cv2.putText(card, ex["title"], (16, 44), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2)
    for k, line in enumerate(ex["lines"]):
        cv2.putText(card, line, (18, 110 + k * 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (40, 40, 40), 2)
    cv2.rectangle(card, (0, 0), (w - 1, h - 1), (40, 40, 40), 3)
    return card


def draw_card(img, ex, rvec, tvec, K, dist):
    card = info_card(ex)
    s = MARKER_M
    cw, ch = 1.9 * s, 1.9 * s * card.shape[0] / card.shape[1]
    x0 = s * 0.75
    world = np.float32([[x0, ch / 2, 0], [x0 + cw, ch / 2, 0], [x0 + cw, -ch / 2, 0], [x0, -ch / 2, 0]])
    proj, _ = cv2.projectPoints(world, rvec, tvec, K, dist)
    proj = proj.reshape(4, 2).astype(np.float32)
    src = np.float32([[0, 0], [card.shape[1], 0], [card.shape[1], card.shape[0]], [0, card.shape[0]]])
    H = cv2.getPerspectiveTransform(src, proj)
    warped = cv2.warpPerspective(card, H, (img.shape[1], img.shape[0]))
    mask = cv2.warpPerspective(np.full(card.shape[:2], 255, np.uint8), H, (img.shape[1], img.shape[0]))
    img[mask > 0] = (0.1 * img[mask > 0] + 0.9 * warped[mask > 0]).astype(np.uint8)


def render_ar(frame, found, K, dist, t=0.0):
    out = frame.copy()
    for i, (rvec, tvec, c) in sorted(found.items(), key=lambda kv: -kv[1][1][2, 0]):
        ex = EXHIBITS.get(i)
        if ex is None:
            continue
        cv2.polylines(out, [c.astype(np.int32)], True, ex["color"], 2)
        draw_card(out, ex, rvec, tvec, K, dist)
        draw_shape(out, ex["shape"], rvec, tvec, K, dist, ex["color"], t)
        d = float(np.linalg.norm(tvec))
        org = tuple(c.min(0).astype(int) + np.array([0, -10]))
        cv2.putText(out, f"#{i}  {d:.2f} m", org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(out, f"#{i}  {d:.2f} m", org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.rectangle(out, (0, 0), (330, 36), (20, 20, 20), -1)
    cv2.putText(out, f"AR guide | exhibits in view: {len(found)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out
