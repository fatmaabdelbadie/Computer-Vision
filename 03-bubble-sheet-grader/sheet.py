import cv2
import numpy as np

W, H = 1000, 1400
MARK = 60
R = 15
N_Q = 30
OPTS = "ABCDE"
ID_DIGITS = 6


def marker_centers():
    m = 40 + MARK // 2
    return np.float32([[m, m], [W - m, m], [W - m, H - m], [m, H - m]])


def id_bubbles():
    pts = {}
    for d in range(ID_DIGITS):
        for v in range(10):
            pts[(d, v)] = (620 + d * 52, 200 + v * 38)
    return pts


def question_bubbles():
    pts = {}
    for q in range(N_Q):
        col, row = divmod(q, 15)
        x0 = 150 + col * 430
        y0 = 650 + row * 46
        for k in range(len(OPTS)):
            pts[(q, k)] = (x0 + k * 56, y0)
    return pts


def blank_sheet():
    img = np.full((H, W), 255, np.uint8)
    for cx, cy in marker_centers().astype(int):
        cv2.rectangle(img, (cx - MARK // 2, cy - MARK // 2), (cx + MARK // 2, cy + MARK // 2), 0, -1)
    cv2.putText(img, "CSE381 QUIZ - ANSWER SHEET", (140, 150), cv2.FONT_HERSHEY_DUPLEX, 1.0, 0, 2)
    cv2.putText(img, "Fill bubbles completely", (140, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 80, 1)
    cv2.putText(img, "STUDENT ID", (620, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
    for (d, v), (x, y) in id_bubbles().items():
        cv2.circle(img, (x, y), R, 0, 2)
        cv2.putText(img, str(v), (x - 6, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 140, 1)
    for (q, k), (x, y) in question_bubbles().items():
        cv2.circle(img, (x, y), R, 0, 2)
        cv2.putText(img, OPTS[k], (x - 7, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 140, 1)
        if k == 0:
            cv2.putText(img, f"{q + 1:>2}", (x - 70, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
    return img


def find_markers(gray):
    th = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 201, 25)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    img_area = gray.shape[0] * gray.shape[1]
    for c in cnts:
        a = cv2.contourArea(c)
        if a < img_area * 0.0004 or a > img_area * 0.02:
            continue
        approx = cv2.approxPolyDP(c, 0.06 * cv2.arcLength(c, True), True)
        x, y, w, h = cv2.boundingRect(approx)
        solidity = a / (w * h)
        if len(approx) == 4 and 0.6 < w / h < 1.6 and solidity > 0.75:
            M = cv2.moments(c)
            cands.append((a, M["m10"] / M["m00"], M["m01"] / M["m00"]))
    if len(cands) < 4:
        return None
    pts = np.float32([[x, y] for _, x, y in sorted(cands, reverse=True)[:8]])
    h, w = gray.shape
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return np.float32([pts[np.argmin(np.linalg.norm(pts - c, axis=1))] for c in corners])


def rectify(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    m = find_markers(gray)
    if m is None:
        return None
    Hm = cv2.getPerspectiveTransform(m, marker_centers())
    return cv2.warpPerspective(gray, Hm, (W, H))


def fill_ratios(flat, centers):
    norm = cv2.divide(flat, cv2.medianBlur(cv2.dilate(flat, np.ones((9, 9), np.uint8)), 41), scale=255)
    ink = (norm < 150).astype(np.float32)
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    disk = (xx ** 2 + yy ** 2) <= (0.7 * R) ** 2
    out = {}
    for key, (x, y) in centers.items():
        patch = ink[y - R:y + R + 1, x - R:x + R + 1]
        out[key] = float(patch[disk].mean())
    return out


def decide(ratios, n_opts, fill_th=0.5, faint_th=0.22):
    marked = [k for k in range(n_opts) if ratios[k] >= fill_th]
    faint = [k for k in range(n_opts) if faint_th <= ratios[k] < fill_th]
    if len(marked) == 1 and not faint:
        return marked[0], None
    if len(marked) > 1:
        return None, "multiple"
    if len(marked) == 1 and faint:
        return marked[0], "erasure?"
    if faint:
        return None, "faint"
    return None, "blank"


def read_sheet(flat):
    qr = fill_ratios(flat, question_bubbles())
    ir = fill_ratios(flat, id_bubbles())
    answers, flags = [], {}
    for q in range(N_Q):
        a, f = decide([qr[(q, k)] for k in range(len(OPTS))], len(OPTS))
        answers.append(a)
        if f and f != "blank":
            flags[q] = f
    sid = ""
    for d in range(ID_DIGITS):
        v, f = decide([ir[(d, k)] for k in range(10)], 10)
        sid += "?" if v is None else str(v)
    return sid, answers, flags, qr
