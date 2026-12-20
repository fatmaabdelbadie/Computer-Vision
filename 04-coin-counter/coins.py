import cv2
import numpy as np

DENOMS = {
    "1 EGP": {"diam_mm": 25.0, "value": 1.00, "metal": "bimetal"},
    "50 pt": {"diam_mm": 23.0, "value": 0.50, "metal": "brass"},
    "25 pt": {"diam_mm": 21.0, "value": 0.25, "metal": "silver"},
    "10 pt": {"diam_mm": 19.0, "value": 0.10, "metal": "brass"},
}
REF_MM = 50.0


def find_reference(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (100, 120, 60), (130, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None
    c = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    side_px = (rect[1][0] + rect[1][1]) / 2
    return side_px / REF_MM, rect


def detect_coins(img, px_per_mm):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)
    rmin = int(0.42 * 17 * px_per_mm)
    rmax = int(0.58 * 27 * px_per_mm)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=int(1.6 * rmin),
                               param1=110, param2=32, minRadius=rmin, maxRadius=rmax)
    return [] if circles is None else np.round(circles.reshape(-1, 3)).astype(int)


def metal_signature(img, x, y, r):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
    d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
    core = d < 0.55 * r
    ring = (d > 0.72 * r) & (d < 0.92 * r)
    s_core = float(np.median(hsv[..., 1][core]))
    s_ring = float(np.median(hsv[..., 1][ring]))
    return s_core, s_ring


def metal_of(s_core, s_ring):
    gold_core, gold_ring = s_core > 70, s_ring > 70
    if gold_ring and not gold_core:
        return "bimetal"
    if gold_core and gold_ring:
        return "brass"
    return "silver"


def classify(diam_mm, metal, use_metal=True):
    best, best_cost = None, 1e9
    for name, d in DENOMS.items():
        cost = abs(diam_mm - d["diam_mm"]) + (0 if d["metal"] == metal or not use_metal else 2.5)
        if cost < best_cost:
            best, best_cost = name, cost
    return best, best_cost


def count(img, use_metal=True):
    px_per_mm, rect = find_reference(img)
    if px_per_mm is None:
        raise RuntimeError("blue reference square not found")
    found = []
    for x, y, r in detect_coins(img, px_per_mm):
        if rect is not None and cv2.pointPolygonTest(cv2.boxPoints(rect), (float(x), float(y)), False) >= 0:
            continue
        diam = 2 * r / px_per_mm
        metal = metal_of(*metal_signature(img, x, y, r))
        name, cost = classify(diam, metal, use_metal)
        found.append(dict(x=int(x), y=int(y), r=int(r), diam_mm=diam, metal=metal, name=name, confident=cost < 1.6))
    return found, px_per_mm, rect


COLORS = {"1 EGP": (0, 215, 255), "50 pt": (0, 140, 255), "25 pt": (230, 230, 230), "10 pt": (60, 200, 120)}


def annotate(img, coins, rect):
    out = img.copy()
    if rect is not None:
        cv2.drawContours(out, [cv2.boxPoints(rect).astype(np.int32)], 0, (255, 0, 255), 3)
        cv2.putText(out, "ref 50mm", (int(rect[0][0]) - 50, int(rect[0][1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    for c in coins:
        col = COLORS[c["name"]] if c["confident"] else (0, 0, 255)
        cv2.circle(out, (c["x"], c["y"]), c["r"], col, 4)
        label = c["name"] if c["confident"] else c["name"] + "?"
        cv2.putText(out, label, (c["x"] - c["r"], c["y"] - c["r"] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(out, label, (c["x"] - c["r"], c["y"] - c["r"] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
    total = sum(DENOMS[c["name"]]["value"] for c in coins)
    tally = {n: sum(c["name"] == n for c in coins) for n in DENOMS}
    y0 = 40
    cv2.rectangle(out, (10, 10), (330, 60 + 32 * len(DENOMS)), (30, 30, 30), -1)
    cv2.putText(out, f"TOTAL  {total:.2f} EGP", (22, y0 + 4), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 230, 255), 2)
    for k, (n, v) in enumerate(tally.items(), 1):
        cv2.putText(out, f"{n:<6} x {v}", (22, y0 + 8 + 32 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS[n], 2)
    return out, total, tally
