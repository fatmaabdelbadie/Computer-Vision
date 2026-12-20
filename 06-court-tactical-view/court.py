import cv2
import numpy as np

L, Wd = 40.0, 20.0
PPM = 20
TEAMS = {"red": ((0, 120, 90), (8, 255, 255), (170, 120, 90), (180, 255, 255)),
         "yellow": ((20, 120, 120), (35, 255, 255), None, None)}
TEAM_BGR = {"red": (40, 40, 220), "yellow": (0, 220, 255)}


def to_px(p):
    return int(round(p[0] * PPM)), int(round(p[1] * PPM))


def court_lines():
    segs = [((0, 0), (L, 0)), ((L, 0), (L, Wd)), ((L, Wd), (0, Wd)), ((0, Wd), (0, 0)), ((L / 2, 0), (L / 2, Wd))]
    arcs = [((L / 2, Wd / 2), 3.0, 0, 360)]
    for x0, s in ((0, 1), (L, -1)):
        segs.append(((x0, Wd / 2 - 1.58), (x0 + s * 6, Wd / 2 - 1.58)))
        segs.append(((x0, Wd / 2 + 1.58), (x0 + s * 6, Wd / 2 + 1.58)))
        arcs.append(((x0, Wd / 2 - 1.58), 6.0, -90 if s > 0 else 180, 0 if s > 0 else 270))
        arcs.append(((x0, Wd / 2 + 1.58), 6.0, 0 if s > 0 else 90, 90 if s > 0 else 180))
    return segs, arcs


def template(margin=2.0, color=(60, 120, 60)):
    W = int((L + 2 * margin) * PPM)
    H = int((Wd + 2 * margin) * PPM)
    img = np.full((H, W, 3), color, np.uint8)
    off = np.array([margin, margin])
    segs, arcs = court_lines()
    for a, b in segs:
        cv2.line(img, to_px(np.add(a, off)), to_px(np.add(b, off)), (255, 255, 255), 2)
    for c, r, a0, a1 in arcs:
        cv2.ellipse(img, to_px(np.add(c, off)), (int(r * PPM), int(r * PPM)), 0, a0, a1, (255, 255, 255), 2)
    return img, off


def line_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 0, 190), (180, 50, 255))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def court_quad(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    floor = cv2.inRange(hsv, (95, 80, 60), (125, 255, 255)) | line_mask(img)
    floor = cv2.morphologyEx(floor, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(floor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    for eps in np.linspace(0.005, 0.08, 40):
        approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return None


def refine_with_lines(quad, lmask):
    lines = cv2.HoughLinesP(lmask, 1, np.pi / 360, 60, minLineLength=60, maxLineGap=15)
    if lines is None:
        return quad
    lines = lines.reshape(-1, 4).astype(np.float32)
    sides = []
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        d = (q - p) / np.linalg.norm(q - p)
        nrm = np.array([-d[1], d[0]])
        pts = []
        for x1, y1, x2, y2 in lines:
            v = np.array([x2 - x1, y2 - y1])
            v /= np.linalg.norm(v)
            if abs(v @ d) < 0.995:
                continue
            if max(abs((np.array([x1, y1]) - p) @ nrm), abs((np.array([x2, y2]) - p) @ nrm)) < 12:
                pts += [[x1, y1], [x2, y2]]
        if len(pts) < 4:
            sides.append(None)
            continue
        vx, vy, x0, y0 = cv2.fitLine(np.float32(pts), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        sides.append((np.array([x0, y0]), np.array([vx, vy])))
    out = quad.copy()
    for i in range(4):
        a, b = sides[(i - 1) % 4], sides[i]
        if a is None or b is None:
            continue
        A = np.array([a[1], -b[1]]).T
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        t = np.linalg.solve(A, b[0] - a[0])
        out[i] = a[0] + t[0] * a[1]
    return out


def order_corners(pts):
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def match_to_template(quad):
    world = np.float32([[0, 0], [L, 0], [L, Wd], [0, Wd]])
    return cv2.getPerspectiveTransform(order_corners(quad), world)


def alignment_score(H_img2w, lmask):
    _, off = template(color=(0, 0, 0))
    tm = np.zeros(lmask.shape, np.uint8)
    segs, _ = court_lines()
    Hinv = np.linalg.inv(H_img2w)
    for a, b in segs:
        pts = cv2.perspectiveTransform(np.float32([[a, b]]).reshape(-1, 1, 2), Hinv).reshape(-1, 2)
        cv2.line(tm, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)), 255, 3)
    hit = cv2.dilate(lmask, np.ones((5, 5), np.uint8))
    return float((hit[tm > 0] > 0).mean())


def detect_players(img, court_poly):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    inside = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(inside, [cv2.convexHull(court_poly.astype(np.int32))], 255)
    inside = cv2.dilate(inside, np.ones((41, 41), np.uint8))
    players = []
    for team, (lo1, hi1, lo2, hi2) in TEAMS.items():
        m = cv2.inRange(hsv, lo1, hi1)
        if lo2 is not None:
            m |= cv2.inRange(hsv, lo2, hi2)
        m = cv2.morphologyEx(m & inside, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if a < 60 or h < 1.1 * w:
                continue
            players.append((team, (x + w / 2, y + h + 1.5 * h)))
    return players


def tactical_board(world_pts, scale=PPM):
    board, off = template()
    H, W = board.shape[:2]
    if world_pts:
        yy, xx = np.mgrid[0:H, 0:W]
        wx, wy = xx / scale - off[0], yy / scale - off[1]
        best = np.full((H, W), 1e9)
        owner = np.zeros((H, W), int)
        teams = sorted({t for t, _ in world_pts})
        for t, (px, py) in world_pts:
            d = (wx - px) ** 2 + (wy - py) ** 2
            upd = d < best
            best[upd] = d[upd]
            owner[upd] = teams.index(t)
        tint = np.zeros_like(board)
        for k, t in enumerate(teams):
            tint[owner == k] = TEAM_BGR[t]
        inside = (wx >= 0) & (wx <= L) & (wy >= 0) & (wy <= Wd)
        board[inside] = (0.72 * board[inside] + 0.28 * tint[inside]).astype(np.uint8)
        share = {t: float(((owner == k) & inside).sum() / inside.sum()) for k, t in enumerate(teams)}
    else:
        share = {}
    segs, arcs = court_lines()
    for a, b in segs:
        cv2.line(board, to_px(np.add(a, off)), to_px(np.add(b, off)), (255, 255, 255), 2)
    for t, p in world_pts:
        c = to_px(np.add(p, off))
        cv2.circle(board, c, 9, TEAM_BGR[t], -1)
        cv2.circle(board, c, 9, (0, 0, 0), 2)
    return board, share
