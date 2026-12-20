import cv2
import numpy as np


def features(imgs):
    sift = cv2.SIFT_create(nfeatures=4000)
    return [sift.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None) for im in imgs]


def match_pair(f1, f2, ratio=0.75):
    k1, d1 = f1
    k2, d2 = f2
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in pairs if m.distance < ratio * n.distance]
    if len(good) < 12:
        return None, 0, len(good)
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return None, 0, len(good)
    return H, int(mask.sum()), len(good)


def match_graph(feats):
    n = len(feats)
    inl = np.zeros((n, n), int)
    Hs = {}
    for i in range(n):
        for j in range(i + 1, n):
            H, k, _ = match_pair(feats[i], feats[j])
            if H is not None and k >= 20:
                inl[i, j] = inl[j, i] = k
                Hs[(i, j)] = H
                Hs[(j, i)] = np.linalg.inv(H)
    return inl, Hs


def spanning_tree(inl):
    n = len(inl)
    ref = int(np.argmax(inl.sum(1)))
    to_ref = {ref: None}
    edges = []
    while len(to_ref) < n:
        best = None
        for i in to_ref:
            for j in range(n):
                if j not in to_ref and inl[i, j] > 0 and (best is None or inl[i, j] > best[2]):
                    best = (i, j, inl[i, j])
        if best is None:
            break
        to_ref[best[1]] = best[0]
        edges.append(best)
    return ref, to_ref, edges


def homographies_to_ref(ref, parent, Hs):
    out = {ref: np.eye(3)}

    def solve(i):
        if i in out:
            return out[i]
        p = parent[i]
        out[i] = solve(p) @ Hs[(i, p)]
        return out[i]

    for i in parent:
        solve(i)
    return out


def left_to_right(imgs, Hr):
    cx = {}
    for i, H in Hr.items():
        h, w = imgs[i].shape[:2]
        c = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), H)
        cx[i] = c[0, 0, 0]
    return sorted(cx, key=cx.get)


def canvas_bounds(imgs, Hr):
    pts = []
    for i, H in Hr.items():
        h, w = imgs[i].shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        pts.append(cv2.perspectiveTransform(c, H))
    pts = np.concatenate(pts)
    xmin, ymin = np.floor(pts.min((0, 1))).astype(int)
    xmax, ymax = np.ceil(pts.max((0, 1))).astype(int)
    T = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], float)
    return T, (xmax - xmin, ymax - ymin)


def warp_all(imgs, Hr):
    T, (W, H) = canvas_bounds(imgs, Hr)
    warped, masks = {}, {}
    for i, Hi in Hr.items():
        warped[i] = cv2.warpPerspective(imgs[i], T @ Hi, (W, H)).astype(np.float32)
        m = cv2.warpPerspective(np.full(imgs[i].shape[:2], 255, np.uint8), T @ Hi, (W, H))
        masks[i] = cv2.erode(m, np.ones((3, 3), np.uint8))
    return warped, masks


def gain_compensation(warped, masks, ref, parent):
    gains = {ref: 1.0}

    def solve(i):
        if i in gains:
            return gains[i]
        p = parent[i]
        gp = solve(p)
        ov = (masks[i] > 0) & (masks[p] > 0)
        g = gp * float(warped[p][ov].mean() / max(warped[i][ov].mean(), 1e-6)) if ov.sum() > 500 else gp
        gains[i] = g
        return g

    for i in warped:
        solve(i)
    for i in warped:
        warped[i] *= gains[i]
    return gains


def feather(warped, masks):
    acc = 0
    wsum = 1e-6
    for i in warped:
        d = cv2.distanceTransform(masks[i], cv2.DIST_L2, 5)
        acc = acc + warped[i] * d[..., None]
        wsum = wsum + d
    return np.clip(acc / wsum[..., None], 0, 255).astype(np.uint8)


def multiband(warped, masks, levels=5):
    ids = list(warped)
    dists = np.stack([cv2.distanceTransform(masks[i], cv2.DIST_L2, 5) for i in ids])
    winner = np.argmax(dists, 0)
    covered = dists.max(0) > 0
    result = None
    for k, i in enumerate(ids):
        w = ((winner == k) & covered).astype(np.float32)
        gw = [w]
        gi = [warped[i]]
        for _ in range(levels):
            gw.append(cv2.pyrDown(gw[-1]))
            gi.append(cv2.pyrDown(gi[-1]))
        lp = [gi[l] - cv2.pyrUp(gi[l + 1], dstsize=gi[l].shape[1::-1]) for l in range(levels)] + [gi[-1]]
        contrib = [lp[l] * gw[l][..., None] for l in range(levels + 1)]
        result = contrib if result is None else [a + b for a, b in zip(result, contrib)]
    img = result[-1]
    for l in range(levels - 1, -1, -1):
        img = cv2.pyrUp(img, dstsize=result[l].shape[1::-1]) + result[l]
    img[~covered] = 0
    return np.clip(img, 0, 255).astype(np.uint8)


def crop_valid(pano, tol=0.01):
    m = pano.max(2) > 0
    t, b, l, r = 0, m.shape[0] - 1, 0, m.shape[1] - 1
    while t < b and l < r:
        bad = {"t": 1 - m[t, l:r + 1].mean(), "b": 1 - m[b, l:r + 1].mean(),
               "l": 1 - m[t:b + 1, l].mean(), "r": 1 - m[t:b + 1, r].mean()}
        side = max(bad, key=bad.get)
        if bad[side] <= tol:
            break
        if side == "t":
            t += 1
        elif side == "b":
            b -= 1
        elif side == "l":
            l += 1
        else:
            r -= 1
    return pano[t:b + 1, l:r + 1]
