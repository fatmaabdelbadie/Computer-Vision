import argparse
import glob
import json
import os
import cv2
import numpy as np
import court as C


def project(H, pts):
    if not len(pts):
        return []
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="samples")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    truth_path = os.path.join(args.input, "truth.json")
    truth = json.load(open(truth_path)) if os.path.exists(truth_path) else {}

    errs_c, errs_p = [], []
    for p in sorted(glob.glob(os.path.join(args.input, "*.jpg"))):
        name = os.path.basename(p)
        img = cv2.imread(p)
        lmask = C.line_mask(img)
        quad = C.court_quad(img)
        quad = C.refine_with_lines(quad, lmask)
        H = C.match_to_template(quad)
        score = C.alignment_score(H, lmask)

        players = C.detect_players(img, quad)
        world = project(H, [f for _, f in players])
        wp = [(t, tuple(map(float, w))) for (t, _), w in zip(players, world)
              if -1 <= w[0] <= C.L + 1 and -1 <= w[1] <= C.Wd + 1]
        board, share = C.tactical_board(wp)

        vis = img.copy()
        Hinv = np.linalg.inv(H)
        segs, _ = C.court_lines()
        for a, b in segs:
            q = project(Hinv, [a, b]).astype(int)
            cv2.line(vis, tuple(q[0]), tuple(q[1]), (255, 0, 255), 2)
        for t, f in players:
            cv2.circle(vis, (int(f[0]), int(f[1])), 6, (0, 255, 0), -1)
        top = cv2.warpPerspective(img, np.array([[C.PPM, 0, 2 * C.PPM], [0, C.PPM, 2 * C.PPM], [0, 0, 1]]) @ H,
                                  (board.shape[1], board.shape[0]))
        bh = board.shape[0] * vis.shape[1] // board.shape[1]
        stack = np.vstack([vis, np.hstack([cv2.resize(top, (vis.shape[1] // 2, bh // 2)), cv2.resize(board, (vis.shape[1] - vis.shape[1] // 2, bh // 2))])])
        cv2.imwrite(f"{args.out}/{name.replace('.jpg', '_tactical.jpg')}", stack)
        cv2.imwrite(f"{args.out}/{name.replace('.jpg', '_board.png')}", board)

        line = f"{name:<12} line-overlap {score * 100:5.1f}% | players {len(wp):>2} | space control " + \
               " ".join(f"{t} {v * 100:.0f}%" for t, v in share.items())
        if name in truth:
            gt_c = np.float32(truth[name]["corners_img"])
            ec = np.linalg.norm(project(H, gt_c) - np.float32([[0, 0], [C.L, 0], [C.L, C.Wd], [0, C.Wd]]), axis=1)
            errs_c += list(ec)
            gtp = [(t, np.array(q)) for t, q in truth[name]["players"]]
            for t, q in wp:
                cand = [np.linalg.norm(np.array(q) - g) for tt, g in gtp if tt == t]
                if cand:
                    errs_p.append(min(cand))
            line += f" | corner err {ec.mean():.2f} m"
        print(line)
    if errs_c:
        print(f"\nmean court-corner error : {np.mean(errs_c) * 100:.1f} cm")
        print(f"mean player position err: {np.mean(errs_p) * 100:.1f} cm over {len(errs_p)} players")


if __name__ == "__main__":
    main()
