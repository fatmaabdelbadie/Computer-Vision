import argparse
import os
import cv2
import numpy as np
from PIL import Image
import ar
from wall_sim import wall_texture, camera_path, render, marker_truth


def print_markers(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for i, ex in ar.EXHIBITS.items():
        m = cv2.aruco.generateImageMarker(ar.DICT, i, 600)
        sheet = np.full((800, 700), 255, np.uint8)
        sheet[50:650, 50:650] = m
        cv2.putText(sheet, f"#{i} {ex['title']}", (50, 720), cv2.FONT_HERSHEY_DUPLEX, 1.1, 0, 2)
        cv2.putText(sheet, "print at 15 cm", (50, 765), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 90, 2)
        cv2.imwrite(f"{out_dir}/marker_{i}.png", sheet)


def run_camera(src, K, dist):
    cap = cv2.VideoCapture(src)
    t = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if K is None:
            K = ar.default_K(frame.shape[1], frame.shape[0])
        corners, ids = ar.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        out = ar.render_ar(frame, ar.poses(corners, ids, K, dist), K, dist, t * 0.05)
        cv2.imshow("AR campus guide (q to quit)", out)
        t += 1
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def run_sim(out_dir, n=120, size=(960, 600)):
    rng = np.random.default_rng(0)
    K = ar.default_K(*size)
    dist = np.zeros(5)
    tex = wall_texture()
    frames, t_err, r_err, seen, total = [], [], [], 0, 0
    for k, (R, t) in enumerate(camera_path(n)):
        img = render(tex, R, t, K, size, rng)
        corners, ids = ar.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        found = ar.poses(corners, ids, K, dist)
        for i in ar.EXHIBITS:
            p = K @ marker_truth(R, t, i)
            if 0 < p[0] / p[2] < size[0] and 0 < p[1] / p[2] < size[1]:
                total += 1
                seen += i in found
        for i, (rvec, tvec, _) in found.items():
            t_err.append(np.linalg.norm(tvec.ravel() - marker_truth(R, t, i)))
            Rm, _ = cv2.Rodrigues(rvec)
            d = Rm.T @ R @ np.diag([1.0, -1.0, -1.0])
            r_err.append(np.degrees(np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1))))
        out = ar.render_ar(img, found, K, dist, k * 0.08)
        if k == n // 2:
            cv2.imwrite(f"{out_dir}/ar_frame.jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if k % 3 == 0:
            frames.append(Image.fromarray(cv2.cvtColor(cv2.resize(out, (448, 280), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)).quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames[0].save(f"{out_dir}/ar_demo.gif", save_all=True, append_images=frames[1:], duration=70, loop=0)
    print(f"frames {n} | marker detection rate {100 * seen / max(1, total):.1f}% ({seen}/{total})")
    print(f"pose error: translation mean {100 * np.mean(t_err):.2f} cm | rotation mean {np.mean(r_err):.2f} deg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", help="webcam index or video path; omit for the simulated walk-through")
    ap.add_argument("--calib", help="npz with K and dist from a calibration run")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print_markers("markers")
    if args.camera is None:
        run_sim(args.out)
        return
    K = dist = None
    if args.calib:
        c = np.load(args.calib)
        K, dist = c["K"], c["dist"]
    run_camera(int(args.camera) if args.camera.isdigit() else args.camera, K, np.zeros(5) if dist is None else dist)


if __name__ == "__main__":
    main()
