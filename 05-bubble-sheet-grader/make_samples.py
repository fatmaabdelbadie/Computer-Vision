import json
import os
import cv2
import numpy as np
import sheet as S

rng = np.random.default_rng(5)
OUT = "samples"
N_STUDENTS = 16


def pen_fill(img, x, y, strength=1.0):
    ax = int(S.R * rng.uniform(0.8, 1.0))
    ay = int(S.R * rng.uniform(0.75, 0.95))
    level = int(255 - 235 * strength)
    cv2.ellipse(img, (x + int(rng.integers(-2, 3)), y + int(rng.integers(-2, 3))), (ax, ay), float(rng.uniform(0, 180)), 0, 360, level, -1)


def fill_sheet(key, ability, sid):
    img = S.blank_sheet()
    for d, ch in enumerate(sid):
        pen_fill(img, *S.id_bubbles()[(d, int(ch))])
    truth = []
    for q in range(S.N_Q):
        u = rng.random()
        if u < 0.03:
            truth.append("blank")
            continue
        ans = key[q] if rng.random() < ability else int(rng.integers(len(S.OPTS)))
        pts = S.question_bubbles()
        if u < 0.06:
            other = (ans + 1 + int(rng.integers(4))) % 5
            pen_fill(img, *pts[(q, ans)])
            pen_fill(img, *pts[(q, other)])
            truth.append("multiple")
            continue
        if u < 0.09:
            wrong = (ans + 1) % 5
            pen_fill(img, *pts[(q, wrong)], strength=0.35)
            truth.append("erasure:" + S.OPTS[ans])
        else:
            truth.append(S.OPTS[ans])
        pen_fill(img, *pts[(q, ans)])
    return img, truth


def photograph(sheet):
    Hc, Wc = 1500, 1150
    bg = np.full((Hc, Wc, 3), (110, 130, 150), np.float32) + rng.normal(0, 10, (Hc, Wc, 3))
    color = cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR).astype(np.float32)
    src = np.float32([[0, 0], [S.W, 0], [S.W, S.H], [0, S.H]])
    dst = np.float32([[60, 50], [Wc - 70, 40], [Wc - 40, Hc - 60], [50, Hc - 45]]) + rng.uniform(-45, 45, (4, 2)).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(color, M, (Wc, Hc), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones((S.H, S.W), np.float32), M, (Wc, Hc))
    img = warped * mask[..., None] + bg * (1 - mask[..., None])
    gx = np.linspace(rng.uniform(0.55, 0.8), 1.0, Wc)[None, :, None]
    gy = np.linspace(1.0, rng.uniform(0.7, 0.95), Hc)[:, None, None]
    img = img * gx * gy * np.array([0.95, 1.0, 1.04])
    img = cv2.GaussianBlur(img, (0, 0), 0.9) + rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    key = [int(k) for k in rng.integers(0, len(S.OPTS), S.N_Q)]
    truth = {"key": "".join(S.OPTS[k] for k in key), "sheets": {}}
    for i in range(N_STUDENTS):
        sid = "23" + "".join(str(int(d)) for d in rng.integers(0, 10, 4))
        img, t = fill_sheet(key, rng.uniform(0.35, 0.95), sid)
        name = f"sheet_{i + 1:02d}.jpg"
        cv2.imwrite(f"{OUT}/{name}", photograph(img), [cv2.IMWRITE_JPEG_QUALITY, 90])
        truth["sheets"][name] = {"id": sid, "answers": t}
    with open(f"{OUT}/answer_key.txt", "w") as f:
        f.write(truth["key"] + "\n")
    json.dump(truth, open(f"{OUT}/truth.json", "w"), indent=1)
    cv2.imwrite(f"{OUT}/blank_template.png", S.blank_sheet())
    print(f"wrote {N_STUDENTS} filled sheets, key = {truth['key']}")
