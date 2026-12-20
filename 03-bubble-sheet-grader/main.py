import argparse
import csv
import glob
import json
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sheet as S


def annotate(flat, answers, flags, key):
    vis = cv2.cvtColor(flat, cv2.COLOR_GRAY2BGR)
    pts = S.question_bubbles()
    for q in range(S.N_Q):
        k = key[q]
        if q in flags:
            for o in range(len(S.OPTS)):
                cv2.circle(vis, pts[(q, o)], S.R + 4, (0, 140, 255), 2)
            cv2.putText(vis, flags[q], (pts[(q, 4)][0] + 26, pts[(q, 4)][1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2)
        a = answers[q]
        if a is None:
            cv2.circle(vis, pts[(q, k)], S.R + 4, (255, 120, 0), 3)
        elif a == k:
            cv2.circle(vis, pts[(q, a)], S.R + 4, (0, 180, 0), 3)
        else:
            cv2.circle(vis, pts[(q, a)], S.R + 4, (0, 0, 230), 3)
            cv2.circle(vis, pts[(q, k)], S.R + 4, (255, 120, 0), 3)
    return vis


def item_analysis(score_rows, key, out_png):
    A = np.array([[1 if a == k else 0 for a, k in zip(r["answers"], key)] for r in score_rows])
    totals = A.sum(1)
    order = np.argsort(totals)
    n = max(1, int(round(0.27 * len(A))))
    low, high = A[order[:n]], A[order[-n:]]
    facility = A.mean(0)
    discrimination = high.mean(0) - low.mean(0)
    fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    qs = np.arange(1, len(key) + 1)
    ax[0].bar(qs, facility, color=["#c0392b" if f < 0.3 else "#27ae60" if f > 0.85 else "#2e86c1" for f in facility])
    ax[0].set_ylabel("facility (p)")
    ax[0].set_title("Item analysis: red = too hard, green = too easy")
    ax[1].bar(qs, discrimination, color=["#c0392b" if d < 0.2 else "#2e86c1" for d in discrimination])
    ax[1].axhline(0.2, ls="--", c="k", lw=1)
    ax[1].set_ylabel("discrimination (D)")
    ax[1].set_xlabel("question")
    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    return facility, discrimination


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="samples")
    ap.add_argument("--key", default="samples/answer_key.txt")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(f"{args.out}/graded", exist_ok=True)

    key = [S.OPTS.index(c) for c in open(args.key).read().strip()]
    truth_path = os.path.join(args.input, "truth.json")
    truth = json.load(open(truth_path))["sheets"] if os.path.exists(truth_path) else {}

    rows, review = [], []
    read_ok = read_total = id_ok = 0
    for p in sorted(glob.glob(os.path.join(args.input, "sheet_*.jpg"))):
        name = os.path.basename(p)
        flat = S.rectify(cv2.imread(p))
        if flat is None:
            print(f"{name}: markers not found -> manual review")
            review.append((name, "markers"))
            continue
        sid, answers, flags, _ = S.read_sheet(flat)
        score = sum(a == k for a, k in zip(answers, key))
        rows.append(dict(file=name, id=sid, score=score, answers=answers, flags=flags))
        cv2.imwrite(f"{args.out}/graded/{name}", annotate(flat, answers, flags, key))
        if flags:
            review.append((name, ", ".join(f"Q{q + 1}:{f}" for q, f in flags.items())))
        if name in truth:
            t = truth[name]
            id_ok += sid == t["id"]
            for q, ta in enumerate(t["answers"]):
                read_total += 1
                if ta in ("multiple",):
                    read_ok += flags.get(q) == "multiple"
                elif ta == "blank":
                    read_ok += answers[q] is None
                elif ta.startswith("erasure:"):
                    read_ok += answers[q] == S.OPTS.index(ta[-1])
                else:
                    read_ok += answers[q] == S.OPTS.index(ta) and q not in flags

    with open(f"{args.out}/grades.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "student_id", "score", "out_of", "percent", "flags"])
        for r in rows:
            w.writerow([r["file"], r["id"], r["score"], S.N_Q, round(100 * r["score"] / S.N_Q, 1),
                        "; ".join(f"Q{q + 1}:{v}" for q, v in r["flags"].items())])

    facility, disc = item_analysis(rows, key, f"{args.out}/item_analysis.png")
    print(f"{'file':<14}{'ID':<9}{'score':>7}  flags")
    for r in rows:
        print(f"{r['file']:<14}{r['id']:<9}{r['score']:>4}/{S.N_Q}  {len(r['flags']) or ''}")
    print(f"\nclass mean {np.mean([r['score'] for r in rows]):.1f}/{S.N_Q}")
    print("hardest questions :", ", ".join(f"Q{q + 1} (p={facility[q]:.2f})" for q in np.argsort(facility)[:3]))
    print("weak discriminators:", ", ".join(f"Q{q + 1}" for q in np.where(disc < 0.2)[0]) or "none")
    print(f"sheets sent to manual review: {len(review)}")
    if read_total:
        print(f"bubble-reading accuracy vs ground truth: {100 * read_ok / read_total:.2f}%  |  student-ID accuracy: {id_ok}/{len(rows)}")


if __name__ == "__main__":
    main()
