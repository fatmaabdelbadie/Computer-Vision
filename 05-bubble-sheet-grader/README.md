# Bubble-Sheet Exam Grader with Item Analysis

Grades photographed multiple-choice sheets and reads each student ID from bubbles. It doesn't stop at a score: it **flags double marks, faint marks and half-erased answers for manual review** instead of silently mis-grading them, and produces a teacher-facing **item analysis** (question difficulty and discrimination index) that shows which questions were too hard, too easy or misleading.

![graded](results/graded/sheet_16.jpg)

## Result
16 sheets photographed at an angle under uneven lighting: **100 %** of 480 answers read correctly, **16/16** student IDs correct, 12 sheets routed to review for double marks or erasures.

![items](results/item_analysis.png)

## Pipeline
Adaptive threshold → 4 solid corner markers (square, solid contours) → homography to the template → background-normalised ink map → fill ratio inside each bubble → decision rules: filled ≥ 0.5, faint 0.22–0.5, more than one filled = `multiple` → score → `grades.csv` → facility p and discrimination D (top vs bottom 27 %)

Colour key on graded sheets: green = correct, red = wrong, blue = right answer missed, orange = flagged.

## How to run
```bash
git clone https://github.com/fatmaabdelbadie/Computer-Vision
cd Computer-Vision/05-bubble-sheet-grader
pip install -r requirements.txt
python make_samples.py               # blank template + 16 filled, photographed sheets
python main.py                       # or --input my_scans/ --key my_key.txt
```
Print `samples/blank_template.png` to use it on real exams.

## What I learned
Global Otsu thresholding failed on 13 of 16 sheets because one side of the photo was much darker. A local (adaptive) threshold fixed it straight away. Designing what to do with ambiguous marks mattered as much as detecting them: a grader that is silently wrong is worse than one that asks for help.

## Built with
Python · OpenCV · NumPy · Matplotlib (CSE381 Computer Vision, MSA University)
