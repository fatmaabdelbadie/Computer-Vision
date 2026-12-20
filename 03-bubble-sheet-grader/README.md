# Bubble-Sheet Exam Grader

Grades photographed multiple-choice sheets and reads the student ID. Double, faint and half-erased marks are flagged for manual review, and an item analysis reports each question's difficulty and discrimination.

![graded](results/graded/sheet_16.jpg)

## Result
- 480/480 answers read correctly over 16 sheets
- 16/16 student IDs correct
- 12 sheets flagged for review

![items](results/item_analysis.png)

## Pipeline
Adaptive threshold → 4 corner markers → homography to template → fill ratio per bubble → rules: filled ≥ 0.5, faint 0.22–0.5, >1 filled = multiple → score → `grades.csv` → facility and discrimination per question

Colours: green correct, red wrong, blue missed answer, orange flagged.

## How to run
```bash
cd 03-bubble-sheet-grader
pip install -r requirements.txt
python make_samples.py
python main.py                      # --input my_scans/ --key my_key.txt
```
Print `samples/blank_template.png` for real exams.

## What I learned
Global Otsu failed on 13/16 sheets under uneven lighting; adaptive thresholding fixed all of them.

## Built with
Python · OpenCV · NumPy · Matplotlib
