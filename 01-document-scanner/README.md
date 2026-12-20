# Document & ID Scanner

Rectifies an angled photo of a page or ID card into a flat scan. The true page aspect ratio and the camera focal length are recovered from the four corners (Zhang–He), so the output keeps the correct A4 / ID-card shape.

![panel](results/doc_1_panel.jpg)

## Result
- Aspect ratio 1.417 / 1.419 / 1.426 vs A4 1.414 (≤ 0.9 % error)
- Focal length 1327–1375 px vs 1350 px true
- Corners found on 4/4 photos

## Pipeline
1. Canny → largest convex 4-point contour (fallback: Hough lines on a paper mask, k-means by orientation, intersect)
2. Aspect ratio + focal length from the corners → snap to A4 / ID card → `warpPerspective`
3. Shadow removal → adaptive threshold (`bw`), `gray` or `color`
4. Blur check (Laplacian variance) → multi-page PDF

## How to run
```bash
cd 01-document-scanner
pip install -r requirements.txt
python make_samples.py
python main.py --mode bw            # --mode color|gray, --detector hough, --input my_photos/
```

## What I learned
Warping to the edge lengths squashes the page because the far edge is foreshortened; solving the perspective geometry fixes the shape and gives the focal length too.

## Built with
Python · OpenCV · NumPy · Pillow
