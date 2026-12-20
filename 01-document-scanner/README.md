# PocketScan: Document & ID Scanner

Turns an angled phone photo of a page or ID card into a flat, clean scan, like CamScanner. On top of the usual corner detection and warp, it **recovers the true aspect ratio of the page from perspective geometry alone** (the Zhang–He whiteboard method). The scan comes out A4-shaped even when the photo makes it look square, and the method also estimates the phone's focal length for free.

![panel](results/doc_1_panel.jpg)

## Result
Aspect ratio recovered: **1.417 / 1.419 / 1.426** vs true A4 1.414 (≤ 0.9 % error). Focal length estimated at **1327–1375 px** vs 1350 px true. Corners found on 4/4 photos.

## Pipeline
1. Canny edges → largest convex 4-point contour (fallback: Hough lines on a saturation-segmented paper mask, clustered by orientation with k-means and intersected)
2. Perspective-geometry aspect ratio + focal length from the 4 corners. For a degenerate single-axis tilt, it falls back to the focal length learned from the other photos in the batch.
3. Snap to A4 / ID-card format → `warpPerspective`
4. Shadow removal (divide by a dilated + median background) → adaptive threshold (`bw`), `gray` or `color` mode
5. Blur check (Laplacian variance) warns you to retake a shot; all pages go into one multi-page PDF

## How to run
```bash
git clone https://github.com/fatmaabdelbadie/Computer-Vision
cd Computer-Vision/01-document-scanner
pip install -r requirements.txt
python make_samples.py              # renders 4 test photos with a virtual pinhole camera
python main.py --mode bw            # or --mode color / gray, --detector hough, --input my_photos/
```
Outputs: `results/*_panel.jpg`, `results/*_scan.png`, `results/scans.pdf`

## What I learned
A plain warp to the bounding edge lengths squashes the page: foreshortening shrinks the far edge, so the scan comes out the wrong shape. Solving for the vanishing geometry fixed it, and it also gave me the camera's focal length from a single photo. The tilt-only case taught me that some poses are genuinely degenerate, not just hard.

## Built with
Python · OpenCV · NumPy · Pillow (CSE381 Computer Vision, MSA University)
