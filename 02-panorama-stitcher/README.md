# N-Image Panorama Stitcher

Stitches any number of shuffled overlapping photos into one panorama. The image order is found automatically from a match graph, exposure differences are equalised, and seams are hidden with multi-band blending.

![panorama](results/panorama_multiband.jpg)
![graph](results/match_graph.png)

## Result
- Shuffled order recovered 5/5
- 35–62 RANSAC inliers per link, exposure gains 1.03–1.13 compensated
- 2828×805 px panorama in 2.1 s

## Pipeline
SIFT → ratio test 0.75 → RANSAC homography for every pair → inlier graph → reference = most-connected image → maximum spanning tree → chained homographies → gain compensation → feather / multi-band blending → crop to valid rectangle

## How to run
```bash
cd 02-panorama-stitcher
pip install -r requirements.txt
python make_samples.py
python main.py --blend both         # --input my_photos/
```

## What I learned
Always stitching onto the last image accumulates drift; anchoring to the most-connected image through a spanning tree keeps it small.

## Built with
Python · OpenCV · NumPy · Matplotlib
