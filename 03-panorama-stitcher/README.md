# Giza-to-Campus N-Image Panorama Stitcher

Stitches **any number of shuffled photos** into one panorama: you don't tell it the order. It builds a match graph between all image pairs, picks the best-connected shot as the reference, chains homographies along a maximum spanning tree, equalises exposure between shots, and blends with a **Laplacian-pyramid (multi-band)** blender. The demo scene is a pyramids-to-MSA skyline photographed in 5 overlapping, exposure-varied, slightly tilted shots.

![panorama](results/panorama_multiband.jpg)
![graph](results/match_graph.png)

## Result
Shuffled order recovered correctly (5/5) · 35–62 RANSAC inliers per link · exposure gains 1.03–1.13 compensated · final panorama **2828×805 px** in 2.1 s

## Pipeline
SIFT (4000 kp) → ratio test 0.75 → RANSAC homography for **every pair** → inlier-count graph → reference = highest total inliers → maximum spanning tree → chained homographies to the reference → left-to-right order from the warped centres → gain compensation chained along the tree → feather **and** multi-band blending → iterative largest-valid-rectangle crop

## How to run
```bash
git clone https://github.com/fatmaabdelbadie/Computer-Vision
cd Computer-Vision/03-panorama-stitcher
pip install -r requirements.txt
python make_samples.py                    # 5 shuffled shots + hidden true order
python main.py --blend both               # or --input my_photos/
```

## What I learned
The lab's 2-image version (warp one onto the other) doesn't scale: errors pile up if you always stitch onto the last image. Treating the shots as a graph and anchoring to the most-connected one keeps drift small. Exposure compensation had to be chained too. My first version only corrected images that overlapped the reference, and the seams showed.

## Built with
Python · OpenCV · NumPy · Matplotlib (CSE381 Computer Vision, MSA University)
