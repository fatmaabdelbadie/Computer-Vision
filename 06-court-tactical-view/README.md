# Futsal Tactical Board from a Broadcast Frame

Takes one broadcast-style photo of a futsal court and turns it into a **top-down tactical diagram**. It finds the court, matches it to the official 40×20 m template, detects both teams' players automatically by jersey colour, places them in real metres, and shades a **Voronoi "space control" map** showing which team owns which part of the pitch.

![tactical](results/court_2_tactical.jpg)

## Result
Template lines overlap the detected lines **98–100 %** · court-corner error **9.3 cm** · **30/30** players found, mean position error **29 cm** (≈ half a step) · space control e.g. red 47 % / yellow 53 %

## Pipeline
HSV floor + white-line mask → largest region → convex hull → 4-corner polygon → each side refined with `HoughLinesP` + `fitLine` and re-intersected → homography to the court template → line-overlap score as a self-check → jersey-colour blobs → foot point (torso bottom + leg length) → projected to metres → per-pixel nearest-player Voronoi tint

## How to run
```bash
git clone https://github.com/fatmaabdelbadie/Computer-Vision
cd Computer-Vision/06-court-tactical-view
pip install -r requirements.txt
python make_samples.py               # 3 broadcast frames from different camera angles
python main.py                       # or --input my_frames/
```
Outputs: `*_tactical.jpg` (camera view + bird's-eye warp + tactical board) and `*_board.png`.

## What I learned
Detecting the player is the easy part; finding where they stand is the hard part. The homography is only valid on the floor plane, so projecting the centre of the jersey puts players metres away from where they really are. Estimating the foot point first brought the error down to about half a step.

## Built with
Python · OpenCV · NumPy (CSE381 Computer Vision, MSA University)
