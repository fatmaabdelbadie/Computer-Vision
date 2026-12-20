# Ring-Road Lane-Departure Warning

A classical, fully explainable lane detector for dashcam footage: every decision is a threshold or a line fit that a regulator could audit. It measures how far the car has drifted from the lane centre in **metres** and flashes a lane-departure warning. A built-in **3-D road simulator** (pinhole camera, curving road, dashed markings, tyre marks, day and night headlights) supplies exact ground truth, so the detector is scored against true metres, not just eyeballed.

![day](results/lane_day.gif) ![night](results/lane_night.gif)

## Result
| clip | offset error (MAE) | departure alert precision | recall |
|---|---|---|---|
| day | **5.0 cm** | 97.0 % | 83.8 % |
| night | **4.8 cm** | 97.0 % | 82.1 % |

![tracking](results/offset_tracking.png)

## Pipeline
CLAHE → Gaussian blur → Canny → trapezoid ROI → `HoughLinesP` → slope-sign left/right split → weighted line fit (near-field segments weighted by (y/h)^6 so road curvature doesn't bias the fit) → EMA smoothing with jump rejection → offset in metres from the 3.6 m lane width → HUD with a bird's-eye position gauge.

## How to run
```bash
git clone https://github.com/fatmaabdelbadie/Computer-Vision
cd Computer-Vision/02-lane-departure
pip install -r requirements.txt
python main.py                      # simulated day + night clips, scored against ground truth
python main.py --video my_dashcam.mp4
```

## What I learned
My first version underestimated drift at the peaks. The far lane segments bend with the road, and an unweighted straight-line fit dragged the near-field estimate. Faster smoothing and weighting segments by closeness together cut the error from 11.8 cm to 5 cm. The simulator also showed the smoothing trade-off: more smoothing means less jitter but a laggier, later warning.

## Built with
Python · OpenCV · NumPy · Matplotlib (CSE381 Computer Vision, MSA University)
