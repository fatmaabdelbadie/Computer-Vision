# Smart Parking Occupancy

Reports which of 22 bays are occupied from one fixed camera, points to the nearest free bay, and logs occupancy over a full day.

![parking](results/parking.gif)

## Result
- Per-bay accuracy 99.45 % (99.09 % without smoothing)
- False state flips 132 → 125 (102 real changes)
- Peak occupancy 95 %

![timeline](results/occupancy_timeline.png)

## Pipeline
Bay polygons (`bays.json`) → CLAHE → edge density + intensity std per bay → occupied / empty → MOG2 motion per bay → motion-gated hysteresis (still bay updates at once, moving bay must persist 8 frames) → nearest-free-bay arrow → occupancy timeline

## How to run
```bash
cd 04-parking-occupancy
pip install -r requirements.txt
python main.py                                    # simulated day with ground truth
python main.py --video lot.mp4 --bays my_bays.json
```

## What I learned
Fixed N-frame smoothing delays every real arrival; applying it only while motion is detected in a bay removes flicker without the lag.

## Built with
Python · OpenCV · NumPy · Matplotlib
