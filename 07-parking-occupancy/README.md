# Smart Parking: Bay Occupancy & Best-Spot Finder

Watches a car park from one fixed camera and reports which of 22 bays are free. It then **points the next driver to the nearest free bay from the entrance**. A small car-park simulator (cars arriving and leaving, a moving cloud shadow, the sun changing through the day, pedestrians cutting through bays) gives frame-exact ground truth, and the run produces a whole-day occupancy timeline.

![parking](results/parking.gif)

## Result
Per-bay accuracy **99.45 %** with motion-gated smoothing vs 99.09 % raw (settled frames) · false state flips 132 → 125 (102 real) · peak occupancy 95 %

![timeline](results/occupancy_timeline.png)

## Pipeline
Bay polygons from `bays.json` → CLAHE → per-bay edge density + intensity std → occupied/empty → MOG2 background subtractor finds bays with motion → **motion-gated hysteresis**: a still bay updates immediately, a bay with something moving must persist for 8 frames → overlay (yellow = changing) + nearest-free-bay arrow → occupancy heat-map timeline

## How to run
```bash
git clone https://github.com/fatmaabdelbadie/Computer-Vision
cd Computer-Vision/07-parking-occupancy
pip install -r requirements.txt
python main.py                                  # simulated day, scored against ground truth
python main.py --video lot.mp4 --bays my_bays.json
```

## What I learned
Plain "wait N frames" smoothing actually made accuracy worse, because it delays every real arrival. Using background subtraction to decide *when* to be sceptical (only while something is moving in that bay) kept the anti-flicker benefit without the lag. I also found my first edge threshold was 10× too high just by printing the feature distributions.

## Built with
Python · OpenCV · NumPy · Matplotlib (CSE381 Computer Vision, MSA University)
