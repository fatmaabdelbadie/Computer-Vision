# AR Museum & Campus Guide

Point a camera at a printed marker beside an exhibit and a **3-D model plus an info card appear anchored to the wall**: a pyramid for the Great Pyramid, a spinning cube for the Engineering building, an obelisk for the Rosetta Stone. Each card shows the live distance to the exhibit. Works on a webcam, a video, or the built-in simulated walk past a gallery wall, which comes with ground-truth camera poses.

![ar](results/ar_demo.gif)

## Result
Simulated walk-through (120 frames): marker detection **93.7 %** · pose error **2.3 cm** translation, **1.7°** rotation

## Pipeline
ArUco 4×4 detection → `solvePnP` (IPPE-square) per marker → 3-D mesh projected with `projectPoints`, painter's-algorithm face ordering and Lambert shading → info card warped onto the wall plane with a homography so it stays fixed in perspective → distance readout from ‖t‖

## How to run
```bash
git clone https://github.com/fatmaabdelbadie/Computer-Vision
cd Computer-Vision/10-ar-campus-guide
pip install -r requirements.txt
python main.py                       # simulated gallery walk + printable markers in markers/
python main.py --camera 0            # live webcam (print markers/marker_*.png at 15 cm)
python main.py --camera 0 --calib calib.npz   # with your own K, dist from calibration
```
Add your own exhibits by editing `EXHIBITS` in `ar.py`.

## What I learned
ArUco's marker frame has Y up and Z pointing out of the wall, the opposite of my wall coordinates (image-style Y down). Mixing them up puts the 3-D model behind the wall and makes every pose look 180° wrong, so writing out the axis conventions came first. Anchoring the info card with a homography instead of a flat overlay made the AR feel attached to the wall.

## Built with
Python · OpenCV (ArUco) · NumPy · Pillow (CSE381 Computer Vision, MSA University)
