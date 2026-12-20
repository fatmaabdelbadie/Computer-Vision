# AR Museum & Campus Guide

Detects printed ArUco markers next to exhibits and renders a 3-D model and an info card anchored to the wall, with live distance. Each marker ID triggers different content.

![ar](results/ar_demo.gif)

## Result
- Marker detection 93.7 % over a 120-frame walk
- Pose error 2.3 cm / 1.7°

## Pipeline
ArUco detection → `solvePnP` (IPPE square) → 3-D mesh via `projectPoints` with shading → info card warped onto the wall with a homography → distance from ‖t‖

## How to run
```bash
cd 07-ar-campus-guide
pip install -r requirements.txt
python main.py                                  # simulated walk + printable markers/
python main.py --camera 0 --calib calib.npz     # webcam, markers printed at 15 cm
```
Exhibits are defined in `EXHIBITS` in `ar.py`.

## What I learned
ArUco's frame has Z out of the wall and Y up; matching that to my wall coordinates was required before any pose made sense.

## Built with
Python · OpenCV · NumPy · Pillow
