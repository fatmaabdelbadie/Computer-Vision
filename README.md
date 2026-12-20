# Computer Vision Portfolio (CSE381)

Ten self-contained computer-vision mini-projects from the CSE381 capstone catalog, built with classical CV in Python and OpenCV. Every project ships with a **simulator or sample generator that produces ground truth**, so each one runs from a clean clone and reports a measured result, not just a screenshot.

| # | Project | Key result |
|---|---|---|
| 01 | [PocketScan: Document & ID Scanner](01-document-scanner) | A4 aspect recovered from perspective alone, ≤ 0.9 % error |
| 02 | [Lane-Departure Warning](02-lane-departure) | 5 cm lane-offset error, 97 % alert precision, day and night |
| 03 | [N-Image Panorama Stitcher](03-panorama-stitcher) | Shuffled shots auto-ordered, multi-band blended |
| 04 | [Egyptian Coin Counter](04-coin-counter) | 100 % of 75 coins (size-only baseline 90.7 %) |
| 05 | [Bubble-Sheet Grader + Item Analysis](05-bubble-sheet-grader) | 100 % of 480 answers, ambiguous marks flagged |
| 06 | [Futsal Tactical Board](06-court-tactical-view) | 9 cm court error, players placed within 29 cm, Voronoi space control |
| 07 | [Smart Parking + Best-Spot Finder](07-parking-occupancy) | 99.45 % per-bay accuracy, motion-gated smoothing |
| 08 | [Desert HDR with Ghost Removal](08-hdr-fusion) | 12.4 stops recovered, 0.034-stop radiance error |
| 09 | [Build-Your-Own ISP Playground](09-isp-playground) | WB colour error 17.8° → 0.44°, Gradio stage-by-stage app |
| 10 | [AR Museum & Campus Guide](10-ar-campus-guide) | 2.3 cm / 1.7° pose error, 3-D models + anchored info cards |

## Quick start
```bash
git clone https://github.com/fatmaabdelbadie/Computer-Vision
cd Computer-Vision/01-document-scanner
pip install -r requirements.txt
python make_samples.py && python main.py
```
Each folder has its own README with the pipeline, how to run it on your own photos or videos, and what I learned.

## Built with
Python 3 · OpenCV · NumPy · Matplotlib · Pillow · Gradio (CSE381 Computer Vision, MSA University)
