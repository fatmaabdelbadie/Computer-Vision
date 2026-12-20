# Desert HDR: Multi-Exposure Fusion with Ghost Removal

Egyptian outdoor scenes mix blinding sun with deep shade. This tool merges a 5-shot exposure bracket (1/500 s to 8 s) into one **linear radiance map** and tone-maps it back to a normal image. Detail survives in both the sky and the shaded building. A person walking between shots would normally leave **ghost copies**; these are detected and suppressed.

![comparison](results/comparison.jpg)

## Result
**12.4 stops** of dynamic range recovered · well-exposed pixels 78.8 % (best single shot) → **98.8 %** (HDR + local tone-mapping) · radiance error vs ground truth **0.034 stops** (median) · ghost mask covers only the moving person (1.3 % of pixels)

## Pipeline
Median-threshold-bitmap alignment → linearise (undo gamma) → weight = hat(z) × exposure time × ghost mask → weighted radiance merge → two tone-mappers implemented by hand: **Reinhard global** and a **bilateral-filter local** operator (compress the base layer, keep the detail layer) → OpenCV Mertens fusion saved for comparison.

Ghost removal: each frame's log-radiance is compared to the middle exposure, only where *both* are properly exposed; pixels disagreeing by more than 0.8 stops are masked out.

## How to run
```bash
git clone https://github.com/fatmaabdelbadie/Computer-Vision
cd Computer-Vision/08-hdr-fusion
pip install -r requirements.txt
python make_samples.py               # synthetic desert radiance + 5 exposures + moving person
python main.py                       # or --input my_bracket/ --times my_times.json
```

## What I learned
My first merge had a noisy shadow wall and flagged half the image as "ghost". Both came from trusting dark pixels in the short exposures: after dividing by a 1/500 s exposure time, their noise is huge. Weighting by exposure time (SNR) and only comparing well-exposed pixels fixed both. Error dropped from 0.22 to 0.034 stops.

## Built with
Python · OpenCV · NumPy (CSE381 Computer Vision, MSA University)
