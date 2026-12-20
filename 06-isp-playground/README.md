# ISP Playground

A camera ISP written stage by stage, from a 12-bit RGGB Bayer mosaic to a final image, with a Gradio app to step through the stages.

Stages: black level → lens shading → demosaic → denoise → white balance → colour matrix → gamma → sharpen

![stages](results/raw_tungsten_stages.jpg)

## Result
Gray-patch colour error (degrees):

| illuminant | no WB | gray-world | white-patch |
|---|---|---|---|
| daylight | 4.97 | 0.78 | 0.42 |
| shade | 10.64 | 0.74 | 0.48 |
| tungsten | 17.76 | 0.65 | 0.44 |

Natural-region PSNR 16.1 → 21.4 dB.

![zoom](results/demosaic_zoom.png)

## How to run
```bash
cd 06-isp-playground
pip install -r requirements.txt
python make_samples.py              # or: python make_samples.py my_photo.jpg
python main.py
python app.py                       # Gradio app
```

## What I learned
Low PSNR came from 1-pixel test stripes no demosaic can recover, not from a bug; the right metric matters as much as the algorithm.

## Built with
Python · OpenCV · NumPy · Gradio
