# Build-Your-Own ISP Playground

A camera's image signal processor (ISP), written stage by stage from scratch and wrapped in an interactive web app. It starts from a **12-bit RGGB Bayer mosaic** and walks through black level → lens-shading correction → demosaic → denoise → white balance → colour-correction matrix → gamma/tone → sharpen. A slider lets you step through the stages and watch the image become a photo.

![stages](results/raw_tungsten_stages.jpg)

## Result
Under a tungsten cast, neutral-patch colour error drops from **17.8° → 0.44°** with white-patch WB (0.65° gray-world). Natural-region PSNR rises from 16.1 → 21.4 dB.

| illuminant | no WB | gray-world | white-patch |
|---|---|---|---|
| daylight | 4.97° | 0.78° | **0.42°** |
| shade | 10.64° | 0.74° | **0.48°** |
| tungsten | 17.76° | 0.65° | **0.44°** |

![zoom](results/demosaic_zoom.png)
*1-pixel stripes and a zone plate expose demosaic aliasing (bilinear zippering vs edge-aware).*

## How to run
```bash
git clone https://github.com/fatmaabdelbadie/Computer-Vision
cd Computer-Vision/09-isp-playground
pip install -r requirements.txt
python make_samples.py               # colour checker + test patterns → 3 simulated RAWs
python main.py                       # metrics table + stage grids + walkthrough GIFs
python app.py                        # interactive Gradio app (stage slider, WB, exposure)
```
`make_samples.py my_photo.jpg` simulates a RAW from your own photo.

## What I learned
My first PSNR number was terrible, and it looked like a pipeline bug. Mapping the error per pixel showed the pipeline was fine: the error came from 1-pixel stripes that no demosaic can recover. Choosing the right metric (angular error on gray patches for WB, PSNR only on natural content) mattered as much as the algorithm.

## Built with
Python · OpenCV · NumPy · Gradio (CSE381 Computer Vision, MSA University)
