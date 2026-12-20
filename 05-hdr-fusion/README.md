# HDR Fusion with Ghost Removal

Merges a 5-exposure bracket (1/500 s – 8 s) into a linear radiance map and tone-maps it to 8-bit, keeping detail in both sun and shade. Moving objects between shots are detected and removed.

![comparison](results/comparison.jpg)

## Result
- 12.4 stops of dynamic range
- Well-exposed pixels 78.8 % (best single shot) → 98.8 %
- Radiance error 0.034 stops (median)
- Ghost mask covers only the moving person (1.3 % of pixels)

## Pipeline
MTB alignment → linearise → weight = hat(z) × exposure time × ghost mask → radiance merge → Reinhard global and bilateral local tone mapping → Mertens fusion for comparison

Ghost mask: log-radiance compared to the middle exposure where both are well exposed; > 0.8 stops difference is masked.

## How to run
```bash
cd 05-hdr-fusion
pip install -r requirements.txt
python make_samples.py
python main.py                      # --input my_bracket/ --times my_times.json
```

## What I learned
Dark pixels from short exposures are very noisy once divided by exposure time; weighting by exposure time cut the radiance error from 0.22 to 0.034 stops.

## Built with
Python · OpenCV · NumPy
