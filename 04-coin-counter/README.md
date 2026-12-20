# Egyptian Coin Counter & Sorter

Counts and values scattered Egyptian coins from one overhead photo. A blue 50 mm reference square in the frame calibrates **pixels → millimetres**, so it works at any camera height. Coins are then classified by **real diameter plus metal signature**: bimetal 1 EGP (silver core, gold ring), brass 50/10 piastres, silver 25 piastres. The total in EGP is printed on the image.

![counted](results/coins_5_counted.jpg)

## Result
75 coins across 5 photos taken at 4.2–7.0 px/mm: **100 %** correct with size + metal, vs **90.7 %** with size alone. Every photo's total matches the true EGP amount.

## Pipeline
HSV mask → reference square (`minAreaRect`) → px/mm scale → median + Gaussian blur → `HoughCircles` (radius window derived from the coin sizes in mm) → diameter in mm → saturation of core vs ring → metal class → nearest denomination with a metal penalty → low-confidence coins marked with `?`

Edit `DENOMS` in `coins.py` if your coins' diameters differ.

## How to run
```bash
git clone https://github.com/fatmaabdelbadie/Computer-Vision
cd Computer-Vision/04-coin-counter
pip install -r requirements.txt
python make_samples.py
python main.py                       # or --input my_coins.jpg (include a 50 mm blue square)
```

## What I learned
Size alone gets confused because neighbouring denominations differ by only 2 mm, about one pixel of radius error at low resolution. Adding one cheap colour cue (is the ring gold but the centre silver?) settled the hard cases. The reference square removed the need to fix the camera height.

## Built with
Python · OpenCV · NumPy (CSE381 Computer Vision, MSA University)
