# Leaf Disease Classifier + Campus Plant Health Map

Classifies leaf symptoms into 5 groups (healthy, spots/blight, yellowing/virus, white coating, mite stippling) using PlantVillage leaves from 10 crops. The model is then run on my own photos of MSA campus flower beds: the foliage is separated from soil, stone and flowers, scanned in patches and coloured by symptom.

![campus](results/campus_health_maps.jpg)

## Result
PlantVillage test split (452 leaves):

| model | accuracy |
|---|---|
| Colour histogram + LBP texture, kNN | 63.7 % |
| MobileNetV2 frozen + softmax head | 84.3 % |
| MobileNetV2 frozen + MLP head | 85.4 % |

- CNN vs classical: +20.6 points
- Unseen crop (potato removed from training): 59.6 %
- Lab-to-field gap on sunlit leaf fragments: 49.8 % → 77.4 % after field augmentation
- Campus: dusty and hairy leaves (petunia, periwinkle) are mostly read as "white coating"; the model cannot separate dust from powdery mildew without labelled local photos

![confusion](results/confusion.png)

## Pipeline
1. Leaf mask (saturation Otsu) → background set to neutral gray
2. Classical baseline: HSV histograms + Lab colour moments + uniform LBP → kNN (k=5)
3. MobileNetV2 (ImageNet, frozen) → 1280-d features → softmax / MLP head trained in NumPy
4. Field augmentation: random leaf fragments, warm sunlight cast, brightness, blur
5. Campus scan: gray-world white balance → foliage mask (HSV + excess green) → 192 px patches → per-pixel vote → patches below 55 % confidence marked uncertain

## How to run
```bash
cd 08-leaf-health
pip install -r requirements.txt
python get_data.py                  # 1508 PlantVillage leaves (spMohanty/PlantVillage-Dataset)
python main.py                      # --campus my_photos/
```
Outputs: `results/campus/*_health.jpg`, `results/campus_report.csv`, `results/metrics.txt`

## What I learned
84 % on lab images dropped to near-useless on real campus leaves: different species, sunlight and dust. Field augmentation closed half the gap on fragments, but the honest result is that real deployment needs labelled local photos.

## Built with
Python · OpenCV (DNN) · NumPy · Matplotlib · MobileNetV2 (ONNX)
