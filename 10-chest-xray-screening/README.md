# Chest X-ray Pneumonia Screening

Screens pediatric chest X-rays for pneumonia. The decision threshold is set for high sensitivity (a screening tool should rarely miss a case), occlusion maps show which lung region drove each decision, and a stress test checks whether it still works on a phone photo of a monitor.

![occlusion](results/occlusion_maps.png)

Pneumonia evidence concentrates in the lower lung fields; the cleared normal X-ray shows none; the false alarm is diffuse with no focal region.

## Result
Test set: 624 X-rays (234 normal, 390 pneumonia).

| model | AUC | sensitivity | specificity |
|---|---|---|---|
| HOG + intensity histogram, linear | 0.960 | 0.969 | 0.782 |
| MobileNetV2 frozen + MLP head (0.50) | 0.977 | 0.987 | 0.735 |
| same, screening threshold 0.73 | 0.977 | 0.979 | 0.799 |

Screening mode: 8 of 390 pneumonia cases missed, 47 of 234 normals sent for review.

![roc](results/roc_confusion.png)

Phone capture of a monitor (perspective, glare, moiré, blur, JPEG):

| strength | AUC | AUC with phone-capture augmentation |
|---|---|---|
| 0.0 | 0.977 | 0.973 |
| 0.5 | 0.929 | 0.968 |
| 1.0 | 0.803 | 0.946 |

![phone](results/phone_capture.png)

## Pipeline
CLAHE → MobileNetV2 (frozen) → 1280-d features → class-weighted MLP head → threshold chosen on the validation set for 97 % sensitivity → ROC, confusion matrix → occlusion maps (20 px gray patch, drop in log-odds of pneumonia)

## How to run
```bash
cd 10-chest-xray-screening
pip install -r requirements.txt
python main.py                      # downloads PneumoniaMNIST 128 px (MedMNIST, Zenodo, CC BY 4.0)
python main.py --image xray.png
```

## What I learned
Accuracy hides what matters: at the default threshold the model looked worse than the classical baseline, but the AUC and the screening threshold showed it misses fewer cases. Photographing a screen cost 0.17 AUC; training on simulated captures recovered most of it.

## Built with
Python · OpenCV (DNN) · NumPy · Matplotlib · MobileNetV2 (ONNX)
