# Arabic Handwritten Character & Word Reader

Classifies the 28 handwritten Arabic letters and reads whole words: letters are segmented with connected components (dots merged with their letter body), classified, then decoded against a word lexicon.

![words](results/word_reader.png)

## Result
AHCD test set (3360 letters, writers unseen in training):

| model | accuracy | macro F1 |
|---|---|---|
| HOG + kNN | 86.3 % | 0.863 |
| MobileNetV2 frozen + softmax head | 91.0 % | 0.910 |
| MobileNetV2 + HOG fused, MLP head | 91.2 % | 0.912 |

Word reader, 500 words built from unseen test-set handwriting (75-word lexicon):

| | |
|---|---|
| segmentation correct | 99.2 % |
| character accuracy | 89.3 % |
| word accuracy, letters only | 60.9 % |
| word accuracy, + lexicon | 99.6 % |

Most errors are between letters that share a body and differ only in dots (ط/ظ, ت/ث, ف/ق).

![confusion](results/confusion.png)

## Pipeline
Otsu binarisation → connected components → merge components overlapping in x (dots) → right-to-left order → crop, centre, scale to 32×32 → HOG (NumPy) + MobileNetV2 features → MLP head → lexicon decoding: argmax over words of Σ log p(letter)

## How to run
```bash
cd 09-arabic-handwriting
pip install -r requirements.txt
python main.py                      # downloads AHCD (mloey/Arabic-Handwritten-Characters-Dataset)
python main.py --image my_word.jpg  # separated letters, dark ink on white paper
```

## What I learned
Letters cut from a binary mask scored 61 % while the same letters scored 91 % alone; cropping from the grayscale image matched the training data and fixed it. A small lexicon turns 61 % word accuracy into 99.6 %.

## Built with
Python · OpenCV (DNN) · NumPy · Matplotlib · MobileNetV2 (ONNX)
