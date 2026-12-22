import os
import urllib.request
import cv2
import numpy as np

URL = "https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx"
PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "mobilenetv2-12.onnx")
POOL = "464"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load():
    if not os.path.exists(PATH):
        os.makedirs(os.path.dirname(PATH), exist_ok=True)
        urllib.request.urlretrieve(URL, PATH)
    return cv2.dnn.readNetFromONNX(PATH)


def blob(imgs, size):
    x = np.stack([cv2.resize(i, (size, size), interpolation=cv2.INTER_LINEAR) for i in imgs]).astype(np.float32) / 255
    if x.ndim == 3:
        x = np.repeat(x[..., None], 3, -1)
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def features(net, imgs, size=224, batch=64):
    out = []
    for i in range(0, len(imgs), batch):
        chunk = imgs[i:i + batch]
        net.setInput(blob(chunk, size))
        out.append(net.forward(POOL).reshape(len(chunk), -1))
    return np.concatenate(out)
