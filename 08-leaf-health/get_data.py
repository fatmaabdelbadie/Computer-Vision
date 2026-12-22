import os
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

RAW = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/"
GROUPS = {
    "healthy": ["Tomato___healthy", "Pepper,_bell___healthy", "Potato___healthy", "Grape___healthy",
                "Soybean___healthy", "Strawberry___healthy", "Cherry_(including_sour)___healthy", "Peach___healthy"],
    "spots_blight": ["Tomato___Early_blight", "Tomato___Septoria_leaf_spot", "Tomato___Bacterial_spot",
                     "Tomato___Target_Spot", "Potato___Early_blight", "Potato___Late_blight",
                     "Pepper,_bell___Bacterial_spot", "Grape___Black_rot"],
    "yellowing_virus": ["Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
                        "Orange___Haunglongbing_(Citrus_greening)"],
    "mildew_mold": ["Squash___Powdery_mildew", "Cherry_(including_sour)___Powdery_mildew", "Tomato___Leaf_Mold"],
    "mite_damage": ["Tomato___Spider_mites Two-spotted_spider_mite"],
}
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pv")


FILES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plantvillage_files.txt")


def listing(folder):
    with open(FILES, encoding="utf-8") as f:
        rows = [line.rstrip("\n").split("/", 1) for line in f]
    return [n for d, n in rows if d == folder]


def fetch(job):
    folder, name, dst = job
    if not os.path.exists(dst):
        urllib.request.urlretrieve(RAW + urllib.parse.quote(folder) + "/" + urllib.parse.quote(name), dst)
    return dst


def main(per_group=300):
    jobs = []
    for group, folders in GROUPS.items():
        os.makedirs(os.path.join(DATA, group), exist_ok=True)
        each = -(-per_group // len(folders))
        for fi, folder in enumerate(folders):
            names = sorted(listing(folder))[:each]
            tag = folder.split("___")[0].split(",")[0].split("_(")[0].lower()
            jobs += [(folder, n, os.path.join(DATA, group, f"{tag}{fi}_{i:03d}.jpg")) for i, n in enumerate(names)]
    with ThreadPoolExecutor(8) as ex:
        for i, _ in enumerate(ex.map(fetch, jobs)):
            if i % 200 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print(f"done: {len(jobs)} images in {DATA}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
