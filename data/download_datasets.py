"""
Downloads heart.csv, diabetes.csv, stroke.csv into data/raw/.
Falls back through a list of mirror URLs for each file.
"""
from __future__ import annotations

import os
import sys
import urllib.request
import urllib.error
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import RAW_DATA_DIR

DATASETS = {
    "heart.csv": [
        "https://raw.githubusercontent.com/dsrscientist/dataset1/master/heart_disease.csv",
        "https://raw.githubusercontent.com/ronitf/heart-disease-uci/master/heart.csv",
        "https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/dataset.csv",
    ],
    "diabetes.csv": [
        "https://raw.githubusercontent.com/dsrscientist/dataset1/master/diabetes.csv",
        "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
        "https://raw.githubusercontent.com/cloudpedagogy/data-science-programming/main/data/pima_indians_diabetes.csv",
    ],
    "stroke.csv": [
        "https://raw.githubusercontent.com/dsrscientist/dataset1/master/stroke.csv",
        "https://raw.githubusercontent.com/mouhcineattif/stroke-prediction-dataset/main/healthcare-dataset-stroke-data.csv",
    ],
}


def _download(url: str, dest: str) -> bool:
    try:
        print(f"  Trying: {url}")
        urllib.request.urlretrieve(url, dest)
        size = os.path.getsize(dest)
        if size < 500:
            os.remove(dest)
            return False
        print(f"    Downloaded ({size // 1024} KB)")
        return True
    except (urllib.error.URLError, Exception) as e:
        print(f"  ✗  Failed: {e}")
        return False


def download_all() -> None:
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    for fname, urls in DATASETS.items():
        dest = os.path.join(RAW_DATA_DIR, fname)
        if os.path.exists(dest):
            print(f"    {fname} already exists to skipping.")
            continue

        print(f"\n  Downloading {fname}...")
        success = False
        for url in urls:
            if _download(url, dest):
                success = True
                break

        if not success:
            print(f"    All URLs failed for {fname}.")
            print(f"     Run: python data/generate_real_format_data.py  to create a synthetic version.")

    print("\n  Done.")


if __name__ == "__main__":
    download_all()
