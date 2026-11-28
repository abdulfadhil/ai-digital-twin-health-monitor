"""Download disease datasets into data/raw/, using mirror URLs as fallbacks."""

from __future__ import annotations

import os
import sys
import urllib.request

# isort: off
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RAW_DATA_DIR
# isort: on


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
    """Download a dataset from a URL and validate the resulting file."""
    try:
        print(f"  Trying: {url}")
        urllib.request.urlretrieve(url, dest)

        size = os.path.getsize(dest)
        if size < 500:
            os.remove(dest)
            return False

        print(f"    Downloaded ({size // 1024} KB)")
        return True

    except (OSError, ValueError) as exc:
        if os.path.exists(dest):
            os.remove(dest)

        print(f"  Failed: {exc}")
        return False


def download_all() -> None:
    """Download all configured datasets, skipping files that already exist."""
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    for filename, urls in DATASETS.items():
        destination = os.path.join(RAW_DATA_DIR, filename)

        if os.path.exists(destination):
            print(f"    {filename} already exists; skipping.")
            continue

        print(f"\n  Downloading {filename}...")
        success = False

        for url in urls:
            if _download(url, destination):
                success = True
                break

        if not success:
            print(f"    All URLs failed for {filename}.")
            print(
                "    Run: python data/generate_real_format_data.py "
                "to create a synthetic version."
            )

    print("\n  Done.")


if __name__ == "__main__":
    download_all()
