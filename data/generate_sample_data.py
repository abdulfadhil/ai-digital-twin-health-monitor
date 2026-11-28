"""
Generates synthetic patient training data and saves to
data/processed/unified_dataset.csv
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from config import PROCESSED_DIR, UNIFIED_DATASET


def generate(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_half = n // 2

    hr = pd.DataFrame({
        "age":               rng.integers(45, 85,  n_half).astype(float),
        "gender":            rng.integers(0,  2,   n_half).astype(float),
        "blood_pressure":    rng.normal(155, 18,   n_half).clip(110, 200),
        "cholesterol":       rng.normal(240, 35,   n_half).clip(160, 350),
        "blood_sugar":       rng.normal(140, 45,   n_half).clip(80,  400),
        "bmi":               rng.normal(31,  5,    n_half).clip(20,  55),
        "heart_rate":        rng.normal(85,  15,   n_half).clip(50,  200),
        "smoking":           rng.choice([0, 1], n_half, p=[0.3, 0.7]).astype(float),
        "exercise_hours":    rng.uniform(0,  3,    n_half),
        "alcohol_units":     rng.uniform(5,  25,   n_half),
        "stress_level":      rng.uniform(6,  10,   n_half),
        "sleep_hours":       rng.uniform(4,  6.5,  n_half),
        "family_history":    rng.choice([0, 1], n_half, p=[0.3, 0.7]).astype(float),
        "chest_pain":        rng.choice([0, 1], n_half, p=[0.4, 0.6]).astype(float),
        "shortness_breath":  rng.choice([0, 1], n_half, p=[0.4, 0.6]).astype(float),
        "fatigue":           rng.choice([0, 1], n_half, p=[0.4, 0.6]).astype(float),
        "creatinine":        rng.normal(1.5, 0.5,  n_half).clip(0.6, 10),
        "hba1c":             rng.normal(7.0, 1.2,  n_half).clip(5.0, 14),
        "heart_disease": 1,
        "diabetes":      1,
        "stroke":        rng.choice([0, 1], n_half, p=[0.4, 0.6]).astype(int),
    })

    lr = pd.DataFrame({
        "age":               rng.integers(20, 50,  n_half).astype(float),
        "gender":            rng.integers(0,  2,   n_half).astype(float),
        "blood_pressure":    rng.normal(112, 10,   n_half).clip(70, 140),
        "cholesterol":       rng.normal(172, 25,   n_half).clip(100, 220),
        "blood_sugar":       rng.normal(85,  12,   n_half).clip(60,  105),
        "bmi":               rng.normal(22.5, 3,   n_half).clip(15,  28),
        "heart_rate":        rng.normal(68,  10,   n_half).clip(50,  90),
        "smoking":           rng.choice([0, 1], n_half, p=[0.85, 0.15]).astype(float),
        "exercise_hours":    rng.uniform(4,  12,   n_half),
        "alcohol_units":     rng.uniform(0,  7,    n_half),
        "stress_level":      rng.uniform(1,  5,    n_half),
        "sleep_hours":       rng.uniform(7,  9,    n_half),
        "family_history":    rng.choice([0, 1], n_half, p=[0.7, 0.3]).astype(float),
        "chest_pain":        rng.choice([0, 1], n_half, p=[0.9, 0.1]).astype(float),
        "shortness_breath":  rng.choice([0, 1], n_half, p=[0.9, 0.1]).astype(float),
        "fatigue":           rng.choice([0, 1], n_half, p=[0.8, 0.2]).astype(float),
        "creatinine":        rng.normal(0.9, 0.2,  n_half).clip(0.5, 1.5),
        "hba1c":             rng.normal(5.3, 0.4,  n_half).clip(4.0, 6.5),
        "heart_disease": 0,
        "diabetes":      0,
        "stroke":        0,
    })

    df = pd.concat([hr, lr], ignore_index=True).sample(frac=1, random_state=seed)
    return df


def main(n: int = 6000) -> None:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df = generate(n)
    df.to_csv(UNIFIED_DATASET, index=False)
    pos_hd = df["heart_disease"].mean()
    pos_dm = df["diabetes"].mean()
    pos_st = df["stroke"].mean()
    print(f"    Generated {len(df)} rows saved to {UNIFIED_DATASET}")
    print(f"     Heart disease prevalence : {pos_hd:.1%}")
    print(f"     Diabetes prevalence      : {pos_dm:.1%}")
    print(f"     Stroke prevalence        : {pos_st:.1%}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    args = ap.parse_args()
    main(args.n)
