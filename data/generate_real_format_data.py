"""
Generates synthetic example CSVs with familiar public-dataset column names.
These files are not real patient data and are not directly accepted by the
project trainer: source-specific preparation is required to map every model
feature to a defensible source column.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from config import RAW_DATA_DIR


def _rng(seed=42):
    return np.random.default_rng(seed)


def gen_heart(n: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = _rng(seed)
    df = pd.DataFrame({
        "age":       rng.integers(29, 77, n).astype(float),
        "sex":       rng.integers(0, 2, n).astype(float),
        "cp":        rng.integers(0, 4, n).astype(float),
        "trestbps":  rng.normal(131, 18, n).clip(94, 200),
        "chol":      rng.normal(246, 52, n).clip(126, 564),
        "fbs":       rng.integers(0, 2, n).astype(float),
        "restecg":   rng.integers(0, 3, n).astype(float),
        "thalach":   rng.normal(150, 23, n).clip(71, 202),
        "exang":     rng.integers(0, 2, n).astype(float),
        "oldpeak":   rng.uniform(0, 4, n),
        "slope":     rng.integers(0, 3, n).astype(float),
        "ca":        rng.integers(0, 4, n).astype(float),
        "thal":      rng.integers(0, 3, n).astype(float),
    })

    score = (
        0.04 * (df.age - 50)
        + 0.008 * (df.chol - 200)
        + 0.01 * (df.trestbps - 130)
        + 0.6 * df.cp
        - 0.01 * df.thalach
    )

    probabilities = 1 / (1 + np.exp(-score))
    df["target"] = (
        rng.random(n) < probabilities
    ).astype(int)

    return df


def gen_diabetes(n: int = 1500, seed: int = 43) -> pd.DataFrame:
    rng = _rng(seed)
    df = pd.DataFrame({
        "Pregnancies":              rng.integers(0, 17, n).astype(float),
        "Glucose":                  rng.normal(120, 32, n).clip(0, 200),
        "BloodPressure":            rng.normal(69, 19, n).clip(0, 122),
        "SkinThickness":            rng.normal(20, 16, n).clip(0, 99),
        "Insulin":                  rng.normal(79, 115, n).clip(0, 846),
        "BMI":                      rng.normal(32, 8, n).clip(0, 67),
        "DiabetesPedigreeFunction": rng.uniform(0.08, 2.42, n),
        "Age":                      rng.integers(21, 81, n).astype(float),
    })

    score = (
        0.02 * (df.Glucose - 100)
        + 0.01 * (df.BMI - 25)
        + 0.01 * (df.Age - 40)
        + 0.3 * df.DiabetesPedigreeFunction
    )

    probabilities = 1 / (1 + np.exp(-score))
    df["Outcome"] = (
        rng.random(n) < probabilities
    ).astype(int)

    return df


def gen_stroke(n: int = 5000, seed: int = 44) -> pd.DataFrame:
    """Generate synthetic stroke data with approximately 5% positive labels."""
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer.")

    rng = _rng(seed)

    genders = rng.choice(
        ["Male", "Female", "Other"],
        n,
        p=[0.49, 0.50, 0.01],
    )

    df = pd.DataFrame({
        "id":                rng.integers(1000, 99999, n),
        "gender":            genders,
        "age":               rng.uniform(0.08, 82, n),
        "hypertension":      rng.integers(0, 2, n).astype(float),
        "heart_disease":     rng.integers(0, 2, n).astype(float),
        "ever_married":      rng.choice(["Yes", "No"], n),
        "work_type":         rng.choice(
            ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
            n,
        ),
        "Residence_type":    rng.choice(["Urban", "Rural"], n),
        "avg_glucose_level": rng.normal(106, 45, n).clip(55, 272),
        "bmi":               rng.normal(28.9, 7.9, n).clip(10, 98),
        "smoking_status":    rng.choice(
            ["formerly smoked", "never smoked", "smokes", "Unknown"],
            n,
            p=[0.17, 0.37, 0.16, 0.30],
        ),
    })

    score = (
        0.05 * (df.age - 50)
        + 0.8 * df.hypertension
        + 0.6 * df.heart_disease
        + 0.005 * (df.avg_glucose_level - 100)
    )

    # Find an intercept that makes the average predicted probability 5%.
    target_prevalence = 0.05
    lower = -30.0
    upper = 30.0

    for _ in range(80):
        midpoint = (lower + upper) / 2
        probabilities = 1 / (1 + np.exp(-(score + midpoint)))

        if probabilities.mean() > target_prevalence:
            upper = midpoint
        else:
            lower = midpoint

    intercept = (lower + upper) / 2
    probabilities = 1 / (1 + np.exp(-(score + intercept)))

    # Sample labels probabilistically instead of forcing an exact class count.
    df["stroke"] = (
        rng.random(n) < probabilities
    ).astype(int)

    return df


def main() -> None:
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    datasets = [
        ("heart.csv", gen_heart()),
        ("diabetes.csv", gen_diabetes()),
        ("stroke.csv", gen_stroke()),
    ]

    for filename, df in datasets:
        path = os.path.join(RAW_DATA_DIR, filename)
        df.to_csv(path, index=False)

        print(f"    {filename:15s}  {len(df)} rows saved to {path}")


if __name__ == "__main__":
    main()
