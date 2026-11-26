from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

from config import (
    MODELS_DIR,
    HEART_DISEASE_FEATURES,
    DIABETES_FEATURES,
    STROKE_FEATURES,
    ALL_FEATURES,
)


# Synthetic data generation
def _generate_synthetic(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "age":               rng.integers(20, 85,  n).astype(float),
        "gender":            rng.integers(0,  2,   n).astype(float),
        "blood_pressure":    rng.normal(125, 20,   n).clip(70, 200),
        "cholesterol":       rng.normal(195, 40,   n).clip(100, 350),
        "blood_sugar":       rng.normal(100, 30,   n).clip(60,  400),
        "bmi":               rng.normal(26,  5,    n).clip(10,  55),
        "heart_rate":        rng.normal(75,  15,   n).clip(40,  200),
        "smoking":           rng.integers(0,  2,   n).astype(float),
        "exercise_hours":    rng.uniform(0,  14,   n),
        "alcohol_units":     rng.uniform(0,  20,   n),
        "stress_level":      rng.uniform(1,  10,   n),
        "sleep_hours":       rng.uniform(4,  10,   n),
        "family_history":    rng.integers(0,  2,   n).astype(float),
        "chest_pain":        rng.integers(0,  2,   n).astype(float),
        "shortness_breath":  rng.integers(0,  2,   n).astype(float),
        "fatigue":           rng.integers(0,  2,   n).astype(float),
        "creatinine":        rng.normal(1.0, 0.3,  n).clip(0.5, 10),
        "hba1c":             rng.normal(5.6, 1.0,  n).clip(4.0, 14),
    })

    def _sigmoid(x): return 1 / (1 + np.exp(-x))

    hd_score = (
        0.03  * (df.age - 50)
      + 0.008 * (df.cholesterol - 200)
      + 0.01  * (df.blood_pressure - 130)
      + 0.8   *  df.smoking
      + 0.6   *  df.family_history
      + 0.5   *  df.chest_pain
      + 0.004 * (df.bmi - 25)
      - 0.06  *  df.exercise_hours
      - 3.0
    )
    dm_score = (
        0.03  * (df.age - 40)
      + 0.008 * (df.bmi - 25)
      + 0.01  * (df.blood_sugar - 100)
      + 0.5   *  df.smoking
      + 0.5   *  df.family_history
      - 0.05  *  df.exercise_hours
      + 0.2   * (df.hba1c - 5.5)
      - 2.5
    )
    st_score = (
        0.04  * (df.age - 55)
      + 0.01  * (df.blood_pressure - 130)
      + 0.008 * (df.cholesterol - 200)
      + 0.7   *  df.smoking
      + 0.005 * (df.alcohol_units - 7)
      - 0.05  *  df.exercise_hours
      - 3.0
    )

    df["heart_disease"] = (_sigmoid(hd_score) > rng.uniform(0, 1, n)).astype(int)
    df["diabetes"]      = (_sigmoid(dm_score) > rng.uniform(0, 1, n)).astype(int)
    df["stroke"]        = (_sigmoid(st_score) > rng.uniform(0, 1, n)).astype(int)

    return df


# ModelTrainer
class ModelTrainer:
    def __init__(self, n_synthetic: int = 5000):
        self.n_synthetic = n_synthetic
        os.makedirs(MODELS_DIR, exist_ok=True)

    def _load_data(self) -> pd.DataFrame:
        print(
            f"  Generating {self.n_synthetic} synthetic development rows. "
            "These models are not clinical models."
        )
        return _generate_synthetic(self.n_synthetic)

    @staticmethod
    def _train_model(
        X_train, y_train, X_test, y_test, target_name: str
    ) -> RandomForestClassifier:
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]
        auc    = roc_auc_score(y_test, y_prob)
        print(f"\nTraining {target_name}")
        print(f"  AUC-ROC : {auc:.3f}")
        print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))
        return clf

    @staticmethod
    def _save(obj, filename: str) -> None:
        path = os.path.join(MODELS_DIR, filename)
        with open(path, "wb") as f:
            pickle.dump(obj, f)
        print(f"    Saved to: {path}")

    def train(self) -> None:
        df = self._load_data()

        # Align columns
        for col in ALL_FEATURES:
            if col not in df.columns:
                df[col] = 0.0

        scaler = StandardScaler()
        df[ALL_FEATURES] = scaler.fit_transform(df[ALL_FEATURES])
        self._save(scaler, "scaler.pkl")

        configs = [
            ("heart_disease", HEART_DISEASE_FEATURES, "heart_disease_model.pkl"),
            ("diabetes",      DIABETES_FEATURES,      "diabetes_model.pkl"),
            ("stroke",        STROKE_FEATURES,         "stroke_model.pkl"),
        ]

        for target, features, fname in configs:
            if target not in df.columns:
                print(f"    No '{target}' column to skipping.")
                continue

            X = df[features].values
            y = df[target].values
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            model = self._train_model(X_tr, y_tr, X_te, y_te, target.replace("_", " ").title())
            self._save(model, fname)

        print("\n    Training complete. All models saved.")


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train()
