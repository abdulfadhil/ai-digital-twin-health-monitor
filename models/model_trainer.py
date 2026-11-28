from __future__ import annotations

import os
import pickle
import tempfile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    ALL_FEATURES,
    DIABETES_FEATURES,
    HEART_DISEASE_FEATURES,
    MODELS_DIR,
    STROKE_FEATURES,
)


def _generate_synthetic(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic development data, not clinical training data."""
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer.")

    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "age": rng.integers(20, 85, n).astype(float),
        "gender": rng.integers(0, 2, n).astype(float),
        "blood_pressure": rng.normal(125, 20, n).clip(70, 200),
        "cholesterol": rng.normal(195, 40, n).clip(100, 350),
        "blood_sugar": rng.normal(100, 30, n).clip(60, 400),
        "bmi": rng.normal(26, 5, n).clip(10, 55),
        "heart_rate": rng.normal(75, 15, n).clip(40, 200),
        "smoking": rng.integers(0, 2, n).astype(float),
        "exercise_hours": rng.uniform(0, 14, n),
        "alcohol_units": rng.uniform(0, 20, n),
        "stress_level": rng.uniform(1, 10, n),
        "sleep_hours": rng.uniform(4, 10, n),
        "family_history": rng.integers(0, 2, n).astype(float),
        "chest_pain": rng.integers(0, 2, n).astype(float),
        "shortness_breath": rng.integers(0, 2, n).astype(float),
        "fatigue": rng.integers(0, 2, n).astype(float),
        "creatinine": rng.normal(1.0, 0.3, n).clip(0.5, 10),
        "hba1c": rng.normal(5.6, 1.0, n).clip(4.0, 14),
    })

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    hd_score = (
        0.03 * (df.age - 50)
        + 0.008 * (df.cholesterol - 200)
        + 0.01 * (df.blood_pressure - 130)
        + 0.8 * df.smoking
        + 0.6 * df.family_history
        + 0.5 * df.chest_pain
        + 0.004 * (df.bmi - 25)
        - 0.06 * df.exercise_hours
        - 3.0
    )

    dm_score = (
        0.03 * (df.age - 40)
        + 0.008 * (df.bmi - 25)
        + 0.01 * (df.blood_sugar - 100)
        + 0.5 * df.smoking
        + 0.5 * df.family_history
        - 0.05 * df.exercise_hours
        + 0.2 * (df.hba1c - 5.5)
        - 2.5
    )

    st_score = (
        0.04 * (df.age - 55)
        + 0.01 * (df.blood_pressure - 130)
        + 0.008 * (df.cholesterol - 200)
        + 0.7 * df.smoking
        + 0.005 * (df.alcohol_units - 7)
        - 0.05 * df.exercise_hours
        - 3.0
    )

    df["heart_disease"] = (
        sigmoid(hd_score) > rng.uniform(0, 1, n)
    ).astype(int)
    df["diabetes"] = (
        sigmoid(dm_score) > rng.uniform(0, 1, n)
    ).astype(int)
    df["stroke"] = (
        sigmoid(st_score) > rng.uniform(0, 1, n)
    ).astype(int)

    return df


class ModelTrainer:
    """Train synthetic development classifiers without preprocessing leakage."""

    RANDOM_STATE = 42
    TEST_SIZE = 0.2

    def __init__(self, n_synthetic: int = 5000, model_dir: str = MODELS_DIR):
        self.n_synthetic = n_synthetic
        self.model_dir = model_dir

    def _load_data(self) -> pd.DataFrame:
        print(
            f"  Generating {self.n_synthetic} synthetic development rows. "
            "These models are not clinical models."
        )
        return _generate_synthetic(self.n_synthetic)

    @classmethod
    def _train_model(
        cls,
        X_train,
        y_train,
        X_test,
        y_test,
        target_name: str,
    ) -> Pipeline:
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    class_weight="balanced",
                    random_state=cls.RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ])

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)

        print(f"\nTraining {target_name}")
        print(f"  AUC-ROC : {auc:.3f}")
        print(
            classification_report(
                y_test,
                y_pred,
                target_names=["No", "Yes"],
                zero_division=0,
            )
        )

        return pipeline

    @staticmethod
    def _save(obj, filename: str, model_dir: str) -> None:
        os.makedirs(model_dir, exist_ok=True)
        destination = os.path.join(model_dir, filename)

        file_descriptor, temporary = tempfile.mkstemp(
            prefix=f".{filename}.",
            suffix=".tmp",
            dir=model_dir,
        )

        try:
            with os.fdopen(file_descriptor, "wb") as file:
                pickle.dump(
                    obj,
                    file,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

        print(f"    Saved to: {destination}")

    def train(self) -> dict[str, float]:
        """Train and save one preprocessing pipeline per disease."""
        df = self._load_data()

        for column in ALL_FEATURES:
            if column not in df.columns:
                df[column] = 0.0

        configs = [
            ("heart_disease", HEART_DISEASE_FEATURES, "heart_disease_model.pkl"),
            ("diabetes", DIABETES_FEATURES, "diabetes_model.pkl"),
            ("stroke", STROKE_FEATURES, "stroke_model.pkl"),
        ]

        results = {}

        for target, features, filename in configs:
            if target not in df.columns:
                print(f"Skipping '{target}': target column not found.")
                continue

            X = df[features].to_numpy(dtype=float)
            y = df[target].to_numpy(dtype=int)

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=self.TEST_SIZE,
                random_state=self.RANDOM_STATE,
                stratify=y,
            )

            model = self._train_model(
                X_train,
                y_train,
                X_test,
                y_test,
                target.replace("_", " ").title(),
            )

            self._save(model, filename, self.model_dir)
            results[target] = float(
                roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
            )

        print("\n    Training complete. All available models saved.")
        return results


if __name__ == "__main__":
    ModelTrainer().train()
