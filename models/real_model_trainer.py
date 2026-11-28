"""Train development classifiers from disease-specific, prepared CSV files.

Each file must contain this project's exact feature columns and its own binary
outcome column. No missing feature, diagnosis or source-specific mapping is
inferred. Training metrics describe only the supplied dataset.
"""

from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    DIABETES_FEATURES,
    HEART_DISEASE_FEATURES,
    MODELS_DIR,
    RAW_DATA_DIR,
    STROKE_FEATURES,
)


class RealModelTrainer:
    """Train one classifier per explicitly prepared disease dataset."""

    DATASETS = (
        ("heart.csv", "heart_disease", HEART_DISEASE_FEATURES, "heart_disease_model.pkl"),
        ("diabetes.csv", "diabetes", DIABETES_FEATURES, "diabetes_model.pkl"),
        ("stroke.csv", "stroke", STROKE_FEATURES, "stroke_model.pkl"),
    )
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    SMOTE_NEIGHBORS = 5

    def __init__(self, data_dir: str = RAW_DATA_DIR, model_dir: str = MODELS_DIR):
        self.data_dir = data_dir
        self.model_dir = model_dir

    @staticmethod
    def _load_dataset(
        path: str,
        label: str,
        features: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        frame = pd.read_csv(path)
        required = list(features) + [label]
        missing = [column for column in required if column not in frame.columns]

        if missing:
            raise ValueError(
                f"{path} is missing required columns: {', '.join(missing)}"
            )

        values = frame[required].apply(pd.to_numeric, errors="coerce")
        matrix = values.to_numpy(dtype=float)

        if not np.isfinite(matrix).all():
            raise ValueError(
                f"{path} contains missing or non-finite feature or label values."
            )

        raw_labels = values[label].to_numpy(dtype=float)

        if not np.isin(raw_labels, (0.0, 1.0)).all():
            raise ValueError(
                f"{path} column '{label}' must contain only binary 0 and 1 labels."
            )

        labels = raw_labels.astype(np.int64)

        if np.unique(labels).size != 2:
            raise ValueError(
                f"{path} column '{label}' must contain both 0 and 1 labels."
            )

        return values[features].to_numpy(dtype=float), labels

    @classmethod
    def _train(
        cls,
        X: np.ndarray,
        y: np.ndarray,
    ) -> tuple[Pipeline, float]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError(
                "Features and labels must be aligned two-dimensional "
                "and one-dimensional arrays."
            )

        if not np.isfinite(X).all() or not np.isin(y, (0, 1)).all():
            raise ValueError(
                "Training data must contain finite features and binary labels."
            )

        counts = np.bincount(y.astype(int), minlength=2)

        if counts.min() < 2:
            raise ValueError(
                "Each class needs at least two samples for a stratified train/test split."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=cls.TEST_SIZE,
            stratify=y,
            random_state=cls.RANDOM_STATE,
        )

        scaler = StandardScaler().fit(X_train)
        X_train_scaled = scaler.transform(X_train)

        train_counts = np.bincount(y_train.astype(int), minlength=2)
        minority_count = int(train_counts.min())

        if minority_count <= cls.SMOTE_NEIGHBORS:
            raise ValueError(
                "The training split needs at least six samples in each class for SMOTE. "
                "Provide a larger dataset or revise the resampling strategy explicitly."
            )

        X_balanced, y_balanced = SMOTE(
            random_state=cls.RANDOM_STATE,
            k_neighbors=cls.SMOTE_NEIGHBORS,
        ).fit_resample(X_train_scaled, y_train)

        classifier = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            class_weight="balanced",
            random_state=cls.RANDOM_STATE,
            n_jobs=-1,
        ).fit(X_balanced, y_balanced)

        pipeline = Pipeline(
            (
                ("scaler", scaler),
                ("classifier", classifier),
            )
        )

        auc = float(
            roc_auc_score(
                y_test,
                pipeline.predict_proba(X_test)[:, 1],
            )
        )

        return pipeline, auc

    def train(self) -> dict[str, float]:
        """Train available datasets and return held-out ROC AUC values."""
        os.makedirs(self.model_dir, exist_ok=True)
        results: dict[str, float] = {}

        for filename, label, features, model_filename in self.DATASETS:
            path = os.path.join(self.data_dir, filename)

            if not os.path.isfile(path):
                print(f"Skipping {filename}: file not found.")
                continue

            X, y = self._load_dataset(path, label, features)
            model, auc = self._train(X, y)

            destination = os.path.join(self.model_dir, model_filename)
            temporary = destination + ".tmp"

            try:
                with open(temporary, "wb") as file:
                    pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)

                os.replace(temporary, destination)

            finally:
                if os.path.exists(temporary):
                    os.remove(temporary)

            results[label] = auc
            print(f"Saved {model_filename}; held-out ROC AUC: {auc:.3f}")

        if not results:
            raise FileNotFoundError(
                "No prepared disease-specific datasets were found."
            )

        return results


if __name__ == "__main__":
    RealModelTrainer().train()
