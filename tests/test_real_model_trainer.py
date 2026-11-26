"""Tests for strict, source-specific model-training safeguards."""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from config import HEART_DISEASE_FEATURES
from models.real_model_trainer import RealModelTrainer


class RealModelTrainerTests(unittest.TestCase):
    def write_dataset(self, directory, labels):
        rows = []
        for index, label in enumerate(labels):
            row = {feature: float(index + offset) for offset, feature in enumerate(HEART_DISEASE_FEATURES)}
            row["heart_disease"] = label
            rows.append(row)
        path = os.path.join(directory, "heart.csv")
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def test_missing_required_feature_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "heart.csv")
            pd.DataFrame({"heart_disease": [0, 1]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                RealModelTrainer._load_dataset(path, "heart_disease", HEART_DISEASE_FEATURES)

    def test_fractional_labels_are_not_truncated_to_binary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_dataset(directory, [0, 1] * 14 + [0.5, 1.5])
            with self.assertRaisesRegex(ValueError, "only binary 0 and 1"):
                RealModelTrainer._load_dataset(path, "heart_disease", HEART_DISEASE_FEATURES)

    def test_missing_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_dataset(directory, [0, 1] * 15)
            frame = pd.read_csv(path)
            frame.loc[0, HEART_DISEASE_FEATURES[0]] = np.nan
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                RealModelTrainer._load_dataset(path, "heart_disease", HEART_DISEASE_FEATURES)

    def test_prepared_dataset_trains_a_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_dataset(directory, [0, 1] * 30)
            X, y = RealModelTrainer._load_dataset(path, "heart_disease", HEART_DISEASE_FEATURES)
            model, auc = RealModelTrainer._train(X, y)
        self.assertIn("scaler", model.named_steps)
        self.assertIn("classifier", model.named_steps)
        self.assertGreaterEqual(auc, 0.0)
        self.assertLessEqual(auc, 1.0)

    def test_too_small_minority_class_is_rejected_clearly(self):
        X = np.arange(80, dtype=float).reshape(20, 4)
        y = np.array([0] * 18 + [1] * 2)
        with self.assertRaisesRegex(ValueError, "at least six samples"):
            RealModelTrainer._train(X, y)


if __name__ == "__main__":
    unittest.main()
