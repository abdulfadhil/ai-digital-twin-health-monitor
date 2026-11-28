"""Regression tests for synthetic model training and preprocessing."""

import os
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.pipeline import Pipeline

from config import (
    DIABETES_FEATURES,
    HEART_DISEASE_FEATURES,
    STROKE_FEATURES,
)
from models.model_trainer import ModelTrainer, _generate_synthetic
from modules.ai_predictor import AIPredictor
from modules.data_collector import PatientData


class ModelTrainerTests(unittest.TestCase):

    def test_scaler_is_fitted_only_on_training_data(self):
        X_train = np.array([
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
            [4.0, 40.0],
            [5.0, 50.0],
            [6.0, 60.0],
            [7.0, 70.0],
            [8.0, 80.0],
            [9.0, 90.0],
            [10.0, 100.0],
        ])
        y_train = np.array([0, 1] * 5)

        X_test = np.array([
            [10000.0, 100000.0],
            [20000.0, 200000.0],
        ])
        y_test = np.array([0, 1])

        model = ModelTrainer._train_model(
            X_train,
            y_train,
            X_test,
            y_test,
            "Test Model",
        )

        scaler = model.named_steps["scaler"]

        np.testing.assert_allclose(
            scaler.mean_,
            X_train.mean(axis=0),
        )

        self.assertFalse(
            np.allclose(
                scaler.mean_,
                np.vstack((X_train, X_test)).mean(axis=0),
            )
        )

    def test_trained_model_is_a_pipeline(self):
        X_train = np.random.default_rng(42).normal(size=(60, 4))
        y_train = np.array([0, 1] * 30)

        X_test = np.random.default_rng(43).normal(size=(20, 4))
        y_test = np.array([0, 1] * 10)

        model = ModelTrainer._train_model(
            X_train,
            y_train,
            X_test,
            y_test,
            "Test Model",
        )

        self.assertIsInstance(model, Pipeline)
        self.assertIn("scaler", model.named_steps)
        self.assertIn("classifier", model.named_steps)

    def test_pipeline_returns_valid_probabilities(self):
        X_train = np.random.default_rng(42).normal(size=(60, 4))
        y_train = np.array([0, 1] * 30)

        X_test = np.random.default_rng(43).normal(size=(20, 4))
        y_test = np.array([0, 1] * 10)

        model = ModelTrainer._train_model(
            X_train,
            y_train,
            X_test,
            y_test,
            "Test Model",
        )

        probabilities = model.predict_proba(X_test)

        self.assertEqual(probabilities.shape, (20, 2))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue((probabilities >= 0).all())
        self.assertTrue((probabilities <= 1).all())

    def test_training_saves_three_pipelines_to_temporary_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = ModelTrainer(
                n_synthetic=1000,
                model_dir=directory,
            )

            results = trainer.train()

            expected_files = {
                "heart_disease_model.pkl",
                "diabetes_model.pkl",
                "stroke_model.pkl",
            }

            self.assertEqual(set(os.listdir(directory)), expected_files)
            self.assertEqual(set(results), {
                "heart_disease",
                "diabetes",
                "stroke",
            })

            for filename in expected_files:
                path = os.path.join(directory, filename)

                with open(path, "rb") as file:
                    model = pickle.load(file)

                self.assertIsInstance(model, Pipeline)
                self.assertIn("scaler", model.named_steps)
                self.assertIn("classifier", model.named_steps)

    def test_predictor_accepts_pipeline_models(self):
        patient = PatientData(
            patient_id="PIPELINE_TEST",
            name="Test Patient",
            age=42,
            gender=1,
            blood_pressure=122,
            heart_rate=74,
            blood_sugar=96,
            cholesterol=184,
            creatinine=0.9,
            hba1c=5.4,
            bmi=23.5,
            smoking=0,
            exercise_hours=4,
            alcohol_units=1,
            stress_level=3,
            sleep_hours=7.5,
            family_history=0,
            chest_pain=0,
            shortness_breath=0,
            fatigue=0,
        )

        feature_sets = {
            "heart": HEART_DISEASE_FEATURES,
            "diabetes": DIABETES_FEATURES,
            "stroke": STROKE_FEATURES,
        }

        rng = np.random.default_rng(42)

        with tempfile.TemporaryDirectory() as directory:
            for key, features in feature_sets.items():
                pipeline = Pipeline([
                    ("scaler", __import__(
                        "sklearn.preprocessing",
                        fromlist=["StandardScaler"],
                    ).StandardScaler()),
                    ("classifier", __import__(
                        "sklearn.ensemble",
                        fromlist=["RandomForestClassifier"],
                    ).RandomForestClassifier(
                        n_estimators=10,
                        random_state=42,
                    )),
                ])

                X = rng.normal(size=(60, len(features)))
                y = np.array([0, 1] * 30)
                pipeline.fit(X, y)

                filename = AIPredictor.MODEL_FILES[key]

                with open(os.path.join(directory, filename), "wb") as file:
                    pickle.dump(pipeline, file)

            with patch("modules.ai_predictor.MODELS_DIR", directory):
                predictor = AIPredictor()
                report = predictor.predict(patient)

        for field in (
            "heart_disease_prob",
            "diabetes_prob",
            "stroke_prob",
        ):
            value = getattr(report, field)
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_synthetic_generator_rejects_invalid_row_counts(self):
        invalid_values = [0, -1, 1.5, True, False, "100"]

        for value in invalid_values:
            with self.subTest(n=value), self.assertRaises(ValueError):
                _generate_synthetic(n=value)


if __name__ == "__main__":
    unittest.main()
