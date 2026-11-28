"""Focused validation tests for simulation workflows."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from config import NORMAL_RANGES
from modules.data_collector import PatientData
from modules.digital_twin import DigitalTwin
from modules.simulation_engine import (
    MonteCarloResult,
    SimulationEngine,
)


class SimulationValidationTests(unittest.TestCase):
    def setUp(self):
        self.patient = PatientData(
            patient_id="DTSIMTEST",
            name="Simulation Test Patient",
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

        self.predictor = Mock()
        self.predictor.predict.return_value = SimpleNamespace(
            heart_disease_prob=0.20,
            diabetes_prob=0.15,
            stroke_prob=0.05,
            six_month_risk=0.14,
            health_score=78.0,
        )

        self.twin = DigitalTwin(self.patient)
        self.engine = SimulationEngine(self.twin, self.predictor)

    def test_scenario_changes_must_be_dictionary(self):
        invalid_values = [None, [], (), "invalid", 123]

        for value in invalid_values:
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.engine._validate_changes(value)

    def test_monte_carlo_rejects_invalid_iteration_counts(self):
        invalid_values = [0, -1, 1.5, True, "10", None]

        for value in invalid_values:
            with self.subTest(iterations=value), self.assertRaises(ValueError):
                self.engine.monte_carlo(iterations=value)

    def test_monte_carlo_rejects_invalid_noise_values(self):
        invalid_values = [
            -0.1,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            "0.1",
            None,
        ]

        for value in invalid_values:
            with self.subTest(noise_std=value), self.assertRaises(ValueError):
                self.engine.monte_carlo(
                    iterations=2,
                    noise_std=value,
                )

    def test_monte_carlo_accepts_zero_noise(self):
        result = self.engine.monte_carlo(
            iterations=3,
            noise_std=0,
        )

        self.assertEqual(result.iterations, 3)
        np.testing.assert_allclose(
            result.hd,
            [0.20, 0.20, 0.20],
        )

    def test_monte_carlo_rejects_invalid_numeric_ranges(self):
        invalid_ranges = [
            (100, 10),
            (10, 10),
            (float("nan"), 100),
            (10, float("inf")),
            (True, 100),
            (10, False),
        ]

        for invalid_range in invalid_ranges:
            with self.subTest(normal_range=invalid_range), patch.dict(
                NORMAL_RANGES,
                {"age": invalid_range},
            ), self.assertRaises(ValueError):
                self.engine.monte_carlo(iterations=1)

    def test_monte_carlo_rejects_non_numeric_patient_values(self):
        self.twin.current.age = float("nan")

        with self.assertRaises(ValueError):
            self.engine.monte_carlo(iterations=1)

    def test_monte_carlo_rejects_empty_custom_changes_structure(self):
        with self.assertRaises(TypeError):
            self.engine.monte_carlo(
                iterations=1,
                custom_changes=[],
            )

    def test_empty_custom_changes_are_respected_in_scenario(self):
        result = self.engine.run_scenario(
            scenario_id=999,
            custom_changes={},
        )

        self.assertEqual(result.name, "Custom")
        self.assertEqual(self.patient.blood_pressure, 122)

    def test_empty_custom_changes_are_respected_in_monte_carlo(self):
        result = self.engine.monte_carlo(
            scenario_id=999,
            iterations=3,
            custom_changes={},
        )

        self.assertEqual(result.name, "Custom")
        self.assertEqual(result.iterations, 3)

    def test_monte_carlo_does_not_modify_original_patient(self):
        original_data = self.patient.to_dict()

        self.engine.monte_carlo(iterations=5)

        self.assertEqual(self.patient.to_dict(), original_data)

    def test_monte_carlo_result_rejects_empty_samples(self):
        result = MonteCarloResult(
            "Test",
            0,
            np.array([]),
            np.array([0.2]),
            np.array([0.1]),
        )

        with self.assertRaises(ValueError):
            result.report()

    def test_monte_carlo_result_rejects_non_finite_samples(self):
        invalid_samples = [
            np.array([0.2, float("nan")]),
            np.array([0.2, float("inf")]),
            np.array([0.2, float("-inf")]),
        ]

        for samples in invalid_samples:
            with self.subTest(samples=samples):
                result = MonteCarloResult(
                    "Test",
                    2,
                    samples,
                    np.array([0.2, 0.3]),
                    np.array([0.1, 0.2]),
                )

                with self.assertRaises(ValueError):
                    result.report()

    def test_digital_twin_rejects_invalid_binary_changes(self):
        invalid_values = [-1, 2, 0.5, 1.0, "1", None]

        for value in invalid_values:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.twin.clone_with_changes({"smoking": value})

    def test_digital_twin_accepts_valid_binary_changes(self):
        for value in (0, 1, False, True):
            with self.subTest(value=value):
                result = self.twin.clone_with_changes({"smoking": value})
                self.assertEqual(result.smoking, int(value))

    def test_digital_twin_rejects_boolean_risk_probability(self):
        for value in (True, False):
            with self.subTest(value=value), self.assertRaises(TypeError):
                DigitalTwin.risk_level(value)

    def test_digital_twin_excludes_non_finite_health_measurements(self):
        self.twin.current.age = float("nan")

        score = self.twin.health_score()

        self.assertTrue(np.isfinite(score))
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 100)


if __name__ == "__main__":
    unittest.main()
