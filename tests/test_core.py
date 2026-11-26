"""Small regression tests for the core health-monitoring workflow."""
import unittest

from modules.ai_predictor import AIPredictor
from modules.data_collector import PatientData
from modules.digital_twin import DigitalTwin
from modules.simulation_engine import SimulationEngine


class CoreWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.patient = PatientData(
            patient_id="DTTEST",
            name="Sample Patient",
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
        self.predictor = AIPredictor()

    def test_valid_patient_data_passes_validation(self):
        self.assertTrue(self.patient.validate().is_valid())

    def test_out_of_range_patient_data_is_rejected(self):
        self.patient.age = 150
        self.patient.validate()
        self.assertFalse(self.patient.is_valid())
        self.assertTrue(any("age" in error for error in self.patient.validation_errors))

    def test_non_finite_patient_data_is_rejected(self):
        self.patient.bmi = float("nan")
        self.patient.validate()
        self.assertFalse(self.patient.is_valid())
        self.assertTrue(any("bmi" in error for error in self.patient.validation_errors))

    def test_digital_twin_clone_does_not_change_original(self):
        twin = DigitalTwin(self.patient)
        modified = twin.clone_with_changes({"blood_pressure": -10, "smoking": 1})
        self.assertEqual(self.patient.blood_pressure, 122)
        self.assertEqual(modified.blood_pressure, 112)
        self.assertEqual(self.patient.smoking, 0)
        self.assertEqual(modified.smoking, 1)

    def test_predictor_returns_probabilities_in_valid_range(self):
        report = self.predictor.predict(self.patient, DigitalTwin(self.patient))
        for field in ("heart_disease_prob", "diabetes_prob", "stroke_prob", "six_month_risk"):
            value = getattr(report, field)
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_what_if_scenario_returns_comparison(self):
        twin = DigitalTwin(self.patient)
        result = SimulationEngine(twin, self.predictor).run_scenario(5)
        summary = result.summary()
        self.assertEqual(summary["scenario"], "Blood Pressure Control")
        self.assertIn("Δ_health_score", summary)

    def test_monte_carlo_returns_requested_sample_count(self):
        twin = DigitalTwin(self.patient)
        result = SimulationEngine(twin, self.predictor).monte_carlo(iterations=10)
        self.assertEqual(result.iterations, 10)
        self.assertEqual(len(result.hd), 10)
        self.assertEqual(len(result.dm), 10)
        self.assertEqual(len(result.st), 10)


if __name__ == "__main__":
    unittest.main()
