from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field
from typing import Optional, Dict

import numpy as np
import pandas as pd

from config import (
    MODELS_DIR,
    HEART_DISEASE_FEATURES,
    DIABETES_FEATURES,
    STROKE_FEATURES,
    RISK_THRESHOLDS,
    RISK_LABELS,
)
from modules.data_collector import PatientData
from modules.digital_twin import DigitalTwin


# RiskReport
@dataclass
class RiskReport:
    patient_id:          str   = ""
    heart_disease_prob:  float = 0.0
    diabetes_prob:       float = 0.0
    stroke_prob:         float = 0.0
    six_month_risk:      float = 0.0   # legacy field name for the combined risk indicator

    heart_disease_level: str  = "UNKNOWN"
    diabetes_level:      str  = "UNKNOWN"
    stroke_level:        str  = "UNKNOWN"
    six_month_level:     str  = "UNKNOWN"

    health_score:        float = 0.0
    recommendations:     list  = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "patient_id":         self.patient_id,
            "heart_disease_prob": round(self.heart_disease_prob * 100, 1),
            "diabetes_prob":      round(self.diabetes_prob      * 100, 1),
            "stroke_prob":        round(self.stroke_prob        * 100, 1),
            "six_month_risk":     round(self.six_month_risk     * 100, 1),
            "heart_disease_level":self.heart_disease_level,
            "diabetes_level":     self.diabetes_level,
            "stroke_level":       self.stroke_level,
            "six_month_level":    self.six_month_level,
            "health_score":       self.health_score,
            "recommendations":    self.recommendations,
        }

    def print_report(self) -> None:
        d = self.to_dict()
        print()
        print(f"  RISK REPORT  ·  Patient {d['patient_id']}")
        print()
        print(f"  Health Score          : {d['health_score']:.1f} / 100")
        print(f"  Heart Disease Risk    : {d['heart_disease_prob']:.1f}%  [{d['heart_disease_level']}]")
        print(f"  Diabetes Risk         : {d['diabetes_prob']:.1f}%  [{d['diabetes_level']}]")
        print(f"  Stroke Risk           : {d['stroke_prob']:.1f}%  [{d['stroke_level']}]")
        print(f"  Combined Risk Indicator: {d['six_month_risk']:.1f}%  [{d['six_month_level']}]")
        if d["recommendations"]:
            print("\n  Recommendations:")
            for r in d["recommendations"]:
                print(f"    • {r}")
        print()


# AIPredictor
class AIPredictor:
    """
    Loads saved sklearn / XGBoost models and a StandardScaler,
    then generates a RiskReport for a given PatientData.

    Falls back to heuristic estimation when model files are absent.
    """

    MODEL_FILES = {
        "heart":   "heart_disease_model.pkl",
        "diabetes":"diabetes_model.pkl",
        "stroke":  "stroke_model.pkl",
        "scaler":  "scaler.pkl",
    }

    def __init__(self):
        self.models: Dict[str, object] = {}
        self.scaler = None
        self._load_models()

    def _load_models(self) -> None:
        for key, filename in self.MODEL_FILES.items():
            path = os.path.join(MODELS_DIR, filename)
            if os.path.exists(path):
                try:
                    with open(path, "rb") as f:
                        obj = pickle.load(f)
                    if key == "scaler":
                        self.scaler = obj
                    else:
                        self.models[key] = obj
                except Exception as e:
                    print(f"    Could not load {filename}: {e}")

    @property
    def models_loaded(self) -> bool:
        return len(self.models) == 3

    @staticmethod
    def _extract(patient: PatientData, features: list) -> np.ndarray:
        return np.array(patient.feature_vector(features)).reshape(1, -1)

    def _predict_proba(self, model_key: str, X: np.ndarray) -> float:
        model = self.models.get(model_key)
        if model is None:
            return -1.0  # Sentinel value selects the heuristic.
        try:
            proba = model.predict_proba(X)[0]
            classes = list(getattr(model, "classes_", []))
            if 1 in classes:
                return float(proba[classes.index(1)])
            return float(proba[-1])
        except Exception:
            try:
                return float(model.predict(X)[0])
            except Exception:
                return -1.0

    def _prepare_features(self, model_key: str, patient: PatientData, features: list) -> np.ndarray:
        """Use a model's own preprocessing when it is stored in a pipeline.

        Older bundled models were trained on a shared scaler and remain
        supported for backward compatibility.
        """
        raw = self._extract(patient, features)
        model = self.models.get(model_key)
        if model is None or hasattr(model, "named_steps") or self.scaler is None:
            return raw
        from config import ALL_FEATURES
        try:
            all_values = pd.DataFrame([patient.feature_vector(ALL_FEATURES)], columns=ALL_FEATURES)
            scaled = self.scaler.transform(all_values)
            indexes = [ALL_FEATURES.index(feature) for feature in features]
            return scaled[:, indexes]
        except (TypeError, ValueError, AttributeError):
            return raw

    @staticmethod
    def _heuristic_heart(p: PatientData) -> float:
        score = 0.0
        if p.age > 55:          score += 0.15
        if p.cholesterol > 240: score += 0.15
        if p.blood_pressure > 140: score += 0.15
        if p.smoking:           score += 0.15
        if p.family_history:    score += 0.10
        if p.chest_pain:        score += 0.15
        if p.bmi > 30:          score += 0.05
        if p.stress_level > 7:  score += 0.05
        if p.exercise_hours < 1: score += 0.05
        return min(score, 0.99)

    @staticmethod
    def _heuristic_diabetes(p: PatientData) -> float:
        score = 0.0
        if p.blood_sugar > 126:  score += 0.20
        if p.hba1c > 6.5:        score += 0.20
        if p.bmi > 30:           score += 0.15
        if p.age > 45:           score += 0.10
        if p.family_history:     score += 0.10
        if p.exercise_hours < 1: score += 0.10
        if p.stress_level > 7:   score += 0.05
        if p.smoking:            score += 0.05
        return min(score, 0.99)

    @staticmethod
    def _heuristic_stroke(p: PatientData) -> float:
        score = 0.0
        if p.blood_pressure > 150: score += 0.20
        if p.age > 65:             score += 0.15
        if p.smoking:              score += 0.15
        if p.cholesterol > 240:    score += 0.10
        if p.bmi > 30:             score += 0.10
        if p.alcohol_units > 14:   score += 0.10
        if p.heart_rate > 100:     score += 0.10
        if p.stress_level > 7:     score += 0.05
        return min(score, 0.99)

    @staticmethod
    def _six_month_risk(hd: float, dm: float, st: float) -> float:
        """Return the project's weighted composite risk indicator.

        This is not a calibrated time-to-event or six-month clinical forecast.
        """
        return min(0.40 * hd + 0.35 * dm + 0.25 * st, 0.99)

    @staticmethod
    def _recommendations(p: PatientData, hd: float, dm: float, st: float) -> list:
        recs = []
        if p.smoking:
            recs.append("Consider a smoking-cessation plan with support from a qualified healthcare professional.")
        if p.bmi > 25:
            recs.append(f"Review your BMI ({p.bmi:.1f}) with a healthcare professional and discuss realistic health goals.")
        if p.blood_pressure > 130:
            recs.append("Discuss your blood-pressure readings with a qualified healthcare professional.")
        if p.cholesterol > 200:
            recs.append("Discuss your cholesterol results and possible next steps with a qualified healthcare professional.")
        if p.blood_sugar > 100 or p.hba1c > 5.7:
            recs.append("Discuss your blood-glucose and HbA1c results with a qualified healthcare professional.")
        if p.exercise_hours < 3:
            recs.append("Increase aerobic activity to ≥ 150 min/week (brisk walk, cycling).")
        if p.stress_level > 6:
            recs.append("Adopt stress-management practices: meditation, yoga, or therapy.")
        if p.sleep_hours < 6:
            recs.append("Aim for 7 to 9 hours of quality sleep per night.")
        if p.alcohol_units > 14:
            recs.append("If you drink, discuss alcohol use and appropriate limits with a healthcare professional.")
        if hd > 0.6:
            recs.append("The model's heart-disease estimate is elevated. Discuss it with a qualified clinician.")
        if dm > 0.6:
            recs.append("The model's diabetes estimate is elevated. Discuss appropriate testing with a qualified clinician.")
        if st > 0.6:
            recs.append("The model's stroke estimate is elevated. Discuss your risk factors with a qualified clinician.")
        if not recs:
            recs.append("Maintain current healthy lifestyle and attend routine check-ups.")
        return recs

    def predict(self, patient: PatientData, twin: Optional[DigitalTwin] = None) -> RiskReport:
        X_hd = self._prepare_features("heart", patient, HEART_DISEASE_FEATURES)
        X_dm = self._prepare_features("diabetes", patient, DIABETES_FEATURES)
        X_st = self._prepare_features("stroke", patient, STROKE_FEATURES)

        # Predictions
        hd = self._predict_proba("heart", X_hd)
        dm = self._predict_proba("diabetes", X_dm)
        st = self._predict_proba("stroke", X_st)

        # Heuristic fallback for any missing model
        if hd < 0: hd = self._heuristic_heart(patient)
        if dm < 0: dm = self._heuristic_diabetes(patient)
        if st < 0: st = self._heuristic_stroke(patient)

        six = self._six_month_risk(hd, dm, st)

        hs = twin.health_score() if twin else DigitalTwin(patient).health_score()

        report = RiskReport(
            patient_id          = patient.patient_id,
            heart_disease_prob  = hd,
            diabetes_prob       = dm,
            stroke_prob         = st,
            six_month_risk      = six,
            heart_disease_level = DigitalTwin.risk_level(hd),
            diabetes_level      = DigitalTwin.risk_level(dm),
            stroke_level        = DigitalTwin.risk_level(st),
            six_month_level     = DigitalTwin.risk_level(six),
            health_score        = hs,
            recommendations     = self._recommendations(patient, hd, dm, st),
        )
        return report
