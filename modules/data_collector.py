from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional

from config import NORMAL_RANGES, PATIENT_ID_PREFIX


# PatientData dataclass
@dataclass
class PatientData:
    # Demographics
    patient_id:        str   = ""
    name:              str   = "Unknown"
    age:               float = 0.0
    gender:            int   = 0         # 0=Female, 1=Male

    # Vitals
    blood_pressure:    float = 120.0     # systolic mmHg
    heart_rate:        float = 72.0      # bpm
    blood_sugar:       float = 90.0      # mg/dL

    # Biochemistry
    cholesterol:       float = 180.0     # mg/dL
    creatinine:        float = 1.0       # mg/dL
    hba1c:             float = 5.5       # %

    # Anthropometric
    bmi:               float = 22.0

    # Lifestyle
    smoking:           int   = 0         # 0/1
    exercise_hours:    float = 3.0       # hrs/week
    alcohol_units:     float = 2.0       # units/week
    stress_level:      float = 3.0       # 1-10
    sleep_hours:       float = 7.0       # hrs/night

    # Medical history
    family_history:    int   = 0         # 0/1
    chest_pain:        int   = 0         # 0/1
    shortness_breath:  int   = 0         # 0/1
    fatigue:           int   = 0         # 0/1

    # Metadata
    timestamp:         str   = field(default_factory=lambda: datetime.now().isoformat())
    validation_errors: list  = field(default_factory=list, repr=False)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("validation_errors", None)
        return d

    def feature_vector(self, feature_list: list) -> list:
        d = self.to_dict()
        return [float(d.get(f, 0.0)) for f in feature_list]

    def is_valid(self) -> bool:
        return len(self.validation_errors) == 0

    def validate(self) -> "PatientData":
        errors = []
        for field_name, (lo, hi) in NORMAL_RANGES.items():
            val = getattr(self, field_name, None)
            if val is None:
                continue
            try:
                numeric_value = float(val)
            except (TypeError, ValueError):
                errors.append(f"{field_name} must be a number")
                continue
            if not math.isfinite(numeric_value) or not lo <= numeric_value <= hi:
                errors.append(
                    f"{field_name} = {val} is outside acceptable range [{lo}, {hi}]"
                )
        self.validation_errors = errors
        return self


# Interactive CLI collector
class DataCollector:
    """Collects patient data interactively from the command line."""

    _patient_counter = 1

    @classmethod
    def _next_id(cls) -> str:
        pid = f"{PATIENT_ID_PREFIX}{cls._patient_counter:04d}"
        cls._patient_counter += 1
        return pid

    @staticmethod
    def _prompt_float(label: str, default: float, lo: float, hi: float) -> float:
        while True:
            raw = input(f"  {label} [{default}]: ").strip()
            if raw == "":
                return default
            try:
                val = float(raw)
                if lo <= val <= hi:
                    return val
                print(f"      Please enter a value between {lo} and {hi}.")
            except ValueError:
                print("      Please enter a numeric value.")

    @staticmethod
    def _prompt_int(label: str, default: int, choices: list) -> int:
        while True:
            opts = "/".join(str(c) for c in choices)
            raw = input(f"  {label} [{default}] ({opts}): ").strip()
            if raw == "":
                return default
            try:
                val = int(raw)
                if val in choices:
                    return val
                print(f"      Choose one of: {opts}")
            except ValueError:
                print("      Please enter an integer.")

    @staticmethod
    def _prompt_str(label: str, default: str) -> str:
        raw = input(f"  {label} [{default}]: ").strip()
        return raw if raw else default

    def collect(self) -> PatientData:
        """Walk the user through entering all patient parameters."""
        print()
        print("  PATIENT DATA ENTRY")
        print()

        pid  = self._next_id()
        name = self._prompt_str("Patient name", "Anonymous")

        print("\n . Demographics ")
        age    = self._prompt_float("Age (years)",      30, *NORMAL_RANGES["age"])
        gender = self._prompt_int("Gender (0=F, 1=M)",   1, [0, 1])

        print("\n . Vitals ")
        bp  = self._prompt_float("Systolic Blood Pressure (mmHg)", 120, *NORMAL_RANGES["blood_pressure"])
        hr  = self._prompt_float("Heart Rate (bpm)",                72, *NORMAL_RANGES["heart_rate"])
        bs  = self._prompt_float("Fasting Blood Sugar (mg/dL)",     90, *NORMAL_RANGES["blood_sugar"])

        print("\n . Lab Values ")
        chol = self._prompt_float("Total Cholesterol (mg/dL)", 180, *NORMAL_RANGES["cholesterol"])
        crea = self._prompt_float("Creatinine (mg/dL)",          1, *NORMAL_RANGES["creatinine"])
        hba  = self._prompt_float("HbA1c (%)",                 5.5, *NORMAL_RANGES["hba1c"])

        print("\n . Anthropometric ")
        bmi  = self._prompt_float("BMI",                        22, *NORMAL_RANGES["bmi"])

        print("\n . Lifestyle ")
        smk  = self._prompt_int("Smoking (0=No, 1=Yes)",          0, [0, 1])
        exr  = self._prompt_float("Exercise hours / week",          3, *NORMAL_RANGES["exercise_hours"])
        alc  = self._prompt_float("Alcohol units / week",           2, *NORMAL_RANGES["alcohol_units"])
        strs = self._prompt_float("Stress level (1-10)",            3, *NORMAL_RANGES["stress_level"])
        slp  = self._prompt_float("Sleep hours / night",            7, *NORMAL_RANGES["sleep_hours"])

        print("\n . Medical History ")
        fhx  = self._prompt_int("Family history of CVD (0/1)",    0, [0, 1])
        cp   = self._prompt_int("Chest pain (0/1)",               0, [0, 1])
        sb   = self._prompt_int("Shortness of breath (0/1)",      0, [0, 1])
        fat  = self._prompt_int("Fatigue (0/1)",                  0, [0, 1])

        patient = PatientData(
            patient_id       = pid,
            name             = name,
            age              = age,
            gender           = gender,
            blood_pressure   = bp,
            heart_rate       = hr,
            blood_sugar      = bs,
            cholesterol      = chol,
            creatinine       = crea,
            hba1c            = hba,
            bmi              = bmi,
            smoking          = smk,
            exercise_hours   = exr,
            alcohol_units    = alc,
            stress_level     = strs,
            sleep_hours      = slp,
            family_history   = fhx,
            chest_pain       = cp,
            shortness_breath = sb,
            fatigue          = fat,
        )
        patient.validate()

        if not patient.is_valid():
            print("\n    Validation warnings:")
            for err in patient.validation_errors:
                print(f"     • {err}")

        print(f"\n    Patient {pid} ({name}) recorded.")
        return patient

    @staticmethod
    def from_dict(row: dict) -> PatientData:
        """Build a PatientData from a CSV/dict row (batch processing)."""
        def _get(k, default=0.0):
            v = row.get(k)
            if v is None or v == "":
                return float(default)
            value = float(v)
            if not math.isfinite(value):
                raise ValueError(f"{k} must be a finite number")
            return value

        pid = row.get("patient_id") or DataCollector._next_id()
        p = PatientData(
            patient_id       = str(pid),
            name             = str(row.get("name", "Unknown")),
            age              = _get("age", 30),
            gender           = int(_get("gender", 1)),
            blood_pressure   = _get("blood_pressure", 120),
            heart_rate       = _get("heart_rate", 72),
            blood_sugar      = _get("blood_sugar", 90),
            cholesterol      = _get("cholesterol", 180),
            creatinine       = _get("creatinine", 1.0),
            hba1c            = _get("hba1c", 5.5),
            bmi              = _get("bmi", 22),
            smoking          = int(_get("smoking", 0)),
            exercise_hours   = _get("exercise_hours", 3),
            alcohol_units    = _get("alcohol_units", 2),
            stress_level     = _get("stress_level", 3),
            sleep_hours      = _get("sleep_hours", 7),
            family_history   = int(_get("family_history", 0)),
            chest_pain       = int(_get("chest_pain", 0)),
            shortness_breath = int(_get("shortness_breath", 0)),
            fatigue          = int(_get("fatigue", 0)),
        )
        p.validate()
        return p
