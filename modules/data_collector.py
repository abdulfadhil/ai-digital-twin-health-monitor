from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime

from config import NORMAL_RANGES, PATIENT_ID_PREFIX


@dataclass
class PatientData:
    """Store and validate patient health information."""

    # Demographics
    patient_id: str = ""
    name: str = "Unknown"
    age: float = 0.0
    gender: int = 0  # 0 = Female, 1 = Male

    # Vitals
    blood_pressure: float = 120.0  # Systolic mmHg
    heart_rate: float = 72.0  # bpm
    blood_sugar: float = 90.0  # mg/dL

    # Biochemistry
    cholesterol: float = 180.0  # mg/dL
    creatinine: float = 1.0  # mg/dL
    hba1c: float = 5.5  # %

    # Anthropometric
    bmi: float = 22.0

    # Lifestyle
    smoking: int = 0  # 0 = No, 1 = Yes
    exercise_hours: float = 3.0  # hours/week
    alcohol_units: float = 2.0  # units/week
    stress_level: float = 3.0  # 1-10
    sleep_hours: float = 7.0  # hours/night

    # Medical history
    family_history: int = 0  # 0/1
    chest_pain: int = 0  # 0/1
    shortness_breath: int = 0  # 0/1
    fatigue: int = 0  # 0/1

    # Metadata
    timestamp: str = field(
        default_factory=lambda: datetime.now().isoformat()
    )
    validation_errors: list[str] = field(
        default_factory=list,
        repr=False,
    )

    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("validation_errors", None)
        return data

    def feature_vector(self, feature_list: list[str]) -> list[float]:
        data = self.to_dict()
        return [
            float(data.get(feature, 0.0))
            for feature in feature_list
        ]

    def is_valid(self) -> bool:
        return len(self.validation_errors) == 0

    def validate(self) -> PatientData:
        errors = []

        for field_name, (lower, upper) in NORMAL_RANGES.items():
            value = getattr(self, field_name, None)

            if value is None:
                continue

            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                errors.append(f"{field_name} must be a number")
                continue

            if (
                not math.isfinite(numeric_value)
                or not lower <= numeric_value <= upper
            ):
                errors.append(
                    f"{field_name} = {value} is outside acceptable "
                    f"range [{lower}, {upper}]"
                )

        self.validation_errors = errors
        return self


class DataCollector:
    """Collect patient data interactively from the command line."""

    _patient_counter = 1

    @classmethod
    def _next_id(cls) -> str:
        patient_id = f"{PATIENT_ID_PREFIX}{cls._patient_counter:04d}"
        cls._patient_counter += 1
        return patient_id

    @staticmethod
    def _prompt_float(
        label: str,
        default: float,
        lower: float,
        upper: float,
    ) -> float:
        while True:
            raw = input(f"  {label} [{default}]: ").strip()

            if raw == "":
                return default

            try:
                value = float(raw)

                if lower <= value <= upper:
                    return value

                print(
                    f"      Please enter a value between "
                    f"{lower} and {upper}."
                )
            except ValueError:
                print("      Please enter a numeric value.")

    @staticmethod
    def _prompt_int(
        label: str,
        default: int,
        choices: list[int],
    ) -> int:
        while True:
            options = "/".join(str(choice) for choice in choices)
            raw = input(
                f"  {label} [{default}] ({options}): "
            ).strip()

            if raw == "":
                return default

            try:
                value = int(raw)

                if value in choices:
                    return value

                print(f"      Choose one of: {options}")
            except ValueError:
                print("      Please enter an integer.")

    @staticmethod
    def _prompt_str(label: str, default: str) -> str:
        raw = input(f"  {label} [{default}]: ").strip()
        return raw if raw else default

    def collect(self) -> PatientData:
        """Collect patient information through interactive prompts."""

        print()
        print("  PATIENT DATA ENTRY")
        print()

        patient_id = self._next_id()
        name = self._prompt_str("Patient name", "Anonymous")

        print("\n . Demographics ")
        age = self._prompt_float(
            "Age (years)", 30, *NORMAL_RANGES["age"]
        )
        gender = self._prompt_int("Gender (0=F, 1=M)", 1, [0, 1])

        print("\n . Vitals ")
        blood_pressure = self._prompt_float(
            "Systolic Blood Pressure (mmHg)",
            120,
            *NORMAL_RANGES["blood_pressure"],
        )
        heart_rate = self._prompt_float(
            "Heart Rate (bpm)",
            72,
            *NORMAL_RANGES["heart_rate"],
        )
        blood_sugar = self._prompt_float(
            "Fasting Blood Sugar (mg/dL)",
            90,
            *NORMAL_RANGES["blood_sugar"],
        )

        print("\n . Lab Values ")
        cholesterol = self._prompt_float(
            "Total Cholesterol (mg/dL)",
            180,
            *NORMAL_RANGES["cholesterol"],
        )
        creatinine = self._prompt_float(
            "Creatinine (mg/dL)",
            1,
            *NORMAL_RANGES["creatinine"],
        )
        hba1c = self._prompt_float(
            "HbA1c (%)",
            5.5,
            *NORMAL_RANGES["hba1c"],
        )

        print("\n . Anthropometric ")
        bmi = self._prompt_float(
            "BMI", 22, *NORMAL_RANGES["bmi"]
        )

        print("\n . Lifestyle ")
        smoking = self._prompt_int(
            "Smoking (0=No, 1=Yes)", 0, [0, 1]
        )
        exercise_hours = self._prompt_float(
            "Exercise hours / week",
            3,
            *NORMAL_RANGES["exercise_hours"],
        )
        alcohol_units = self._prompt_float(
            "Alcohol units / week",
            2,
            *NORMAL_RANGES["alcohol_units"],
        )
        stress_level = self._prompt_float(
            "Stress level (1-10)",
            3,
            *NORMAL_RANGES["stress_level"],
        )
        sleep_hours = self._prompt_float(
            "Sleep hours / night",
            7,
            *NORMAL_RANGES["sleep_hours"],
        )

        print("\n . Medical History ")
        family_history = self._prompt_int(
            "Family history of CVD (0/1)", 0, [0, 1]
        )
        chest_pain = self._prompt_int(
            "Chest pain (0/1)", 0, [0, 1]
        )
        shortness_breath = self._prompt_int(
            "Shortness of breath (0/1)", 0, [0, 1]
        )
        fatigue = self._prompt_int(
            "Fatigue (0/1)", 0, [0, 1]
        )

        patient = PatientData(
            patient_id=patient_id,
            name=name,
            age=age,
            gender=gender,
            blood_pressure=blood_pressure,
            heart_rate=heart_rate,
            blood_sugar=blood_sugar,
            cholesterol=cholesterol,
            creatinine=creatinine,
            hba1c=hba1c,
            bmi=bmi,
            smoking=smoking,
            exercise_hours=exercise_hours,
            alcohol_units=alcohol_units,
            stress_level=stress_level,
            sleep_hours=sleep_hours,
            family_history=family_history,
            chest_pain=chest_pain,
            shortness_breath=shortness_breath,
            fatigue=fatigue,
        )
        patient.validate()

        if not patient.is_valid():
            print("\n    Validation warnings:")
            for error in patient.validation_errors:
                print(f"     • {error}")

        print(f"\n    Patient {patient_id} ({name}) recorded.")
        return patient

    @staticmethod
    def from_dict(row: dict) -> PatientData:
        """Build a PatientData instance from a CSV or dictionary row."""

        def _get(key: str, default: float = 0.0) -> float:
            value = row.get(key)

            if value is None or value == "":
                return float(default)

            numeric_value = float(value)

            if not math.isfinite(numeric_value):
                raise ValueError(f"{key} must be a finite number")

            return numeric_value

        patient_id = row.get("patient_id") or DataCollector._next_id()

        patient = PatientData(
            patient_id=str(patient_id),
            name=str(row.get("name", "Unknown")),
            age=_get("age", 30),
            gender=int(_get("gender", 1)),
            blood_pressure=_get("blood_pressure", 120),
            heart_rate=_get("heart_rate", 72),
            blood_sugar=_get("blood_sugar", 90),
            cholesterol=_get("cholesterol", 180),
            creatinine=_get("creatinine", 1.0),
            hba1c=_get("hba1c", 5.5),
            bmi=_get("bmi", 22),
            smoking=int(_get("smoking", 0)),
            exercise_hours=_get("exercise_hours", 3),
            alcohol_units=_get("alcohol_units", 2),
            stress_level=_get("stress_level", 3),
            sleep_hours=_get("sleep_hours", 7),
            family_history=int(_get("family_history", 0)),
            chest_pain=int(_get("chest_pain", 0)),
            shortness_breath=int(_get("shortness_breath", 0)),
            fatigue=int(_get("fatigue", 0)),
        )

        patient.validate()
        return patient
