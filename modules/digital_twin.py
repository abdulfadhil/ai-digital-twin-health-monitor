from __future__ import annotations

import copy
import json
import math
from datetime import datetime
from typing import Any, ClassVar

from config import (
    HEALTH_SCORE_WEIGHTS,
    IDEAL_RANGES,
    NORMAL_RANGES,
    RISK_LABELS,
    RISK_THRESHOLDS,
)
from modules.data_collector import PatientData


class DigitalTwin:
    """Maintain a virtual representation of a patient's health data."""

    BINARY_FIELDS: ClassVar[set[str]] = {
        "smoking",
        "family_history",
        "chest_pain",
        "shortness_breath",
        "fatigue",
        "gender",
    }

    def __init__(self, patient: PatientData):
        if not isinstance(patient, PatientData):
            raise TypeError("patient must be a PatientData instance")

        self.patient_id: str = patient.patient_id
        self.name: str = patient.name
        self.current: PatientData = copy.deepcopy(patient)
        self.history: list[dict[str, Any]] = []

        self._record_snapshot("initial")

    def _record_snapshot(self, event: str = "update") -> None:
        """Record an independent snapshot of the current patient state."""
        snapshot = self.current.to_dict()
        snapshot["event"] = event
        snapshot["timestamp"] = datetime.now().isoformat()
        snapshot["health_score"] = self.health_score()

        self.history.append(snapshot)

    def update(
        self,
        new_data: PatientData,
        event: str = "update",
    ) -> None:
        """Replace current patient data and record a snapshot."""
        if not isinstance(new_data, PatientData):
            raise TypeError("new_data must be a PatientData instance")

        self.current = copy.deepcopy(new_data)
        self.current.patient_id = self.patient_id
        self.current.name = self.name

        self._record_snapshot(event)

    def health_score(
        self,
        patient: PatientData | None = None,
    ) -> float:
        """
        Calculate a composite health score between 0 and 100.

        Each feature contributes its configured weight multiplied
        by a component score between 0 and 1.

        Invalid or non-finite measurements are excluded.
        """
        patient_data = patient if patient is not None else self.current

        if not isinstance(patient_data, PatientData):
            raise TypeError("patient must be a PatientData instance")

        data = patient_data.to_dict()

        total_weight = 0.0
        total_score = 0.0

        for feature, configured_weight in HEALTH_SCORE_WEIGHTS.items():
            value = data.get(feature)

            if value is None:
                continue

            try:
                numeric_value = float(value)
                weight = float(configured_weight)
            except (TypeError, ValueError, OverflowError):
                continue

            if not math.isfinite(numeric_value):
                continue

            if not math.isfinite(weight) or weight <= 0:
                continue

            component = self._component_score(
                feature,
                numeric_value,
            )

            total_score += weight * component
            total_weight += weight

        if total_weight == 0:
            return 50.0

        score = (total_score / total_weight) * 100

        return round(max(0.0, min(100.0, score)), 2)

    @staticmethod
    def _component_score(feature: str, value: float) -> float:
        """Calculate a component score based on its ideal range."""
        if not math.isfinite(value):
            return 0.0

        ideal = IDEAL_RANGES.get(feature)

        if ideal is None:
            return 0.5

        lower_ideal, upper_ideal = ideal

        if lower_ideal == upper_ideal:
            return 1.0 if value == lower_ideal else 0.0

        if lower_ideal <= value <= upper_ideal:
            return 1.0

        normal = NORMAL_RANGES.get(
            feature,
            (lower_ideal - 50, upper_ideal + 50),
        )

        lower_normal, upper_normal = normal

        if value < lower_ideal:
            span = max(lower_ideal - lower_normal, 1e-9)
            score = 1.0 - (lower_ideal - value) / span
        else:
            span = max(upper_normal - upper_ideal, 1e-9)
            score = 1.0 - (value - upper_ideal) / span

        return max(0.0, min(1.0, score))

    @staticmethod
    def risk_level(probability: float) -> str:
        """Classify a risk probability using configured thresholds."""
        if isinstance(probability, bool):
            raise TypeError(
                "Risk probability must be a finite number"
            )

        try:
            probability = float(probability)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "Risk probability must be a finite number"
            ) from None

        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(
                "Risk probability must be between 0 and 1"
            )

        if probability < RISK_THRESHOLDS["low"]:
            return RISK_LABELS["low"]

        if probability < RISK_THRESHOLDS["moderate"]:
            return RISK_LABELS["moderate"]

        if probability < RISK_THRESHOLDS["high"]:
            return RISK_LABELS["high"]

        return RISK_LABELS["critical"]

    def clone_with_changes(self, changes: dict) -> PatientData:
        """
        Return a modified copy of the current patient data.

        Numeric fields use delta values.
        Binary fields use absolute values restricted to 0 or 1.
        Unknown and non-modifiable fields are ignored.
        """
        if not isinstance(changes, dict):
            raise TypeError("changes must be a dictionary")

        clone = copy.deepcopy(self.current)

        for key, delta in changes.items():
            if key in self.BINARY_FIELDS:
                if isinstance(delta, bool):
                    new_value = int(delta)
                elif isinstance(delta, int) and delta in (0, 1):
                    new_value = delta
                else:
                    raise ValueError(f"{key} must be either 0 or 1")

                setattr(clone, key, new_value)
                continue

            if key not in NORMAL_RANGES:
                continue

            current_value = getattr(clone, key, None)

            try:
                numeric_delta = float(delta)
                numeric_current = float(current_value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(
                    f"{key} must have a numeric value"
                ) from None

            if (
                not math.isfinite(numeric_delta)
                or not math.isfinite(numeric_current)
            ):
                raise ValueError(
                    f"{key} must contain finite numeric values"
                )

            lower, upper = NORMAL_RANGES[key]

            new_value = numeric_current + numeric_delta
            new_value = max(lower, min(upper, new_value))

            setattr(clone, key, new_value)

        return clone

    def summary(self) -> dict:
        """Return a summary of the current digital twin."""
        return {
            "patient_id": self.patient_id,
            "name": self.name,
            "snapshots": len(self.history),
            "health_score": self.health_score(),
            "last_updated": (
                self.history[-1].get("timestamp")
                if self.history
                else None
            ),
        }

    def trend(self, metric: str = "health_score") -> list[float]:
        """Return historical values for a specified metric."""
        return [
            snapshot.get(metric, 0.0)
            for snapshot in self.history
        ]

    def to_json(self) -> str:
        """Serialize the digital twin into JSON."""
        return json.dumps(
            {
                "patient_id": self.patient_id,
                "name": self.name,
                "current": self.current.to_dict(),
                "history": self.history,
            },
            indent=2,
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, json_str: str) -> DigitalTwin:
        """Restore a digital twin from a JSON string."""
        if not isinstance(json_str, str):
            raise TypeError("json_str must be a string")

        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError("Invalid digital twin JSON") from exc

        if not isinstance(data, dict):
            raise TypeError(
                "Digital twin JSON must contain an object"
            )

        current_data = data.get("current")

        if not isinstance(current_data, dict):
            raise TypeError(
                "Digital twin JSON must contain valid current patient data"
            )

        history = data.get("history")

        if history is not None:
            if not isinstance(history, list):
                raise TypeError(
                    "Digital twin history must be a list"
                )

            if not all(isinstance(item, dict) for item in history):
                raise TypeError(
                    "Every history snapshot must be an object"
                )

        from modules.data_collector import DataCollector

        patient = DataCollector.from_dict(current_data)
        twin = cls(patient)

        if history is not None:
            twin.history = history

        return twin
