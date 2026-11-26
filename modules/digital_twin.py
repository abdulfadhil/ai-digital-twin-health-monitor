from __future__ import annotations

import copy
import json
from datetime import datetime
from typing import List, Dict, Optional

from config import (
    HEALTH_SCORE_WEIGHTS, IDEAL_RANGES, NORMAL_RANGES,
    RISK_THRESHOLDS, RISK_LABELS
)
from modules.data_collector import PatientData


# DigitalTwin
class DigitalTwin:
    """
    Virtual replica of a patient.

    Responsibilities
    ----------------
    - Store and update the patient's latest data snapshot.
    - Maintain a time-ordered history of snapshots.
    - Compute a composite health score (0 to 100).
    - Expose helpers for creating modified "what-if" clones.
    """

    def __init__(self, patient: PatientData):
        self.patient_id: str  = patient.patient_id
        self.name:        str  = patient.name
        self.current:     PatientData = copy.deepcopy(patient)
        self.history:     List[Dict]  = []
        self._record_snapshot("initial")

    def _record_snapshot(self, event: str = "update") -> None:
        snap = self.current.to_dict()
        snap["event"]     = event
        snap["timestamp"] = datetime.now().isoformat()
        snap["health_score"] = self.health_score()
        self.history.append(snap)

    def update(self, new_data: PatientData, event: str = "update") -> None:
        """Replace current data with new_data and record a snapshot."""
        self.current = copy.deepcopy(new_data)
        self.current.patient_id = self.patient_id   # keep original ID
        self.current.name       = self.name
        self._record_snapshot(event)

    def health_score(self, patient: Optional[PatientData] = None) -> float:
        """
        Compute a composite health score in [0, 100].

        Each feature contributes its weight × a 0 to 1 component score
        derived from how close the value is to its ideal range.
        """
        p = patient or self.current
        d = p.to_dict()
        total_weight = 0.0
        total_score  = 0.0

        for feature, weight in HEALTH_SCORE_WEIGHTS.items():
            val = d.get(feature)
            if val is None:
                continue
            component = self._component_score(feature, float(val))
            total_score  += weight * component
            total_weight += weight

        if total_weight == 0:
            return 50.0
        return round((total_score / total_weight) * 100, 2)

    @staticmethod
    def _component_score(feature: str, value: float) -> float:
        """Return 1.0 if value is inside ideal range, decaying to 0 outside."""
        ideal = IDEAL_RANGES.get(feature)
        if ideal is None:
            return 0.5

        lo_ideal, hi_ideal = ideal

        # Binary features (smoking)
        if lo_ideal == hi_ideal:
            return 1.0 if value == lo_ideal else 0.0

        if lo_ideal <= value <= hi_ideal:
            return 1.0

        normal = NORMAL_RANGES.get(feature, (lo_ideal - 50, hi_ideal + 50))
        lo_norm, hi_norm = normal

        if value < lo_ideal:
            span = max(lo_ideal - lo_norm, 1e-9)
            return max(0.0, 1.0 - (lo_ideal - value) / span)
        else:
            span = max(hi_norm - hi_ideal, 1e-9)
            return max(0.0, 1.0 - (value - hi_ideal) / span)

    @staticmethod
    def risk_level(probability: float) -> str:
        if probability < RISK_THRESHOLDS["low"]:
            return RISK_LABELS["low"]
        if probability < RISK_THRESHOLDS["moderate"]:
            return RISK_LABELS["moderate"]
        if probability < RISK_THRESHOLDS["high"]:
            return RISK_LABELS["high"]
        return RISK_LABELS["critical"]

    def clone_with_changes(self, changes: dict) -> PatientData:
        """
        Return a modified copy of current patient data.
        Changes are *deltas* for numeric fields, or absolute values
        when the key maps to a binary flag (smoking, family_history and related values).
        """
        clone = copy.deepcopy(self.current)
        d = clone.to_dict()

        binary_flags = {"smoking", "family_history", "chest_pain",
                        "shortness_breath", "fatigue", "gender"}

        for key, delta in changes.items():
            if not hasattr(clone, key):
                continue
            current_val = getattr(clone, key)
            if key in binary_flags:
                # treat as absolute assignment (0 or 1)
                new_val = max(0, min(1, int(delta)))
            else:
                new_val = current_val + delta
                # clamp to NORMAL_RANGES
                lo, hi = NORMAL_RANGES.get(key, (-1e9, 1e9))
                new_val = max(lo, min(hi, new_val))
            setattr(clone, key, new_val)

        return clone

    def summary(self) -> Dict:
        return {
            "patient_id":   self.patient_id,
            "name":         self.name,
            "snapshots":    len(self.history),
            "health_score": self.health_score(),
            "last_updated": self.history[-1]["timestamp"] if self.history else None,
        }

    def trend(self, metric: str = "health_score") -> List[float]:
        """Return historical values for a given metric key."""
        return [snap.get(metric, 0.0) for snap in self.history]

    def to_json(self) -> str:
        return json.dumps({
            "patient_id": self.patient_id,
            "name":       self.name,
            "current":    self.current.to_dict(),
            "history":    self.history,
        }, indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "DigitalTwin":
        data = json.loads(json_str)
        from modules.data_collector import DataCollector
        p = DataCollector.from_dict(data["current"])
        twin = cls(p)
        twin.history = data.get("history", twin.history)
        return twin
