from __future__ import annotations

import copy
from typing import Dict, List

import numpy as np

from config import (
    SIMULATION_SCENARIOS,
    MONTE_CARLO_ITERATIONS,
    MONTE_CARLO_NOISE_STD,
    NORMAL_RANGES,
)
from modules.data_collector import PatientData
from modules.digital_twin import DigitalTwin
from modules.ai_predictor import AIPredictor, RiskReport


# SimulationResult
class ScenarioResult:
    def __init__(self, scenario_name: str, baseline: RiskReport, modified: RiskReport):
        self.name     = scenario_name
        self.baseline = baseline
        self.modified = modified

    def delta(self, attr: str) -> float:
        return getattr(self.modified, attr) - getattr(self.baseline, attr)

    def summary(self) -> dict:
        return {
            "scenario":             self.name,
            "Δ_heart_disease_prob": round(self.delta("heart_disease_prob") * 100, 2),
            "Δ_diabetes_prob":      round(self.delta("diabetes_prob")      * 100, 2),
            "Δ_stroke_prob":        round(self.delta("stroke_prob")        * 100, 2),
            "Δ_six_month_risk":     round(self.delta("six_month_risk")     * 100, 2),
            "Δ_health_score":       round(self.delta("health_score"),              2),
        }

    def print_summary(self) -> None:
        s = self.summary()
        print(f"\n  Scenario : {s['scenario']}")
        print(f"    ΔHeart Disease Risk  : {s['Δ_heart_disease_prob']:+.1f}%")
        print(f"    ΔDiabetes Risk       : {s['Δ_diabetes_prob']:+.1f}%")
        print(f"    ΔStroke Risk         : {s['Δ_stroke_prob']:+.1f}%")
        print(f"    Δ Combined Risk        : {s['Δ_six_month_risk']:+.1f}%")
        print(f"    ΔHealth Score        : {s['Δ_health_score']:+.1f}")


# MonteCarloResult
class MonteCarloResult:
    def __init__(
        self,
        scenario_name: str,
        iterations: int,
        hd_samples: np.ndarray,
        dm_samples: np.ndarray,
        st_samples: np.ndarray,
    ):
        self.name       = scenario_name
        self.iterations = iterations
        self.hd         = hd_samples
        self.dm         = dm_samples
        self.st         = st_samples

    def _stats(self, arr: np.ndarray) -> dict:
        return {
            "mean": float(np.mean(arr) * 100),
            "std":  float(np.std(arr)  * 100),
            "p5":   float(np.percentile(arr, 5)  * 100),
            "p95":  float(np.percentile(arr, 95) * 100),
        }

    def report(self) -> dict:
        return {
            "scenario":    self.name,
            "iterations":  self.iterations,
            "heart_disease": self._stats(self.hd),
            "diabetes":      self._stats(self.dm),
            "stroke":        self._stats(self.st),
        }

    def print_report(self) -> None:
        r = self.report()
        print(f"\n  Monte Carlo to {r['scenario']}  (n={r['iterations']})")
        for label, key in [("Heart Disease", "heart_disease"),
                            ("Diabetes",      "diabetes"),
                            ("Stroke",        "stroke")]:
            s = r[key]
            print(f"    {label:15s}: "
                  f"mean={s['mean']:.1f}%  "
                  f"±{s['std']:.1f}%  "
                  f"5th to 95th percentile range [{s['p5']:.1f}%, {s['p95']:.1f}%]")


# SimulationEngine
class SimulationEngine:
    """
    Runs what-if scenario analysis and Monte Carlo simulations.
    """

    def __init__(self, twin: DigitalTwin, predictor: AIPredictor):
        self.twin      = twin
        self.predictor = predictor

    def run_scenario(
        self,
        scenario_id: int,
        custom_changes: dict | None = None,
        custom_name:    str  | None = None,
    ) -> ScenarioResult:
        """
        Apply a named scenario (or custom changes) and compare to baseline.
        """
        if custom_changes is not None:
            changes = custom_changes
            name    = custom_name or "Custom"
        else:
            cfg     = SIMULATION_SCENARIOS.get(scenario_id, {})
            changes = cfg.get("changes", {})
            name    = cfg.get("name", f"Scenario {scenario_id}")

        baseline_report  = self.predictor.predict(self.twin.current, self.twin)
        modified_patient = self.twin.clone_with_changes(changes)
        modified_twin    = DigitalTwin(modified_patient)
        modified_report  = self.predictor.predict(modified_patient, modified_twin)

        return ScenarioResult(name, baseline_report, modified_report)

    def run_all_scenarios(self) -> List[ScenarioResult]:
        results = []
        for sid in SIMULATION_SCENARIOS:
            try:
                results.append(self.run_scenario(sid))
            except Exception as e:
                print(f"    Scenario {sid} failed: {e}")
        return results

    def monte_carlo(
        self,
        scenario_id: int = 7,
        iterations: int  = MONTE_CARLO_ITERATIONS,
        noise_std: float = MONTE_CARLO_NOISE_STD,
        custom_changes: dict | None = None,
    ) -> MonteCarloResult:
        """
        Perturb patient parameters with Gaussian noise and aggregate
        risk predictions over *iterations* trials.
        """
        cfg     = SIMULATION_SCENARIOS.get(scenario_id, {})
        changes = custom_changes or cfg.get("changes", {})
        name    = cfg.get("name", f"Scenario {scenario_id}")

        modified_base = self.twin.clone_with_changes(changes)
        base_dict     = modified_base.to_dict()

        numeric_keys = [
            k for k, v in NORMAL_RANGES.items()
            if k not in {"smoking", "gender", "family_history",
                         "chest_pain", "shortness_breath", "fatigue"}
        ]

        hd_arr, dm_arr, st_arr = [], [], []

        rng = np.random.default_rng(seed=42)

        for _ in range(iterations):
            perturbed = copy.deepcopy(modified_base)
            for key in numeric_keys:
                val = base_dict.get(key)
                if val is None:
                    continue
                lo, hi = NORMAL_RANGES[key]
                span    = hi - lo
                noise   = rng.normal(0, noise_std * span)
                new_val = float(val) + noise
                new_val = max(lo, min(hi, new_val))
                setattr(perturbed, key, new_val)

            report = self.predictor.predict(perturbed)
            hd_arr.append(report.heart_disease_prob)
            dm_arr.append(report.diabetes_prob)
            st_arr.append(report.stroke_prob)

        return MonteCarloResult(
            name,
            iterations,
            np.array(hd_arr),
            np.array(dm_arr),
            np.array(st_arr),
        )

    def best_intervention(self) -> ScenarioResult:
        """Return the scenario that produces the greatest health score gain."""
        results = self.run_all_scenarios()
        return max(results, key=lambda r: r.delta("health_score"))
