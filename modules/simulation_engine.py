from __future__ import annotations

import copy
import math
from numbers import Real
from typing import ClassVar

import numpy as np

from config import (
    MONTE_CARLO_ITERATIONS,
    MONTE_CARLO_NOISE_STD,
    NORMAL_RANGES,
    SIMULATION_SCENARIOS,
)
from modules.ai_predictor import AIPredictor, RiskReport
from modules.digital_twin import DigitalTwin


class ScenarioResult:
    """Store and summarize the results of a what-if scenario."""

    def __init__(
        self,
        scenario_name: str,
        baseline: RiskReport,
        modified: RiskReport,
    ):
        self.name = scenario_name
        self.baseline = baseline
        self.modified = modified

    def delta(self, attr: str) -> float:
        return getattr(self.modified, attr) - getattr(self.baseline, attr)

    def summary(self) -> dict:
        return {
            "scenario": self.name,
            "Δ_heart_disease_prob": round(
                self.delta("heart_disease_prob") * 100, 2
            ),
            "Δ_diabetes_prob": round(
                self.delta("diabetes_prob") * 100, 2
            ),
            "Δ_stroke_prob": round(
                self.delta("stroke_prob") * 100, 2
            ),
            "Δ_six_month_risk": round(
                self.delta("six_month_risk") * 100, 2
            ),
            "Δ_health_score": round(
                self.delta("health_score"), 2
            ),
        }

    def print_summary(self) -> None:
        summary = self.summary()

        print(f"\n  Scenario: {summary['scenario']}")
        print(
            f"    Delta Heart Disease Risk: "
            f"{summary['Δ_heart_disease_prob']:+.1f}%"
        )
        print(
            f"    Delta Diabetes Risk: "
            f"{summary['Δ_diabetes_prob']:+.1f}%"
        )
        print(
            f"    Delta Stroke Risk: "
            f"{summary['Δ_stroke_prob']:+.1f}%"
        )
        print(
            f"    Delta Combined Risk: "
            f"{summary['Δ_six_month_risk']:+.1f}%"
        )
        print(
            f"    Delta Health Score: "
            f"{summary['Δ_health_score']:+.1f}"
        )


class MonteCarloResult:
    """Store and summarize Monte Carlo simulation results."""

    def __init__(
        self,
        scenario_name: str,
        iterations: int,
        hd_samples: np.ndarray,
        dm_samples: np.ndarray,
        st_samples: np.ndarray,
    ):
        self.name = scenario_name
        self.iterations = iterations
        self.hd = hd_samples
        self.dm = dm_samples
        self.st = st_samples

    def _stats(self, arr: np.ndarray) -> dict:
        if arr.size == 0:
            raise ValueError(
                "Cannot calculate statistics from empty samples."
            )

        if not np.all(np.isfinite(arr)):
            raise ValueError(
                "Monte Carlo samples contain non-finite values."
            )

        return {
            "mean": float(np.mean(arr) * 100),
            "std": float(np.std(arr) * 100),
            "p5": float(np.percentile(arr, 5) * 100),
            "p95": float(np.percentile(arr, 95) * 100),
        }

    def report(self) -> dict:
        return {
            "scenario": self.name,
            "iterations": self.iterations,
            "heart_disease": self._stats(self.hd),
            "diabetes": self._stats(self.dm),
            "stroke": self._stats(self.st),
        }

    def print_report(self) -> None:
        report = self.report()

        print(
            f"\n  Monte Carlo: {report['scenario']} "
            f"(n={report['iterations']})"
        )

        for label, key in [
            ("Heart Disease", "heart_disease"),
            ("Diabetes", "diabetes"),
            ("Stroke", "stroke"),
        ]:
            stats = report[key]

            print(
                f"    {label:15s}: "
                f"mean={stats['mean']:.1f}%  "
                f"±{stats['std']:.1f}%  "
                f"5th–95th percentile range "
                f"[{stats['p5']:.1f}%, {stats['p95']:.1f}%]"
            )


class SimulationEngine:
    """Run what-if scenario analysis and Monte Carlo simulations."""

    BINARY_FIELDS: ClassVar[set[str]] = {
        "smoking",
        "gender",
        "family_history",
        "chest_pain",
        "shortness_breath",
        "fatigue",
    }

    def __init__(self, twin: DigitalTwin, predictor: AIPredictor):
        self.twin = twin
        self.predictor = predictor

    @staticmethod
    def _validate_changes(changes: dict) -> None:
        """Validate the structure of scenario changes."""

        if not isinstance(changes, dict):
            raise TypeError("Scenario changes must be a dictionary.")

    @staticmethod
    def _get_scenario(scenario_id: int) -> dict:
        """Retrieve and validate a configured simulation scenario."""

        config = SIMULATION_SCENARIOS.get(scenario_id)

        if config is None:
            raise ValueError(f"Unknown scenario ID: {scenario_id}")

        if not isinstance(config, dict):
            raise TypeError(
                f"Scenario {scenario_id} configuration must be a dictionary."
            )

        changes = config.get("changes", {})
        SimulationEngine._validate_changes(changes)

        return config

    def run_scenario(
        self,
        scenario_id: int,
        custom_changes: dict | None = None,
        custom_name: str | None = None,
    ) -> ScenarioResult:
        """Apply a scenario and compare its results with the baseline."""

        if custom_changes is not None:
            self._validate_changes(custom_changes)
            changes = custom_changes
            name = custom_name or "Custom"
        else:
            config = self._get_scenario(scenario_id)
            changes = config.get("changes", {})
            name = config.get("name", f"Scenario {scenario_id}")

        baseline_report = self.predictor.predict(
            self.twin.current,
            self.twin,
        )

        modified_patient = self.twin.clone_with_changes(changes)
        modified_twin = DigitalTwin(modified_patient)

        modified_report = self.predictor.predict(
            modified_patient,
            modified_twin,
        )

        return ScenarioResult(
            name,
            baseline_report,
            modified_report,
        )

    def run_all_scenarios(self) -> list[ScenarioResult]:
        results = []

        for scenario_id in SIMULATION_SCENARIOS:
            try:
                results.append(self.run_scenario(scenario_id))
            except Exception as exc:  # noqa: BLE001
                print(f"    Scenario {scenario_id} failed: {exc}")

        return results

    def monte_carlo(
        self,
        scenario_id: int = 7,
        iterations: int = MONTE_CARLO_ITERATIONS,
        noise_std: float = MONTE_CARLO_NOISE_STD,
        custom_changes: dict | None = None,
    ) -> MonteCarloResult:
        """
        Perturb patient parameters with Gaussian noise and aggregate
        risk predictions over the requested number of iterations.
        """

        if (
            isinstance(iterations, bool)
            or not isinstance(iterations, int)
            or iterations <= 0
        ):
            raise ValueError("Iterations must be a positive integer.")

        if (
            isinstance(noise_std, bool)
            or not isinstance(noise_std, Real)
            or not math.isfinite(noise_std)
            or noise_std < 0
        ):
            raise ValueError(
                "Noise standard deviation must be a finite, "
                "non-negative number."
            )

        if custom_changes is not None:
            self._validate_changes(custom_changes)
            changes = custom_changes
            name = "Custom"
        else:
            config = self._get_scenario(scenario_id)
            changes = config.get("changes", {})
            name = config.get("name", f"Scenario {scenario_id}")

        modified_base = self.twin.clone_with_changes(changes)
        base_data = modified_base.to_dict()

        numeric_keys = [
            key
            for key in NORMAL_RANGES
            if key not in self.BINARY_FIELDS
        ]

        for key in numeric_keys:
            lower, upper = NORMAL_RANGES[key]

            if (
                isinstance(lower, bool)
                or isinstance(upper, bool)
                or not isinstance(lower, Real)
                or not isinstance(upper, Real)
                or not math.isfinite(lower)
                or not math.isfinite(upper)
                or lower >= upper
            ):
                raise ValueError(
                    f"Invalid numeric range configured for '{key}'."
                )

        hd_samples = []
        dm_samples = []
        st_samples = []

        rng = np.random.default_rng(seed=42)

        for _ in range(iterations):
            perturbed = copy.deepcopy(modified_base)

            for key in numeric_keys:
                value = base_data.get(key)

                if value is None:
                    continue

                if (
                    isinstance(value, bool)
                    or not isinstance(value, Real)
                    or not math.isfinite(value)
                ):
                    raise ValueError(
                        f"Invalid numeric patient value for '{key}'."
                    )

                lower, upper = NORMAL_RANGES[key]
                span = upper - lower
                noise = rng.normal(0, noise_std * span)

                new_value = float(value) + noise
                new_value = max(lower, min(upper, new_value))

                setattr(perturbed, key, new_value)

            report = self.predictor.predict(perturbed)

            hd_samples.append(report.heart_disease_prob)
            dm_samples.append(report.diabetes_prob)
            st_samples.append(report.stroke_prob)

        return MonteCarloResult(
            name,
            iterations,
            np.array(hd_samples),
            np.array(dm_samples),
            np.array(st_samples),
        )

    def best_intervention(self) -> ScenarioResult:
        """Return the scenario with the greatest health-score improvement."""

        results = self.run_all_scenarios()

        if not results:
            raise RuntimeError(
                "No simulation scenarios completed successfully."
            )

        return max(
            results,
            key=lambda result: result.delta("health_score"),
        )
