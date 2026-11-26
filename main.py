#!/usr/bin/env python3
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SIMULATION_SCENARIOS
from modules.data_collector import DataCollector
from modules.digital_twin import DigitalTwin
from modules.ai_predictor import AIPredictor
from modules.simulation_engine import SimulationEngine
from modules.dashboard import Dashboard
from utils.helpers import (
    print_banner, print_menu, risk_color_label,
    probability_bar, section_header, confirm,
)


# Application state
class App:
    def __init__(self):
        self.collector = DataCollector()
        self.predictor = AIPredictor()
        self.twin:   DigitalTwin  | None = None
        self.report                       = None

        if not self.predictor.models_loaded:
            print("\n    Trained models not found.")
            self._offer_train()

    def _offer_train(self) -> None:
        print("  Would you like to train models now? (y/n): ", end="")
        if input().strip().lower() == "y":
            self._train_models()
        else:
            print("    Heuristic predictions will be used instead.")

    def _enter_patient(self) -> None:
        section_header("New Patient Data Entry")
        patient    = self.collector.collect()
        self.twin  = DigitalTwin(patient)
        self.report = None
        print(f"\n  Health Score: {self.twin.health_score():.1f} / 100")

    def _run_prediction(self) -> None:
        if self.twin is None:
            print("    No patient loaded. Please enter patient data first.")
            return
        section_header("AI Risk Prediction")
        self.report = self.predictor.predict(self.twin.current, self.twin)
        self.report.print_report()

    def _run_simulation(self) -> None:
        if self.twin is None:
            print("    No patient loaded.")
            return
        section_header("Scenario Simulation")
        engine = SimulationEngine(self.twin, self.predictor)

        print("\n  Available scenarios:")
        for sid, cfg in SIMULATION_SCENARIOS.items():
            print(f"    [{sid}] {cfg['name']}")
        print("    [0] Run ALL scenarios\n")

        raw = input("  Select scenario (0-7): ").strip()
        sid = int(raw) if raw.isdigit() else 0

        if sid == 0:
            results = engine.run_all_scenarios()
            print("\nScenario Comparison")
            for r in results:
                r.print_summary()
        else:
            result = engine.run_scenario(sid)
            result.print_summary()

    def _monte_carlo(self) -> None:
        if self.twin is None:
            print("    No patient loaded.")
            return
        section_header("Monte Carlo Analysis")
        engine = SimulationEngine(self.twin, self.predictor)

        print("  Scenario for Monte Carlo (default=7 Optimal Lifestyle): ", end="")
        raw = input().strip()
        sid = int(raw) if raw.isdigit() and raw != "0" else 7

        print("  Iterations (default=1000): ", end="")
        raw2 = input().strip()
        iters = int(raw2) if raw2.isdigit() else 1000

        print(f"\n  Running {iters} iterations...")
        mc = engine.monte_carlo(scenario_id=sid, iterations=iters)
        mc.print_report()

    def _generate_charts(self) -> None:
        if self.twin is None:
            print("    No patient loaded.")
            return
        if self.report is None:
            print("    Running prediction first...")
            self.report = self.predictor.predict(self.twin.current, self.twin)

        section_header("Generating Dashboard Charts")
        engine  = SimulationEngine(self.twin, self.predictor)
        results = engine.run_all_scenarios()
        mc      = engine.monte_carlo()

        dash_path = Dashboard.generate_dashboard(self.report, self.twin)
        sim_path  = Dashboard.generate_simulation(
            results, mc, patient_id=self.twin.patient_id
        )
        print(f"\n    Dashboard: {dash_path}")
        print(f"    Simulation: {sim_path}")

    def _view_history(self) -> None:
        if self.twin is None:
            print("    No patient loaded.")
            return
        section_header("Patient History")
        for i, snap in enumerate(self.twin.history):
            print(f"  [{i + 1}] {snap.get('timestamp', '?')}  "
                  f"  Health Score: {snap.get('health_score', 0):.1f}  "
                  f"  Event: {snap.get('event', 'update')}")

    def _train_models(self) -> None:
        section_header("Model Training")
        print("  [1] Synthetic data (fast)")
        print("  [2] Real UCI datasets (requires data/raw/*.csv)")
        choice = input("  Select (1/2) [1]: ").strip()

        if choice == "2":
            from models.real_model_trainer import RealModelTrainer
            trainer = RealModelTrainer()
        else:
            from models.model_trainer import ModelTrainer
            trainer = ModelTrainer()

        trainer.train()
        # Reload models after training
        self.predictor = AIPredictor()
        print("\n    Models reloaded.")

    def _batch_process(self) -> None:
        section_header("Batch CSV Processing")
        path = input("  Enter CSV path: ").strip()
        if not path:
            return
        from realtime_runner import run_batch
        run_batch(path)

    def run(self) -> None:
        print_banner()
        dispatch = {
            "1": self._enter_patient,
            "2": self._run_prediction,
            "3": self._run_simulation,
            "4": self._monte_carlo,
            "5": self._generate_charts,
            "6": self._view_history,
            "7": self._train_models,
            "8": self._batch_process,
            "0": None,
        }

        while True:
            print_menu()
            choice = input("\n  Enter choice: ").strip()

            if choice == "0":
                print("\n  Goodbye! Stay healthy. \n")
                break

            handler = dispatch.get(choice)
            if handler is None:
                print("    Invalid choice.")
            else:
                try:
                    handler()
                except KeyboardInterrupt:
                    print("\n  (interrupted)")
                except Exception as exc:
                    print(f"\n  ✗  Error: {exc}")
                    import traceback; traceback.print_exc()


if __name__ == "__main__":
    App().run()
