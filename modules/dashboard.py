from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from config import OUTPUT_DIR
from modules.ai_predictor import RiskReport
from modules.digital_twin import DigitalTwin
from modules.simulation_engine import MonteCarloResult, ScenarioResult

RISK_CMAP = {
    "LOW": "#2ecc71",
    "MODERATE": "#f1c40f",
    "HIGH": "#e67e22",
    "CRITICAL": "#e74c3c",
    "UNKNOWN": "#95a5a6",
}


def _ensure_output_dir() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def _risk_color(level: str) -> str:
    return RISK_CMAP.get(level.upper(), "#95a5a6")


class Dashboard:
    """Generate PNG dashboards from prediction and simulation data."""

    @staticmethod
    def generate_dashboard(
        report: RiskReport,
        twin: DigitalTwin,
        save_path: str | None = None,
    ) -> str:
        _ensure_output_dir()
        patient_id = report.patient_id
        path = save_path or os.path.join(
            OUTPUT_DIR,
            f"dashboard_{patient_id}.png",
        )

        fig = plt.figure(figsize=(18, 10), facecolor="#1a1a2e")
        fig.suptitle(
            f"Digital Twin Health Monitor · Patient {patient_id}",
            fontsize=16,
            fontweight="bold",
            color="white",
            y=0.98,
        )

        grid = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.35)

        ax_gauge = fig.add_subplot(grid[0, 0])
        Dashboard._draw_gauge(ax_gauge, report.health_score, "Health Score")

        ax_risk = fig.add_subplot(grid[0, 1:3])
        Dashboard._draw_risk_bars(ax_risk, report)

        ax_6m = fig.add_subplot(grid[0, 3])
        Dashboard._draw_gauge(
            ax_6m,
            report.six_month_risk * 100,
            "Combined Risk",
            invert=True,
        )

        ax_trend = fig.add_subplot(grid[1, 0:2])
        Dashboard._draw_trend(ax_trend, twin)

        ax_radar = fig.add_subplot(grid[1, 2:4], polar=True)
        Dashboard._draw_radar(ax_radar, report, twin.current)

        plt.savefig(
            path,
            dpi=120,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )
        plt.close(fig)
        return path

    @staticmethod
    def generate_simulation(
        results: list[ScenarioResult],
        mc: MonteCarloResult | None = None,
        save_path: str | None = None,
        patient_id: str = "DEMO",
    ) -> str:
        _ensure_output_dir()
        path = save_path or os.path.join(
            OUTPUT_DIR,
            f"simulation_{patient_id}.png",
        )

        n_rows = 2 if mc else 1
        fig, axes = plt.subplots(
            n_rows,
            2,
            figsize=(16, 6 * n_rows),
            facecolor="#1a1a2e",
        )
        fig.suptitle(
            f"Simulation Engine · Patient {patient_id}",
            fontsize=14,
            fontweight="bold",
            color="white",
        )

        if n_rows == 1:
            axes = [axes]

        Dashboard._draw_scenario_bars(
            axes[0][0],
            results,
            metric="heart_disease_prob",
            title="Δ Heart Disease Risk (%)",
        )
        Dashboard._draw_scenario_bars(
            axes[0][1],
            results,
            metric="six_month_risk",
            title="Δ Combined Risk Indicator (%)",
        )

        if mc is not None:
            Dashboard._draw_mc_histogram(axes[1][0], mc)
            Dashboard._draw_mc_ci(axes[1][1], mc)

        plt.tight_layout()
        plt.savefig(
            path,
            dpi=120,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )
        plt.close(fig)
        return path

    @staticmethod
    def _style_ax(ax, title: str = "") -> None:
        ax.set_facecolor("#16213e")
        ax.tick_params(colors="white")

        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

        if title:
            ax.set_title(title, color="white", fontsize=10, pad=8)

    @staticmethod
    def _draw_gauge(
        ax,
        value: float,
        label: str,
        invert: bool = False,
    ) -> None:
        Dashboard._style_ax(ax, label)

        theta = np.linspace(0, np.pi, 200)
        ax.plot(np.cos(theta), np.sin(theta), color="#333", lw=12)

        fraction = min(max(value / 100, 0), 1)
        end = np.pi * fraction if not invert else np.pi * (1 - fraction)
        value_theta = np.linspace(
            0,
            end if not invert else np.pi - end,
            100,
        )

        color = (
            "#2ecc71"
            if (value > 60 and not invert) or (value < 40 and invert)
            else "#f1c40f"
            if (value > 40 and not invert) or (value < 60 and invert)
            else "#e74c3c"
        )

        ax.plot(
            np.cos(value_theta),
            np.sin(value_theta),
            color=color,
            lw=12,
        )
        ax.text(
            0,
            -0.2,
            f"{value:.0f}",
            ha="center",
            va="center",
            fontsize=22,
            fontweight="bold",
            color="white",
        )
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-0.5, 1.2)
        ax.axis("off")

    @staticmethod
    def _draw_risk_bars(ax, report: RiskReport) -> None:
        Dashboard._style_ax(ax, "Disease Risk Probabilities")

        labels = ["Heart Disease", "Diabetes", "Stroke"]
        probabilities = [
            report.heart_disease_prob * 100,
            report.diabetes_prob * 100,
            report.stroke_prob * 100,
        ]
        levels = [
            report.heart_disease_level,
            report.diabetes_level,
            report.stroke_level,
        ]

        colors = [_risk_color(level) for level in levels]
        bars = ax.barh(labels, probabilities, color=colors, height=0.5)

        for bar, probability, level in zip(bars, probabilities, levels):
            ax.text(
                bar.get_width() + 1,
                bar.get_y() + bar.get_height() / 2,
                f"{probability:.1f}% [{level}]",
                va="center",
                color="white",
                fontsize=9,
            )

        ax.set_xlim(0, 115)
        ax.set_xlabel("Risk (%)", color="white")
        ax.tick_params(colors="white")

    @staticmethod
    def _draw_trend(ax, twin: DigitalTwin) -> None:
        Dashboard._style_ax(ax, "Health Score History")

        scores = twin.trend("health_score")
        if len(scores) < 2:
            scores = scores * 5

        x = range(len(scores))
        ax.plot(
            x,
            scores,
            color="#00d4ff",
            lw=2,
            marker="o",
            markersize=4,
        )
        ax.fill_between(x, scores, alpha=0.15, color="#00d4ff")
        ax.set_ylim(0, 100)
        ax.set_xlabel("Snapshot", color="white")
        ax.set_ylabel("Score", color="white")

    @staticmethod
    def _draw_radar(ax, report: RiskReport, patient) -> None:
        categories = ["BP", "Chol", "Sugar", "BMI", "HR", "Exercise", "Sleep"]
        data = patient.to_dict()

        values = [
            1 - min(max((data.get("blood_pressure", 120) - 90) / 90, 0), 1),
            1 - min(max((data.get("cholesterol", 180) - 100) / 200, 0), 1),
            1 - min(max((data.get("blood_sugar", 90) - 70) / 330, 0), 1),
            1 - min(max((data.get("bmi", 22) - 18.5) / 41.5, 0), 1),
            1 - min(max((data.get("heart_rate", 72) - 40) / 160, 0), 1),
            min(data.get("exercise_hours", 3) / 10, 1),
            min(max((data.get("sleep_hours", 7) - 3) / 9, 0), 1),
        ]

        category_count = len(categories)
        angles = [
            index / float(category_count) * 2 * np.pi
            for index in range(category_count)
        ]
        angles += angles[:1]
        values += values[:1]

        ax.set_facecolor("#16213e")
        ax.plot(angles, values, color="#00d4ff", lw=2)
        ax.fill(angles, values, color="#00d4ff", alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, color="white", fontsize=8)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["25", "50", "75", "100"], color="#aaa", fontsize=7)
        ax.set_title("Vitals Radar", color="white", fontsize=10, pad=12)

    @staticmethod
    def _draw_scenario_bars(
        ax,
        results: list[ScenarioResult],
        metric: str,
        title: str,
    ) -> None:
        Dashboard._style_ax(ax, title)

        names = [result.name for result in results]
        deltas = [result.delta(metric) * 100 for result in results]
        colors = [
            "#2ecc71" if delta < 0 else "#e74c3c"
            for delta in deltas
        ]

        ax.barh(names, deltas, color=colors)
        ax.axvline(0, color="white", lw=0.8, ls="--")
        ax.set_xlabel("Δ %", color="white")
        ax.tick_params(colors="white")

    @staticmethod
    def _draw_mc_histogram(ax, mc: MonteCarloResult) -> None:
        Dashboard._style_ax(ax, "Monte Carlo Risk Distribution")

        ax.hist(
            mc.hd * 100,
            bins=40,
            alpha=0.7,
            color="#e74c3c",
            label="Heart Disease",
        )
        ax.hist(
            mc.dm * 100,
            bins=40,
            alpha=0.7,
            color="#3498db",
            label="Diabetes",
        )
        ax.hist(
            mc.st * 100,
            bins=40,
            alpha=0.7,
            color="#f39c12",
            label="Stroke",
        )
        ax.legend(facecolor="#16213e", labelcolor="white", fontsize=8)
        ax.set_xlabel("Risk (%)", color="white")
        ax.set_ylabel("Frequency", color="white")

    @staticmethod
    def _draw_mc_ci(ax, mc: MonteCarloResult) -> None:
        Dashboard._style_ax(ax, "Monte Carlo 5th–95th Percentile Range")

        labels = ["Heart Disease", "Diabetes", "Stroke"]
        data = [mc.hd * 100, mc.dm * 100, mc.st * 100]
        colors = ["#e74c3c", "#3498db", "#f39c12"]

        for index, (label, values, color) in enumerate(
            zip(labels, data, colors)
        ):
            p5, p50, p95 = np.percentile(values, [5, 50, 95])
            ax.plot([p5, p95], [index, index], color=color, lw=4, alpha=0.4)
            ax.plot(p50, index, "o", color=color, ms=10)
            ax.text(
                p95 + 0.5,
                index,
                f"{p50:.1f}%",
                va="center",
                color="white",
                fontsize=9,
            )

        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, color="white")
        ax.set_xlabel("Risk (%)", color="white")
