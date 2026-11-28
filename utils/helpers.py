from __future__ import annotations

import os
import platform

from config import APP_NAME, APP_VERSION, RISK_THRESHOLDS

_USE_COLOR = platform.system() != "Windows" or os.environ.get("FORCE_COLOR")

_COLOR_MAP = {
    "green":   "\033[92m",
    "yellow":  "\033[93m",
    "orange":  "\033[33m",
    "red":     "\033[91m",
    "cyan":    "\033[96m",
    "bold":    "\033[1m",
    "reset":   "\033[0m",
}


def _c(text: str, color: str) -> str:
    if not _USE_COLOR:
        return text
    code = _COLOR_MAP.get(color, "")
    return f"{code}{text}{_COLOR_MAP['reset']}"


def print_banner() -> None:
    width = 62
    line  = "=" * width
    print("\n" + _c(line, "cyan"))
    print(_c(f"  {APP_NAME:^{width - 2}}", "bold"))
    print(_c(f"  {'Version ' + APP_VERSION:^{width - 2}}", "cyan"))
    print(_c(line, "cyan"))
    print()


MENU_ITEMS = {
    "1": "Enter new patient data",
    "2": "Run AI risk prediction",
    "3": "Run simulation scenarios",
    "4": "Monte Carlo analysis",
    "5": "Generate dashboard charts",
    "6": "View patient history",
    "7": "Train / retrain models",
    "8": "Batch process CSV",
    "0": "Exit",
}


def print_menu() -> None:
    print("\n" + "-" * 44)
    print(_c("  MAIN MENU", "bold"))
    print("-" * 44)
    for key, label in MENU_ITEMS.items():
        bullet = _c(f"  [{key}]", "cyan")
        print(f"{bullet}  {label}")
    print("-" * 44)


def risk_color_label(level: str) -> str:
    """Return an ANSI-coloured string for a risk level."""
    mapping = {
        "LOW":      ("green",  "LOW"),
        "MODERATE": ("yellow", "MODERATE"),
        "HIGH":     ("orange", "HIGH"),
        "CRITICAL": ("red",    "CRITICAL"),
    }
    color, text = mapping.get(level.upper(), ("reset", level))
    return _c(text, color)


def probability_bar(prob: float, width: int = 30) -> str:
    """Return a text progress bar for a probability in [0, 1]."""
    filled = int(prob * width)
    bar    = "#" * filled + "-" * (width - filled)
    pct    = f"{prob * 100:5.1f}%"
    if prob < RISK_THRESHOLDS["low"]:
        color = "green"
    elif prob < RISK_THRESHOLDS["moderate"]:
        color = "yellow"
    elif prob < RISK_THRESHOLDS["high"]:
        color = "orange"
    else:
        color = "red"
    return f"[{_c(bar, color)}] {pct}"


def section_header(title: str) -> None:
    print("\n" + _c("  " + "-" * 56, "cyan"))
    print(_c(f"  {title}", "bold"))
    print(_c("  " + "-" * 56, "cyan"))


def confirm(prompt: str = "Continue? [y/N]: ") -> bool:
    return input(prompt).strip().lower() in ("y", "yes")
