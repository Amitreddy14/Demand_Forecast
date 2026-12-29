"""KPI status bands: the single source of truth for green / amber / red.

Thresholds are the ones in the KPI document reviewed with the mentor. Code decides a status, never
the language model: the planner assistant receives the label with the number and repeats it, so
the assistant and the dashboard always judge a number the same way.
(The web app's JavaScript carries the same thresholds in app.js `band`; keep the two in step.)
"""
from __future__ import annotations

MEANING = {"green": "on target", "amber": "watch", "red": "needs action"}


def _label(level: str, target: str) -> str:
    return f"{level}: {MEANING[level]} (target {target})"


def accuracy(v: float | None) -> str | None:
    """Forecast accuracy = 1 - WMAPE, product x store x week."""
    if v is None:
        return None
    return _label("green" if v >= 0.60 else "amber" if v >= 0.55 else "red", "60% or more")


def bias(v: float | None) -> str | None:
    """(forecast - sold) / sold; + means too high."""
    if v is None:
        return None
    a = abs(v)
    return _label("green" if a <= 0.05 else "amber" if a <= 0.10 else "red", "within ±5%")


def coverage80(v: float | None) -> str | None:
    """Share of weeks whose actual sales fall inside the 80% range."""
    if v is None:
        return None
    level = "green" if 0.75 <= v <= 0.85 else "amber" if 0.70 <= v <= 0.90 else "red"
    return _label(level, "75-85%")


def improvement(v: float | None) -> str | None:
    """1 - model error / planner-rule error."""
    if v is None:
        return None
    return _label("green" if v >= 0.05 else "amber" if v >= 0 else "red", "5% or more less error than the planner rule")
