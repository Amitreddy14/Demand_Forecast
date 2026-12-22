"""Rolling-origin backtest folds.

A fold has one forecast origin o (the last week whose sales are known) and scores the next
`horizon` weeks, o+1 .. o+horizon. Folds are laid back to back from the end of the data, so
no two folds score the same week. The last fold is the final test; earlier folds are for
model choice, tuning and interval calibration. Training data for a fold may only use target
weeks <= its origin.

Week positions are column indices into the weekly panel (0 = first full week).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    name: str
    origin: int
    horizon: int = 12

    @property
    def first_target(self) -> int:
        return self.origin + 1

    @property
    def last_target(self) -> int:
        return self.origin + self.horizon


def make_folds(n_weeks: int, horizon: int = 12, n_validation: int = 3) -> list[Fold]:
    """Validation folds (oldest first), then the test fold that ends on the last week."""
    test_origin = n_weeks - 1 - horizon
    folds = [Fold(f"val_{i + 1}", test_origin - (n_validation - i) * horizon, horizon) for i in range(n_validation)]
    return folds + [Fold("test", test_origin, horizon)]


def training_origins(fold: Fold, step: int = 4, min_history: int = 52, horizon: int | None = None) -> list[int]:
    """Origins whose every target week is <= the fold's origin (no overlap with the scored weeks)."""
    h = horizon or fold.horizon
    last = fold.origin - h
    return list(range(last, min_history - 1, -step))[::-1]
