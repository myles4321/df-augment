"""Class order and soft-label helpers shared by the tracker and plug-ins."""

from __future__ import annotations

from typing import Any

import pandas as pd

# Tolerance for a soft label summing to 1.
_SUM_TOL = 1e-6


def class_order(target: pd.Series) -> list[Any]:
    """Return the sorted class labels: the index order of ``aug_label_soft``."""
    return sorted(target.unique().tolist())


def one_hot(label: Any, classes: list[Any]) -> list[float]:
    """Return the one-hot soft label for *label*."""
    return [1.0 if c == label else 0.0 for c in classes]


def mix(label_a: Any, label_b: Any, weight_a: float, classes: list[Any]) -> list[float]:
    """Soft label giving *weight_a* to *label_a* and the rest to *label_b*."""
    out = [0.0] * len(classes)
    out[classes.index(label_a)] += weight_a
    out[classes.index(label_b)] += 1.0 - weight_a
    return out


def validate_soft_label(soft: list[float], n_classes: int) -> None:
    """Raise ``ValueError`` unless *soft* is a probability vector of the right size."""
    if len(soft) != n_classes:
        raise ValueError(
            f"Soft label has {len(soft)} entries, expected {n_classes} (one per class)."
        )
    if any(p < 0 for p in soft):
        raise ValueError(f"Soft label has a negative entry: {soft}.")
    if abs(sum(soft) - 1.0) > _SUM_TOL:
        raise ValueError(f"Soft label must sum to 1, got {sum(soft)}: {soft}.")
