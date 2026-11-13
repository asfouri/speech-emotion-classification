"""Interfaces for classifier evaluation and multiclass metrics."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.base import ClassifierMixin


def compute_metrics(
    expected_labels: Sequence[str], predicted_labels: Sequence[str]
) -> dict[str, float]:
    """Compute summary scores from aligned ground-truth and predicted emotion labels."""
    raise NotImplementedError("Multiclass metric computation is planned for a later ticket.")


def evaluate_model(
    classifier: ClassifierMixin,
    features: NDArray[np.floating],
    expected_labels: Sequence[str],
) -> dict[str, float]:
    """Evaluate a fitted classifier on held-out features with one row per clip."""
    raise NotImplementedError("Held-out model evaluation is planned for a later ticket.")
