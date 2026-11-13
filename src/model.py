"""Construct unfitted classifiers from validated configuration."""

from collections.abc import Mapping
from typing import Any

from sklearn.svm import SVC


def build_classifier(config: Mapping[str, Any]) -> SVC:
    """Build an unfitted support vector classifier using the model settings."""
    model = config["model"]
    if model["type"] != "svm":
        raise ValueError(f"Unsupported model type: {model['type']}")

    parameters = model["hyperparameters"]
    return SVC(
        C=parameters["C"],
        kernel=parameters["kernel"],
        gamma=parameters["gamma"],
        random_state=config["training"]["random_seed"],
    )
