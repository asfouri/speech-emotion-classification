"""Held-out metrics and a confusion matrix for the selected model."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from .utils import save_json


def evaluate_model(model, features, labels, results_dir, metadata=None):
    predicted = model.predict(features)
    classes = list(model.classes_)
    matrix = confusion_matrix(labels, predicted, labels=classes)
    metrics = {
        **(metadata or {}),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "f1_macro": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(labels, predicted, average="weighted", zero_division=0)),
        "classification_report": classification_report(labels, predicted, labels=classes, output_dict=True, zero_division=0),
        "classes": classes,
        "confusion_matrix": matrix.tolist(),
    }
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(ax=axes, cmap="Blues", colorbar=False, xticks_rotation=45)
    axes.set_title("Held-out emotion classification")
    figure.tight_layout()
    figure.savefig(results_dir / "confusion_matrix.png", dpi=150)
    plt.close(figure)
    save_json(metrics, results_dir / "metrics.json")
    return metrics
