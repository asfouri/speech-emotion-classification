"""Score a trained model on unseen speakers and write the reports."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)

from .model_inputs import model_input
from .splits import EMOTIONS


def score(bundle, rows, base, extra):
    """
    Predict recordings of unseen actors and compute the metrics.

    Raises ValueError if an actor was in the model's training data.
    Returns (predicted labels, dict of accuracy, balanced accuracy and macro F1).
    """
    if set(rows.actor) & set(bundle["train_actors"]):
        raise ValueError("Evaluation actor was seen in training")
    if not rows.index.equals(base.index):
        raise ValueError("Evaluation rows and labels are misaligned")
    predicted = bundle["model"].predict(model_input(base, extra, bundle))
    y = rows.emotion
    metrics = dict(accuracy=accuracy_score(y, predicted),
                   balanced_accuracy=balanced_accuracy_score(y, predicted),
                   macro_f1=f1_score(y, predicted, average="macro"))
    return predicted, metrics


def summarize(bundle, test, correct, metrics):
    """Collect the model settings, data sizes and scores for metrics.json."""
    ridge = bundle["model"]["ridge"]
    return dict(model="RidgeClassifier", alpha=ridge.alpha, features=ridge.n_features_in_,
                input_features=len(bundle["columns"]), augmentation=bundle["augmentation"],
                train_recordings=bundle["recordings"], train_actors=len(bundle["train_actors"]),
                train_accuracy=bundle["train_accuracy"], test_recordings=len(test),
                test_actors=test.actor.nunique(), correct=correct,
                train_test_gap_pp=100 * (bundle["train_accuracy"] - metrics["accuracy"]), **metrics)


def evaluate(bundle, test, base, extra, results):
    """
    Evaluate on the held-out actors, print the scores and write every report.

    Parameters:
        bundle: Trained model from fit_model() or load_model().
        test: Held-out rows with actor and emotion, indexed by file name.
        base, extra: Their features from cached_features().
        results: Folder for the reports.

    Returns:
        dict of settings and scores, as saved in metrics.json.
    """
    predicted, metrics = score(bundle, test, base, extra)
    counts = confusion_matrix(test.emotion, predicted, labels=EMOTIONS)
    if counts.sum() != len(test):
        raise ValueError("Missing predictions or invalid emotion")
    stats = summarize(bundle, test, int(np.trace(counts)), metrics)
    save_reports(test, predicted, counts, stats, results)
    save_confusion_plot(counts, results / "confusion_matrix.png")
    print(json.dumps(stats, indent=2))
    print(classification_report(test.emotion, predicted, labels=EMOTIONS, digits=4, zero_division=0))
    print(f"Held-out accuracy {stats['accuracy']:.2%} ({stats['correct']}/{len(test)})")
    return stats


def save_reports(test, predicted, counts, stats, results):
    """Write the metrics, predictions, per-actor, per-emotion and confusion tables."""
    results.mkdir(parents=True, exist_ok=True)
    (results / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    details = test[["actor", "emotion"]].assign(
        predicted=predicted, correct=test.emotion.to_numpy() == predicted)
    details.to_csv(results / "predictions.csv")
    details.groupby("actor").correct.agg(recordings="size", correct="sum", accuracy="mean").to_csv(
        results / "actor_scores.csv")
    report = classification_report(
        test.emotion, predicted, labels=EMOTIONS, output_dict=True, zero_division=0)
    pd.DataFrame.from_dict({k: v for k, v in report.items() if k != "accuracy"}, orient="index").to_csv(
        results / "classification_report.csv", index_label="emotion")
    pd.DataFrame(counts, index=EMOTIONS, columns=EMOTIONS).to_csv(
        results / "confusion_matrix.csv", index_label="true_emotion")


def save_confusion_plot(counts, path):
    """Draw the confusion matrix as shares of each true emotion."""
    import matplotlib
    matplotlib.use("Agg")  # no window needed, also works without a display
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    display = ConfusionMatrixDisplay(counts / counts.sum(axis=1, keepdims=True), display_labels=EMOTIONS)
    display.plot(ax=ax, cmap="Blues", values_format=".1%", colorbar=False, im_kw={"vmin": 0, "vmax": 1})
    ax.set(xlabel="Predicted emotion", ylabel="True emotion")
    ax.set_title("320-feature Ridge classifier on 19 held-out actors\nPercentage of each true emotion", pad=16)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
