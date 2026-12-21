"""Train the selected 566-feature RBF SVM and evaluate the saved model on 19 held-out actors."""
import argparse
import json

from pipeline_566 import LABELS, MODEL, OUT, features, model_input, partitions
from model_common import preprocessing_steps, score, training_frame
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC


def make_pipeline(columns):
    return Pipeline([
        *preprocessing_steps(columns),
        ("svc", SVC(C=2, kernel="rbf", gamma="scale", cache_size=256)),
    ])


def fit_model(rows, base, extra):
    """Select descriptors and fit every learned transformation on this partition only."""
    x, selected = training_frame(rows, base, extra)
    model = make_pipeline(x.columns).fit(x, rows.emotion)
    return dict(model=model, columns=x.columns.tolist(), selected_compare=selected,
                train_actors=sorted(rows.actor.unique()), labels=list(LABELS),
                recordings=len(rows), segments=3, augmentation=False)


def validate_folds(train, base, extra):
    scores = []
    for fold in range(5):
        held = train.fold == fold
        model = fit_model(train.loc[~held], base.loc[~held], extra.loc[~held])
        _, metrics = score(model, train.loc[held], base.loc[held], extra.loc[held])
        scores.append(dict(fold=fold, recordings=int(held.sum()), **metrics))
        print(f"Fold {fold}: {metrics['accuracy']:.2%}", flush=True)
    table = pd.DataFrame(scores)
    OUT.mkdir(exist_ok=True, parents=True)
    table.to_csv(OUT / "validation_folds.csv", index=False)
    print(f"Mean speaker-fold accuracy: {table.accuracy.mean():.2%}", flush=True)


def train_model(train, base, extra):
    print(f"Fitting on {len(train)} recordings from {train.actor.nunique()} actors", flush=True)
    bundle = fit_model(train, base, extra)
    MODEL.parent.mkdir(exist_ok=True)
    temp = MODEL.with_suffix(".tmp.joblib")
    joblib.dump(bundle, temp)
    saved = joblib.load(temp)
    sample = model_input(base.iloc[::300], extra.iloc[::300], saved)
    np.testing.assert_array_equal(bundle["model"].predict(sample), saved["model"].predict(sample))
    temp.replace(MODEL)
    print("Saved and reloaded", MODEL, flush=True)


def save_plot(counts):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    display = ConfusionMatrixDisplay(counts / counts.sum(axis=1, keepdims=True), display_labels=LABELS)
    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    display.plot(ax=ax, cmap="Blues", values_format=".1%", colorbar=False, im_kw={"vmin": 0, "vmax": 1})
    ax.set(xlabel="Predicted emotion", ylabel="True emotion")
    ax.set_title("566-feature SVM on 19 held-out actors\nPercentage of each true emotion", pad=16)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=170)
    plt.close(fig)


def evaluate(test, workers, force):
    bundle = joblib.load(MODEL)
    base, extra = features(test.index, "test", workers, force)
    predicted, metrics = score(bundle, test, base, extra)
    y = test.emotion
    counts = confusion_matrix(y, predicted, labels=LABELS)
    if counts.sum() != len(test):
        raise ValueError("Missing prediction or unrecognized label")
    stats = dict(test_actors=int(test.actor.nunique()), test_recordings=len(y),
                 train_actors=len(bundle["train_actors"]), train_recordings=bundle["recordings"],
                 features=len(bundle["columns"]), augmentation=bundle["augmentation"],
                 correct=int(np.trace(counts)), **metrics)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "metrics.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    (OUT / "selected_compare.txt").write_text("\n".join(bundle["selected_compare"])+"\n", encoding="utf-8")
    (OUT / "feature_order.txt").write_text("\n".join(bundle["columns"])+"\n", encoding="utf-8")
    report = classification_report(y, predicted, labels=LABELS, output_dict=True, zero_division=0)
    pd.DataFrame.from_dict({k: v for k, v in report.items() if k != "accuracy"}, orient="index").to_csv(
        OUT / "classification_report.csv", index_label="emotion")
    pd.DataFrame(counts, index=LABELS, columns=LABELS).to_csv(OUT / "confusion_matrix.csv", index_label="true_emotion")
    details = test[["actor", "emotion"]].assign(predicted=predicted, correct=y.to_numpy() == predicted)
    details.to_csv(OUT / "predictions.csv")
    details.groupby("actor").correct.agg(recordings="size", correct="sum", accuracy="mean").to_csv(
        OUT / "actor_scores.csv")
    print(json.dumps(stats, indent=2))
    print(classification_report(y, predicted, labels=LABELS, digits=4, zero_division=0))
    print(f"Held-out accuracy: {stats['accuracy']:.2%} ({stats['correct']}/{len(test)})")
    save_plot(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--train-only", action="store_true")
    options.add_argument("--evaluate-only", action="store_true", help="Evaluate the saved model without refitting")
    parser.add_argument("--cv", action="store_true", help="Reproduce five speaker folds before fitting")
    parser.add_argument("--force", action="store_true", help="Recompute features from raw WAVs")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.cv and args.evaluate_only:
        parser.error("--cv requires training")
    train, test = partitions()
    if not args.evaluate_only:
        base, extra = features(train.index, "train", args.workers, args.force)
        if args.cv:
            validate_folds(train, base, extra)
        train_model(train, base, extra)
        del base, extra
    if not args.train_only:
        evaluate(test, args.workers, args.force)


if __name__ == "__main__":
    main()
