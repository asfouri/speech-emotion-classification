"""Train, evaluate or predict with the CREMA-D Ridge classifier."""
import argparse
import json
from pathlib import Path

import pipeline_566 as audio
from model_common import preprocessing_steps, score, training_frame
from src.ridge_selection import RankedANOVA, anova_indices
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline

MODEL = audio.ROOT / "models" / "emotion_ridge_320.joblib"
OUT = audio.ROOT / "results" / "ridge_320"
WIDTH = 320
ALPHA = 100.0


def make_pipeline(columns):
    """Fit preprocessing, ranked selection and Ridge together on the 566-column frame."""
    return Pipeline([
        *preprocessing_steps(columns),
        ("anova", RankedANOVA(k=WIDTH)),
        ("ridge", RidgeClassifier(alpha=ALPHA, solver="cholesky")),
    ])


def fit_model(rows, base, extra):
    frame, selected = training_frame(rows, base, extra)
    model = make_pipeline(frame.columns).fit(frame, rows.emotion)
    return dict(model=model, columns=frame.columns.tolist(), selected_compare=selected,
                selected_features=model[:-1].get_feature_names_out().tolist(), labels=list(audio.LABELS),
                train_actors=sorted(rows.actor.unique()), recordings=len(rows), segments=3,
                augmentation=False, train_accuracy=model.score(frame, rows.emotion))


def validate_folds(rows, base, extra):
    results = []
    for fold in range(5):
        valid = rows.fold == fold
        fitted = fit_model(rows.loc[~valid], base.loc[~valid], extra.loc[~valid])
        _, metrics = score(fitted, rows.loc[valid], base.loc[valid], extra.loc[valid])
        results.append(dict(fold=fold, recordings=int(valid.sum()),
                            train_accuracy=fitted["train_accuracy"], **metrics))
        print(f"Fold {fold}: {metrics['accuracy']:.2%}", flush=True)
    table = pd.DataFrame(results)
    table["gap_pp"] = 100 * (table.train_accuracy - table.accuracy)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "validation_folds.csv", index=False)
    print(f"Mean training {table.train_accuracy.mean():.2%}, validation {table.accuracy.mean():.2%}",
          flush=True)


def train_model(train, base, extra):
    bundle = fit_model(train, base, extra)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    temp = MODEL.with_suffix(".tmp.joblib")
    joblib.dump(bundle, temp)
    reloaded = joblib.load(temp)
    frame = audio.model_input(base, extra, reloaded)
    np.testing.assert_array_equal(bundle["model"].predict(frame), reloaded["model"].predict(frame))
    temp.replace(MODEL)
    OUT.mkdir(parents=True, exist_ok=True)
    for key, filename in [("columns", "input_566.txt"), ("selected_compare", "selected_compare.txt"),
                          ("selected_features", "feature_order.txt")]:
        (OUT / filename).write_text("\n".join(bundle[key]) + "\n", encoding="utf-8")
    print(f"Saved {MODEL}. Full training accuracy {bundle['train_accuracy']:.2%}", flush=True)


def heldout_inputs(test, bundle):
    """Load unscaled evaluation inputs, checking speaker split order and model schema."""
    with np.load(audio.DATA / "heldout_inputs.npz", allow_pickle=False) as data:
        if not np.array_equal(data["files"], test.index):
            raise ValueError("Held-out filenames disagree with the fixed speaker split")
        if data["columns"].tolist() != bundle["columns"]:
            raise ValueError("Test features differ from this model. Rebuild from the original WAVs.")
        inputs = pd.DataFrame(data["values"], columns=bundle["columns"], index=test.index)
    return inputs.iloc[:, :242], inputs.iloc[:, 242:]


def evaluate(bundle, test, workers, force=False):
    if force or (audio.DATA / "audio" / test.index[0]).is_file():
        base, extra = audio.features(test.index, "test", workers, force)
    else:
        print("Evaluating the bundled held-out feature matrix")
        base, extra = heldout_inputs(test, bundle)
    predicted, metrics = score(bundle, test, base, extra)
    y = test.emotion
    counts = confusion_matrix(y, predicted, labels=audio.LABELS)
    if counts.sum() != len(test):
        raise ValueError("Missing predictions or invalid emotion")
    ridge = bundle["model"]["ridge"]
    stats = dict(model="RidgeClassifier", alpha=ridge.alpha, features=ridge.n_features_in_,
                 input_features=len(bundle["columns"]), augmentation=bundle["augmentation"],
                 train_recordings=bundle["recordings"], train_actors=len(bundle["train_actors"]),
                 train_accuracy=bundle["train_accuracy"], test_recordings=len(test),
                 test_actors=test.actor.nunique(), correct=int(np.trace(counts)),
                 train_test_gap_pp=100 * (bundle["train_accuracy"] - metrics["accuracy"]), **metrics)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    details = test[["actor", "emotion"]].assign(predicted=predicted, correct=y.to_numpy() == predicted)
    details.to_csv(OUT / "predictions.csv")
    details.groupby("actor").correct.agg(recordings="size", correct="sum", accuracy="mean").to_csv(
        OUT / "actor_scores.csv")
    report = classification_report(y, predicted, labels=audio.LABELS, output_dict=True, zero_division=0)
    pd.DataFrame.from_dict({k: v for k, v in report.items() if k != "accuracy"}, orient="index").to_csv(
        OUT / "classification_report.csv", index_label="emotion")
    pd.DataFrame(counts, index=audio.LABELS, columns=audio.LABELS).to_csv(
        OUT / "confusion_matrix.csv", index_label="true_emotion")
    print(json.dumps(stats, indent=2))
    print(classification_report(y, predicted, labels=audio.LABELS, digits=4, zero_division=0))
    print(f"Held-out accuracy {stats['accuracy']:.2%} ({stats['correct']}/{len(test)})")
    save_plot(counts)


def save_plot(counts):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    display = ConfusionMatrixDisplay(counts / counts.sum(axis=1, keepdims=True), display_labels=audio.LABELS)
    display.plot(ax=ax, cmap="Blues", values_format=".1%", colorbar=False, im_kw={"vmin": 0, "vmax": 1})
    ax.set(xlabel="Predicted emotion", ylabel="True emotion")
    ax.set_title("320-feature Ridge classifier on 19 held-out actors\nPercentage of each true emotion", pad=16)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train-only", action="store_true")
    modes.add_argument("--evaluate-only", action="store_true")
    modes.add_argument("--predict", nargs="+", type=Path, metavar="WAV")
    parser.add_argument("--cv", action="store_true", help="Run the five fixed speaker folds before training")
    parser.add_argument("--force", action="store_true", help="Refresh the shared feature cache from WAVs")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.predict or args.evaluate_only:
        if args.cv:
            parser.error("--cv requires training")
        if not MODEL.is_file():
            parser.error("Train first with python ridge_320.py --train-only")
    if args.predict:
        bundle = joblib.load(MODEL)
        audio.smile.init()
        for path in args.predict:
            if not path.is_file():
                parser.error(f"Missing file: {path}")
            try:
                frame = audio.recording_row(path, bundle)
            except (ValueError, OSError, RuntimeError) as error:
                parser.error(f"Could not extract features from {path}: {error}")
            print(f"{path.name}: {bundle['model'].predict(frame)[0]}")
        return
    train, test = audio.partitions()
    if not args.evaluate_only or args.force:
        required = test if args.evaluate_only else train
        if not (audio.DATA / "audio" / required.index[0]).is_file():
            parser.error("For training or --force, place CREMA-D WAVs in data/audio/. "
                         "To test the included model, use --evaluate-only.")
    if not args.evaluate_only:
        base, extra = audio.features(train.index, "train", args.workers, args.force)
        if args.cv:
            validate_folds(train, base, extra)
        train_model(train, base, extra)
        del base, extra
    if not args.train_only:
        evaluate(joblib.load(MODEL), test, args.workers, args.force)


if __name__ == "__main__":
    main()
