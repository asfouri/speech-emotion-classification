"""Fit, cross-validate and save the emotion classifier."""
import joblib
import numpy as np
import pandas as pd

from .compare_selection import select_compare
from .evaluate import score
from .model import make_pipeline
from .model_inputs import assemble, model_input
from .splits import EMOTIONS


def training_frame(rows, base, extra, k):
    """
    Choose the k best ComParE descriptors and build the model input.

    Only the given training rows are used, so validation and test speakers
    never influence the choice. Returns (input table, chosen names).
    """
    if not rows.index.equals(base.index) or not rows.index.equals(extra.index):
        raise ValueError("Training features and labels must refer to the same recordings in order")
    compare = extra.loc[:, extra.columns.str.startswith("comp_")]
    if compare.shape[1] != 6373:
        raise ValueError("Unexpected ComParE feature count")
    labels = rows.emotion.map(EMOTIONS.index).to_numpy()
    selected = compare.columns[select_compare(compare.to_numpy(), labels, k)].tolist()
    return assemble(base, extra, selected), selected


def fit_model(rows, base, extra, config):
    """
    Fit the full pipeline on the given recordings.

    Parameters:
        rows: DataFrame indexed by file name, with actor and emotion columns.
        base, extra: Feature tables from cached_features(), in the same order.
        config: Config with the model settings.

    Returns:
        dict with the fitted model and what prediction needs: input columns,
        selected features, labels and the training actors.
    """
    frame, selected = training_frame(rows, base, extra, config.compare_features)
    model = make_pipeline(frame.columns, config).fit(frame, rows.emotion)
    return dict(model=model, columns=frame.columns.tolist(), selected_compare=selected,
                selected_features=model[:-1].get_feature_names_out().tolist(), labels=list(EMOTIONS),
                train_actors=sorted(rows.actor.unique()), recordings=len(rows), segments=3,
                augmentation=False, train_accuracy=model.score(frame, rows.emotion))


def cross_validate(rows, base, extra, config):
    """Fit and score each fixed speaker fold, and save validation_folds.csv."""
    results = []
    for fold in range(config.dataset["folds"]):
        valid = rows.fold == fold
        fitted = fit_model(rows.loc[~valid], base.loc[~valid], extra.loc[~valid], config)
        _, metrics = score(fitted, rows.loc[valid], base.loc[valid], extra.loc[valid])
        results.append(dict(fold=fold, recordings=int(valid.sum()),
                            train_accuracy=fitted["train_accuracy"], **metrics))
        print(f"Fold {fold}: {metrics['accuracy']:.2%}", flush=True)
    table = pd.DataFrame(results)
    table["gap_pp"] = 100 * (table.train_accuracy - table.accuracy)
    config.results.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.results / "validation_folds.csv", index=False)
    print(f"Mean training {table.train_accuracy.mean():.2%}, validation {table.accuracy.mean():.2%}",
          flush=True)
    return table


def save_model(bundle, base, extra, config):
    """Save the model and its feature lists, after checking that it reloads correctly."""
    config.model.parent.mkdir(parents=True, exist_ok=True)
    temp = config.model.with_suffix(".tmp.joblib")
    joblib.dump(bundle, temp)
    reloaded = joblib.load(temp)
    frame = model_input(base, extra, reloaded)
    np.testing.assert_array_equal(bundle["model"].predict(frame), reloaded["model"].predict(frame))
    temp.replace(config.model)
    config.results.mkdir(parents=True, exist_ok=True)
    for key, filename in [("columns", "input_566.txt"), ("selected_compare", "selected_compare.txt"),
                          ("selected_features", "feature_order.txt")]:
        (config.results / filename).write_text("\n".join(bundle[key]) + "\n", encoding="utf-8")
    print(f"Saved {config.model}. Full training accuracy {bundle['train_accuracy']:.2%}", flush=True)
