"""Training and scoring shared by the Ridge and SVM emotion classifiers."""
from functools import partial

from pipeline_566 import LABELS, assemble, model_input
from src.compare_selection import select_compare
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def preprocessing_steps(columns):
    weights = np.ones(566)
    mask = columns[:242].str.startswith(("energy_", "pitch_", "timing_"))
    if len(columns) != 566 or mask.sum() != 34:
        raise ValueError("Expected exactly 34 original prosodic columns")
    weights[np.flatnonzero(mask)] = 1.5
    return [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("weight", FunctionTransformer(partial(np.multiply, weights), feature_names_out="one-to-one")),
    ]


def training_frame(rows, base, extra):
    """Learn the 128 ComParE columns only from the supplied training speakers."""
    if not rows.index.equals(base.index) or not rows.index.equals(extra.index):
        raise ValueError("Training features and labels must refer to the same recordings in order")
    compare = extra.loc[:, extra.columns.str.startswith("comp_")]
    if compare.shape[1] != 6373:
        raise ValueError("Unexpected ComParE feature count")
    labels = rows.emotion.map(LABELS.index).to_numpy()
    chosen = select_compare(compare.to_numpy(), slice(None), labels)
    selected = compare.columns[chosen].tolist()
    return assemble(base, extra, selected), selected


def score(bundle, rows, base, extra):
    if set(rows.actor) & set(bundle["train_actors"]):
        raise ValueError("Evaluation actor was seen in training")
    if not rows.index.equals(base.index):
        raise ValueError("Evaluation rows and labels are misaligned")
    x = model_input(base, extra, bundle)
    predicted = bundle["model"].predict(x)
    y = rows.emotion
    metrics = dict(accuracy=accuracy_score(y, predicted),
                   balanced_accuracy=balanced_accuracy_score(y, predicted),
                   macro_f1=f1_score(y, predicted, average="macro"))
    return predicted, metrics
