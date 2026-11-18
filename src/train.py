"""Split the dataset, tune candidates, and choose by training CV scores."""

import numpy as np
from sklearn.model_selection import (
    GridSearchCV,
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)

from .model import build_models


def split_dataset(labels, settings, groups=None):
    indices = np.arange(len(labels))
    if len(np.unique(labels)) < 2:
        raise ValueError("Training requires at least two emotions.")
    if groups is None:
        train, test = train_test_split(
            indices, test_size=settings["test_size"],
            random_state=settings["random_state"], stratify=labels,
        )
    else:
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=settings["test_size"], random_state=settings["random_state"]
        )
        train, test = next(splitter.split(indices, labels, groups))
    if set(labels[train]) != set(labels) or set(labels[test]) != set(labels):
        raise ValueError("Train/test split is missing an emotion. Add more data or adjust test_size/random_state.")
    return train, test


def train_models(features, labels, settings, grids, groups=None):
    folds = int(settings["cv_folds"])
    if folds < 2:
        raise ValueError("cv_folds must be at least 2.")
    _, counts = np.unique(labels, return_counts=True)
    if counts.min() < folds:
        raise ValueError("Each emotion needs at least cv_folds training recordings.")
    if groups is None:
        cv = StratifiedKFold(folds, shuffle=True, random_state=settings["random_state"])
    else:
        if any(len(np.unique(groups[labels == label])) < folds for label in np.unique(labels)):
            raise ValueError("Each emotion needs at least cv_folds distinct training speakers.")
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=settings["random_state"])
    splits = list(cv.split(features, labels, groups))
    for train, validation in splits:
        if set(labels[train]) != set(labels) or set(labels[validation]) != set(labels):
            raise ValueError("A CV fold is missing an emotion. Add more recordings/speakers or reduce cv_folds.")
    models = build_models(settings["random_state"])
    if not grids or set(grids) - set(models):
        raise ValueError("models must specify one or more of svm, random_forest, knn.")
    smallest_fold = min(len(train) for train, _ in splits)
    if "knn" in grids:
        neighbors = grids["knn"].get("classifier__n_neighbors", [5])
        if any(k > smallest_fold or k < 1 for k in neighbors):
            raise ValueError("KNN n_neighbors must be between 1 and the smallest CV training fold size.")
    winner, best_name, best_score = None, None, -np.inf
    scores = {}
    for name, grid in grids.items():
        print(f"Tuning {name}...", flush=True)
        search = GridSearchCV(
            models[name], grid, scoring="f1_macro", cv=splits,
            n_jobs=settings["n_jobs"], error_score="raise", refit=True,
        )
        search.fit(features, labels)
        scores[name] = {"cv_f1_macro": float(search.best_score_), "best_params": search.best_params_}
        if search.best_score_ > best_score:
            winner, best_name, best_score = search.best_estimator_, name, search.best_score_
    return winner, best_name, scores
