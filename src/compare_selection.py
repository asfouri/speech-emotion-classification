"""Training-only selection of ComParE 2016 functionals."""
import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer

BLOCK = 256  # columns scored at a time, which limits memory use


def select_compare(values, labels, k):
    """
    Rank the ComParE descriptors by ANOVA F score on the training recordings.

    Parameters:
        values: Array of shape (recordings, descriptors); NaN marks missing values.
        labels: Emotion index of each recording.
        k: Number of descriptors to keep.

    Returns:
        Column positions of the k best descriptors, best first. Constant
        descriptors are never chosen, and ties keep the original column order.
    """
    scores = []
    for start in range(0, values.shape[1], BLOCK):
        block = values[:, start:start + BLOCK].astype(np.float64)
        block = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(block)
        varying = block.std(axis=0) > 1e-10
        part = np.full(block.shape[1], -np.inf)
        if varying.any():
            part[varying] = f_classif(block[:, varying], labels)[0]
        scores.extend(part)
    scores = np.asarray(scores)
    scores[~np.isfinite(scores)] = -np.inf
    if (scores > -np.inf).sum() < k:
        raise ValueError("Too few informative descriptors")
    return np.argsort(-scores, kind="stable")[:k]
