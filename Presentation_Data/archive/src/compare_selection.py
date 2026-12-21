"""Training-only selection of ComParE 2016 functionals."""
import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer

NBEST = 128


def fill(values, fit):
    transform = SimpleImputer(strategy="median", keep_empty_features=True).fit(values[fit])
    return transform.transform(values)


def select_compare(data, fit, y):
    # ANOVA on training rows only. Ignore constant descriptors and preserve deterministic ties.
    scores = []
    for start in range(0, data.shape[1], 256):
        window = data[:, start:start+256].astype(np.float64)
        tr = fill(window[fit], slice(None))
        mask = tr.std(axis=0) > 1e-10
        part = np.full(tr.shape[1], -np.inf)
        if mask.any():
            part[mask] = f_classif(tr[:, mask], y[fit])[0]
        scores.extend(part)
    scores = np.asarray(scores)
    scores[~np.isfinite(scores)] = -np.inf
    if (scores > -np.inf).sum() < NBEST:
        raise ValueError("Too few informative descriptors")
    return np.argsort(-scores, kind="stable")[:NBEST]
