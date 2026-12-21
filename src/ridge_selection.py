"""Fold-local ANOVA ranking for the Ridge emotion classifier."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_classif
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


def anova_indices(x, y, k=320):
    """Use the same constant filter and stable tie order as the generalization study."""
    valid = np.flatnonzero(x.std(axis=0) > 1e-10)
    if k < 1 or valid.size < k:
        raise ValueError(f"Need at least {k} nonconstant columns")
    scores = f_classif(x[:, valid], y)[0]
    if np.isnan(scores).any():
        raise ValueError("Undefined ANOVA score on nonconstant features")
    return valid[np.argsort(-scores, kind="stable")[:k]]


class RankedANOVA(TransformerMixin, BaseEstimator):
    """Learn a ranking on fit and emit the selected columns in descending score order."""

    def __init__(self, k=320):
        self.k = k

    def fit(self, X, y):
        x, labels = check_X_y(X, y, dtype=np.float64)
        self.indices_ = anova_indices(x, labels, self.k)
        self.n_features_in_ = x.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "indices_")
        x = check_array(X, dtype=np.float64)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature width differs from the fitted ANOVA selector")
        return x[:, self.indices_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "indices_")
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        if len(input_features) != self.n_features_in_:
            raise ValueError("Unexpected number of input feature names")
        return np.asarray(input_features, dtype=object)[self.indices_]
