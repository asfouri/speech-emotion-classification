"""Definition of the classifier: scaling, feature selection and Ridge in one pipeline."""
from functools import partial

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .ridge_selection import RankedANOVA

PROSODY = ("energy_", "pitch_", "timing_")
PROSODY_COLUMNS = 34  # 17 prosodic features from each of the two audio branches


def prosody_weights(columns, weight):
    """Return one factor per column: weight for energy, pitch and timing, otherwise 1."""
    prosodic = columns.str.startswith(PROSODY)
    if prosodic.sum() != PROSODY_COLUMNS:
        raise ValueError(f"Expected exactly {PROSODY_COLUMNS} prosodic columns")
    return np.where(prosodic, weight, 1.0)


def make_pipeline(columns, config):
    """
    Build the unfitted classifier.

    Parameters:
        columns: pandas Index with the input feature names, in order.
        config: Config holding the prosody weight, feature count and Ridge alpha.

    Returns:
        scikit-learn Pipeline. Every step learns only from the data given to fit().
    """
    weights = prosody_weights(columns, config.prosody_weight)
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        # Weighting after scaling makes Ridge penalize the prosodic columns less.
        ("weight", FunctionTransformer(partial(np.multiply, weights), feature_names_out="one-to-one")),
        ("anova", RankedANOVA(k=config.selected_features)),
        ("ridge", RidgeClassifier(alpha=config.ridge_alpha, solver="cholesky")),
    ])
