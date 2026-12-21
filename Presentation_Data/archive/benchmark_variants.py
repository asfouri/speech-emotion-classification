"""Additional training-only comparisons on the same recordings as benchmark_setups.py."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (StandardScaler, QuantileTransformer, PowerTransformer, RobustScaler,
                                   KBinsDiscretizer, FunctionTransformer, Normalizer)
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def weighted(x, weights):
    return x * weights


def candidates(sources):
    for source in (*sources, "both"):
        for c in (0.003, 0.01, 0.03, 0.1, 0.3):
            for balanced in (False, True):
                yield source, f"lr_c={c}_balanced={int(balanced)}", "LogisticRegression"
        for shrink in ("auto", "0.01", "0.1"):
            yield source, "shrinkage=" + shrink, "LinearDiscriminantAnalysis"
        if source != "both":
            yield source, "10_quantile_bins", "CategoricalNB"
        for c, gamma in [(0.5, "scale"), (1, 0.003), (1, 0.005), (1, 0.012),
                         (2, 0.003), (2, "scale"), (3, 0.001), (5, 0.003)]:
            if source == "both" and gamma != "scale":
                continue
            yield source, f"rbf_c={c}_gamma={gamma}", "SVC"
        if source == "both":
            yield source, "standard", "SVC"
        for setting in ["balanced", "quantile", "power", "unit_norm", "prosody_x1.5", "static_x1.5"]:
            yield source, setting, "SVC"
    for setting in ["mfcc", "spec", "energy", "pitch", "timing", "prosody", "no_mfcc", "no_deltas",
                    "no_timing", "no_pitch", "no_energy", "no_spec", "robust", "prosody_x2",
                    "kbest_20", "kbest_40", "kbest_60", "kbest_80", "kbest_100",
                    "pca_0.9", "pca_0.95", "pca_0.99"]:
        yield "highpass", setting, "SVC"


def configure(variant, columns):
    columns = list(columns)
    keep = {"mfcc": ("mfcc_",), "spec": ("spec_",), "energy": ("energy_",), "pitch": ("pitch_",),
            "timing": ("timing_",), "prosody": ("energy_", "pitch_", "timing_")}
    if variant in keep:
        columns = [c for c in columns if c.startswith(keep[variant])]
    if variant.startswith("no_"):
        omit = "mfcc_d" if variant == "no_deltas" else variant[3:] + "_"
        columns = [c for c in columns if not c.startswith(omit)]
    steps = [SimpleImputer(strategy="median")]
    if variant == "10_quantile_bins":
        return make_pipeline(*steps, KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="quantile"),
                             CategoricalNB(min_categories=10)), columns
    scale = {"quantile": QuantileTransformer(output_distribution="normal", random_state=42),
             "power": PowerTransformer(), "robust": RobustScaler()}
    steps.append(scale.get(variant, StandardScaler()))
    model = SVC(C=1, gamma="scale", class_weight="balanced" if variant == "balanced" else None)
    if variant.startswith("lr_"):
        _, c, weight = variant.split("_")
        model = LogisticRegression(C=float(c.split("=")[1]), max_iter=5000,
                                   class_weight="balanced" if weight.endswith("1") else None)
    elif variant.startswith("shrinkage="):
        value = variant.split("=")[1]
        model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=value if value == "auto" else float(value))
    elif variant.startswith("rbf_"):
        _, c, g = variant.split("_")
        gamma = g.split("=")[1]
        model = SVC(C=float(c.split("=")[1]), gamma=gamma if gamma == "scale" else float(gamma))
    elif variant.startswith("pca_"):
        steps.append(PCA(n_components=float(variant.split("_")[1]), svd_solver="full"))
    elif variant.startswith("kbest_"):
        steps.append(SelectKBest(f_classif, k=int(variant.split("_")[1])))
    elif variant == "unit_norm":
        steps.append(Normalizer())
    elif "_x" in variant:
        group, factor = variant.split("_x")
        mask = [c.startswith(keep["prosody"]) if group == "prosody" else
                c.startswith("mfcc_") and not c.startswith("mfcc_d") for c in columns]
        weights = np.where(mask, float(factor), 1.)
        steps.append(FunctionTransformer(weighted, kw_args={"weights": weights}))
    elif variant not in keep and not variant.startswith("no_") and variant not in {*scale, "standard", "balanced"}:
        raise ValueError(f"Unknown setup: {variant}")
    return make_pipeline(*steps, model), columns


def combined(tables):
    return pd.concat([tables["highpass"], tables["highpass_wiener"].add_suffix("_wiener")], axis=1)


