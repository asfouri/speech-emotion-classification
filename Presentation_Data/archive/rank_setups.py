"""Build the CSV leaderboard from complete, speaker-independent training folds."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
KEY = ["source", "setup", "model"]
SCORES = ["accuracy", "balanced_accuracy", "macro_f1"]
LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]
RECALL = ["recall_" + label for label in LABELS]


def describe(row):
    name = row.setup
    if name == "LazyPredict":
        return "LazyPredict", "mean", "standard", "library defaults, seed 42 where supported"
    if name == "reference":
        return "current baseline" if row.source == "highpass" else "Wiener comparison", "median", "standard", "RBF C=1 gamma=scale"
    if "*scale" in name:
        scale = "Yeo-Johnson" if name.startswith("power") else "standard"
        return "combined SVM tuning", "median", scale, "RBF " + name
    if name.startswith("lr_"):
        return "regularization", "median", "standard", name.replace("lr_c=", "C=").replace("_balanced=", ", class_weight=" ).replace("weight=1", "weight=balanced").replace("weight=0", "weight=None")
    if name.startswith("shrinkage="):
        return "regularization", "median", "standard", "lsqr " + name
    if name.startswith("rbf_"):
        return "SVM tuning", "median", "standard", name.replace("rbf_c=", "RBF C=").replace("_gamma=", " gamma=")
    if name == "10_quantile_bins":
        return "discretization", "median", "up to 10 quantile bins", "min_categories=10"
    if row.model == "Ensemble":
        return "ensemble", "median", "standard", "equal soft vote: " + name
    if row.model in ("Trees", "LinearSVM", "RBF"):
        params = {"Trees": "ExtraTrees 200 trees seed 42", "LinearSVM": "C=0.01 sigmoid speaker CV",
                  "RBF": "C=1 gamma=scale sigmoid speaker CV"}
        return "ensemble component", "median", "standard", params[row.model]
    scaling = {"quantile": "quantile to normal", "robust": "robust", "power": "Yeo-Johnson",
               "unit_norm": "standard then L2"}
    category = "scaling" if name in scaling else "feature selection"
    if name == "balanced":
        category = "class weights"
    if name == "standard":
        category = "combined features"
    if "_x" in name:
        category = "feature weights"
    return category, "median", scaling.get(name, "standard"), "RBF C=1 gamma=scale" + (" class_weight=balanced" if name == "balanced" else "")


def summarize(raw, sizes):
    if raw.duplicated(KEY + ["fold"]).any():
        raise ValueError("Duplicate fold results")
    if not raw.n_val.eq(raw.fold.map(sizes)).all():
        raise ValueError("Unexpected validation fold sizes")
    good = raw.error.isna()
    if not raw.loc[good, SCORES + RECALL].apply(lambda col: col.between(0, 1)).all().all():
        raise ValueError("Missing or invalid score")
    if not np.allclose(raw.loc[good, RECALL].mean(axis=1), raw.loc[good, "balanced_accuracy"]):
        raise ValueError("Recall disagrees with balanced accuracy")
    baseline = raw[(raw.source == "highpass") & (raw.setup == "reference") & good].sort_values("fold")
    if list(baseline.fold) != list(range(5)):
        raise ValueError("Reference requires all five folds")
    rows, excluded = [], []
    for key, frame in raw.groupby(KEY):
        frame = frame.sort_values("fold")
        valid = frame[frame.error.isna()]
        info = dict(zip(KEY, key))
        if list(valid.fold) != list(range(5)):
            reason = " ".join(str(frame.error.dropna().iloc[0]).split())[:300] if frame.error.notna().any() else "unfinished"
            if key[-1] == "CategoricalNB" and "Negative values" in reason:
                reason = "Default standardization produced negative inputs. See 10_quantile_bins for the compatible version."
            excluded.append(dict(**info, completed_folds=len(valid), reason=reason))
            continue
        category, impute, scale, params = describe(frame.iloc[0])
        delta = (frame.accuracy.to_numpy() - baseline.accuracy.to_numpy()) * 100
        rows.append(dict(**info, accuracy_pct=100*frame.accuracy.mean(), gain_pp=delta.mean(),
                         folds_won=int((delta > 0).sum()), balanced_accuracy_pct=100*frame.balanced_accuracy.mean(),
                         macro_f1_pct=100*frame.macro_f1.mean(), accuracy_sd_pp=100*frame.accuracy.std(ddof=0),
                         category=category, features_mean=frame.features.mean(), imputation=impute, scaling=scale,
                         parameters=params, folds=len(frame), recordings=frame.n_val.sum(),
                         balanced_accuracy_sd_pp=100*frame.balanced_accuracy.std(ddof=0),
                         macro_f1_sd_pp=100*frame.macro_f1.std(ddof=0),
                         **{f"fold_{i}_accuracy_pct": 100*v for i, v in enumerate(frame.accuracy)},
                         **{col + "_pct": 100*frame[col].mean() for col in RECALL}))
    ranked = pd.DataFrame(rows).sort_values(["accuracy_pct", "balanced_accuracy_pct", "macro_f1_pct"],
                                           ascending=False, kind="stable").reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked)+1))
    return ranked, pd.DataFrame(excluded, columns=KEY+["completed_folds", "reason"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results" / "benchmark")
    args = parser.parse_args()
    d = args.root
    parts = [d / "folds.csv", d / "tuning" / "folds.csv"]
    if (d / "combined_folds.csv").exists():
        parts.append(d / "combined_folds.csv")
    if (d / "ensemble_folds.csv").exists():
        parts.append(d / "ensemble_folds.csv")
    raw = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    splits = pd.read_csv(ROOT / "data" / "splits.csv")
    sizes = splits.loc[splits.split == "train"].groupby("fold").size()
    ranked, excluded = summarize(raw, sizes)
    ranked.to_csv(d / "ranked_setups.csv", index=False, float_format="%.5f", encoding="utf-8-sig")
    excluded.to_csv(d / "excluded.csv", index=False, encoding="utf-8-sig")
    raw.sort_values(KEY + ["fold"]).to_csv(d / "all_folds.csv", index=False)
    print(ranked.iloc[:10, :10].to_string(index=False))
    print("Ranked:", len(ranked), "Excluded:", len(excluded), "Attempts:", len(raw))


if __name__ == "__main__":
    main()

