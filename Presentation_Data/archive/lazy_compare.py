"""Screen ~25 scikit-learn classifiers with LazyPredict on the 121 features.

Uses only the training actors: for each of the 5 folds, train on the other
4 folds and score on this one, so every score is on voices the model has
never heard. The test actors are never touched here.

  python lazy_compare.py            all 5 folds (more reliable)
  python lazy_compare.py --folds 0  one fold only (quick look)
"""

import argparse
from pathlib import Path

import pandas as pd
from lazypredict.Supervised import LazyClassifier

from src.features import feature_columns, load_features

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
folds = parser.parse_args().folds

table = load_features()
train = table[table["split"] == "train"]
columns = feature_columns(train)

scores = []
for fold in folds:
    fit_rows, val_rows = train[train["fold"] != fold], train[train["fold"] == fold]
    print(f"Fold {fold}: {len(fit_rows)} recordings to train, {len(val_rows)} to validate...", flush=True)
    # LazyPredict fills the missing pitch values and scales the features itself, fitted on fit_rows only.
    models, _ = LazyClassifier(verbose=0, ignore_warnings=True, random_state=42).fit(
        fit_rows[columns], val_rows[columns], fit_rows["emotion"], val_rows["emotion"]
    )
    scores.append(models.assign(fold=fold))

scores = pd.concat(scores).reset_index()
summary = (
    scores.groupby("Model")[["Balanced Accuracy", "Accuracy", "F1 Score", "Time Taken"]]
    .agg(["mean", "std"])
    .sort_values(("Balanced Accuracy", "mean"), ascending=False)
    .round(3)
)

pd.set_option("display.width", 200)
print(summary.to_string())
Path("results").mkdir(exist_ok=True)
summary.to_csv("results/lazypredict_summary.csv")
scores.to_csv("results/lazypredict_per_fold.csv", index=False)
print("\nSaved results/lazypredict_summary.csv and results/lazypredict_per_fold.csv")
