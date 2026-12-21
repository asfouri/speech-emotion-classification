"""Tune the 3 models kept from LazyPredict with GridSearchCV.

Same rules as lazy_compare.py: only the training actors, the 5 speaker folds
of data/splits.csv for cross-validation, the test actors untouched.
Each grid also tries class_weight="balanced" (step 2: class imbalance).

  python tune_models.py
"""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, ParameterGrid, PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features import feature_columns, load_features

MODELS = {
    "SVC": (SVC(), {
        "model__C": [0.3, 1, 3, 10, 30],
        "model__gamma": ["scale", 0.003, 0.01, 0.03],
        "model__class_weight": [None, "balanced"],
    }),
    "LogisticRegression": (LogisticRegression(max_iter=5000), {
        "model__C": [0.01, 0.03, 0.1, 0.3, 1, 3],
        "model__class_weight": [None, "balanced"],
    }),
    "RandomForest": (RandomForestClassifier(n_estimators=300, random_state=42), {
        "model__max_depth": [None, 20],
        "model__min_samples_leaf": [1, 3],
        "model__max_features": ["sqrt", 0.3],
        "model__class_weight": [None, "balanced"],
    }),
}

table = load_features()
train = table[table["split"] == "train"]
X, y = train[feature_columns(train)], train["emotion"]
folds = PredefinedSplit(train["fold"])  # the 5 speaker folds, never the same actor in train and validation

rows = []
Path("results").mkdir(exist_ok=True)
for name, (model, grid) in MODELS.items():
    # Imputer and scaler sit inside the pipeline, so they are fitted on the training folds only.
    pipeline = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler()),
                         ("model", model)])
    search = GridSearchCV(pipeline, grid, cv=folds, n_jobs=-1,
                          scoring=["balanced_accuracy", "f1_macro"], refit="balanced_accuracy")
    print(f"{name}: {len(ParameterGrid(grid))} settings x 5 folds...", flush=True)
    search.fit(X, y)

    results = pd.DataFrame(search.cv_results_)
    results.to_csv(f"results/tuning_{name}.csv", index=False)
    best = results.loc[search.best_index_]
    rows.append({
        "model": name,
        "balanced_acc": f"{best.mean_test_balanced_accuracy:.3f} ± {best.std_test_balanced_accuracy:.3f}",
        "f1_macro": f"{best.mean_test_f1_macro:.3f} ± {best.std_test_f1_macro:.3f}",
        "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
    })

summary = pd.DataFrame(rows).sort_values("balanced_acc", ascending=False)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 120)
print(summary.to_string(index=False))
summary.to_csv("results/tuning_summary.csv", index=False)
print("\nSaved results/tuning_summary.csv and one results/tuning_<model>.csv per model")
