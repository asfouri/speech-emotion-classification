"""Step 3: are all 121 features useful? Compare feature subsets and reductions.

Uses the two tuned models from tune_models.py and the same 5 speaker folds
(training actors only). Three ways of choosing the features:
  group      one feature group alone, or a few groups together
  kbest      SelectKBest (ANOVA F-test): keep the k features that separate emotions best
  pca        PCA: compress the 121 features into components keeping X % of the variance

  python select_features.py
"""

from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import PredefinedSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features import feature_columns, load_features

# Best settings found by tune_models.py
MODELS = {
    "SVC": lambda: SVC(C=1, gamma="scale"),
    "LogisticRegression": lambda: LogisticRegression(C=0.03, class_weight="balanced", max_iter=5000),
}

GROUPS = {
    "all (121)": ["mfcc", "spec", "energy", "pitch", "timing"],
    "mfcc": ["mfcc"],
    "spec": ["spec"],
    "energy": ["energy"],
    "pitch": ["pitch"],
    "timing": ["timing"],
    "prosody: pitch+energy+timing": ["pitch", "energy", "timing"],
    "all except mfcc": ["spec", "energy", "pitch", "timing"],
}
KBEST = [20, 40, 60, 80]
PCA_VARIANCE = [0.90, 0.95, 0.99]

table = load_features()
train = table[table["split"] == "train"]
y = train["emotion"]
folds = PredefinedSplit(train["fold"])

# (method, setting, feature groups, step placed between scaling and the model)
experiments = [("group", name, groups, None) for name, groups in GROUPS.items()]
experiments += [("kbest", f"k={k}", GROUPS["all (121)"], ("select", SelectKBest(f_classif, k=k))) for k in KBEST]
experiments += [("pca", f"{int(v * 100)} % variance", GROUPS["all (121)"], ("reduce", PCA(n_components=v, random_state=42)))
                for v in PCA_VARIANCE]

rows = []
for model_name, make_model in MODELS.items():
    for method, setting, groups, extra in experiments:
        columns = feature_columns(train, groups)
        steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
        steps += [extra] if extra else []
        steps += [("model", make_model())]
        # Selection and PCA sit inside the pipeline, so they are fitted on the training folds only.
        scores = cross_validate(Pipeline(steps), train[columns], y, cv=folds, n_jobs=-1,
                                scoring=["balanced_accuracy", "f1_macro"], return_estimator=method == "pca")
        n_features = len(columns)
        if method == "kbest":
            n_features = extra[1].k
        if method == "pca":
            n_features = round(sum(e.named_steps["reduce"].n_components_ for e in scores["estimator"]) / 5)
        rows.append({
            "model": model_name, "method": method, "setting": setting, "n_features": n_features,
            "balanced_acc": scores["test_balanced_accuracy"].mean(), "bacc_std": scores["test_balanced_accuracy"].std(),
            "f1_macro": scores["test_f1_macro"].mean(),
        })
        print(f"{model_name:18} {setting:30} {n_features:4} features  "
              f"balanced acc {rows[-1]['balanced_acc']:.3f} ± {rows[-1]['bacc_std']:.3f}", flush=True)

results = pd.DataFrame(rows).round(3)
Path("results").mkdir(exist_ok=True)
results.to_csv("results/feature_selection.csv", index=False)
print("\nSaved results/feature_selection.csv")
