"""Evaluate soft votes with speaker-grouped calibration inside each training fold."""
from benchmark_setups import OUT, read_data, metrics
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.svm import SVC, LinearSVC
from sklearn.model_selection import PredefinedSplit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression


def models(inner):
    def prep(classifier):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), classifier)

    def calibrated(classifier):
        return CalibratedClassifierCV(prep(classifier), cv=PredefinedSplit(inner), method="sigmoid",
                                      ensemble=True, n_jobs=1)

    return {
        "LR": prep(LogisticRegression(C=0.03, max_iter=5000, class_weight="balanced")),
        "LDA": prep(LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.01)),
        "Trees": prep(ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=1)),
        "LinearSVM": calibrated(LinearSVC(C=0.01, dual=False, random_state=42, max_iter=10000)),
        "RBF": calibrated(SVC(C=1, gamma="scale")),
    }


def fold_results(fold):
    tables, target, folds = read_data()
    x = tables["highpass"]
    valid = folds == fold
    truth = target[valid]
    probs, elapsed = {}, {}
    for name, clf in models(folds[~valid]).items():
        started = time.perf_counter()
        clf.fit(x.loc[~valid], target[~valid])
        assert np.array_equal(clf.classes_, np.arange(6))
        probs[name] = clf.predict_proba(x.loc[valid])
        elapsed[name] = time.perf_counter() - started
    rows = []
    for size in range(1, len(probs)+1):
        for names in combinations(probs, size):
            if size == 1 and names[0] in ("LR", "LDA"):
                continue  # Already in the tuning grid
            pred = np.mean([probs[n] for n in names], axis=0).argmax(axis=1)
            rows.append(dict(source="highpass", setup=" + ".join(names), model="Ensemble" if size > 1 else names[0],
                             fold=fold, n_val=len(truth), features=x.shape[1], **metrics(truth, pred),
                             seconds=sum(elapsed[n] for n in names), error=""))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = OUT / "ensemble_folds.csv"
    OUT.mkdir(exist_ok=True, parents=True)
    if out.exists() and not args.resume:
        raise FileExistsError("Use --resume to reuse completed folds")
    done = set(pd.read_csv(out).fold) if out.exists() else set()
    with ProcessPoolExecutor(args.workers) as pool:
        for rows in pool.map(fold_results, sorted(set(range(5))-done)):
            pd.DataFrame(rows).to_csv(out, header=not out.exists(), mode="a", index=False)
            print("Wrote", len(rows), "setups for fold", rows[0]["fold"], flush=True)

