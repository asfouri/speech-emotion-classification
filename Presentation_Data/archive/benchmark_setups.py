"""Compare CREMA-D setups using the five fixed speaker folds. No final test scoring."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import contextlib
import io
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".validation" / "benchmark_deps"))
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from src.splits import load_splits

OUT = ROOT / "results" / "benchmark"
DATA = ROOT / "data"
SOURCES = {"highpass": "features_highpass_only.csv", "highpass_wiener": "features.csv"}
BASE = "reference"
LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]


def read_data():
    split = load_splits(DATA / "splits.csv")
    if not split.filename.is_unique or not split.actor.eq(split.filename.str[:4]).all():
        raise ValueError("Invalid speaker mapping or duplicate file")
    train = split.loc[split.split == "train"].set_index("filename")
    if len(train) != 5889 or train.actor.nunique() != 72 or set(train.fold) != set(range(5)):
        raise ValueError("Unexpected training split. Check the shared speaker manifest.")
    tables = {}
    for name, filename in SOURCES.items():
        x = pd.read_csv(DATA / "processed" / filename).set_index("filename", verify_integrity=True)
        x = x.loc[train.index]
        allowed = ("mfcc_", "spec_", "pitch_", "timing_", "energy_")
        if x.shape != (5889, 121) or not all(c.startswith(allowed) for c in x):
            raise ValueError(f"Unexpected feature columns in {filename}")
        tables[name] = x
    if not tables["highpass"].columns.equals(tables["highpass_wiener"].columns):
        raise ValueError("Feature tables have different columns")
    return tables, train.emotion.map(LABELS.index).to_numpy(), train.fold.to_numpy()


def init_worker():
    global tables, target, folds
    tables, target, folds = read_data()
    from benchmark_variants import combined
    tables["both"] = combined(tables)


def metrics(y, pred):
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro"),
                **dict(zip(("recall_" + e for e in LABELS), recall_score(y, pred, labels=range(6), average=None))))


def predict_rbf(model, a, b, y):
    """Evaluate the same RBF SVC using matrix multiplication to build its kernel."""
    from sklearn.metrics.pairwise import rbf_kernel
    prep, svc = model[:-1], model[-1]
    train = prep.fit_transform(a, y)
    valid = prep.transform(b)
    gamma = svc.gamma
    if gamma == "scale":
        variance = train.var()
        gamma = 1 / (train.shape[1] * variance) if variance else 1.0
    kernel = rbf_kernel(train, gamma=gamma)
    trained = SVC(kernel="precomputed", C=svc.C, class_weight=svc.class_weight, cache_size=100)
    trained.fit(kernel, y)
    del kernel
    return trained.predict(rbf_kernel(valid, train, gamma=gamma)), train.shape[1]


def evaluate(task):
    source, variant, model_name, fold = task
    start = time.perf_counter()
    x = tables[source]
    valid = folds == fold
    a, b = x.loc[~valid], x.loc[valid]
    y, truth = target[~valid], target[valid]
    row = dict(source=source, setup=variant, model=model_name, fold=fold, n_val=len(truth))
    try:
        if variant == "LazyPredict":
            pred = lazy_predict(model_name, a, b, y, truth)
            row["features"] = 121
        else:
            model, columns = pipeline(variant, x.columns)
            if model_name == "SVC" and variant != BASE:
                pred, row["features"] = predict_rbf(model, a[columns], b[columns], y)
            else:
                model.fit(a[columns], y)
                pred = model.predict(b[columns])
                row["features"] = model[-1].n_features_in_
        row.update(metrics(truth, pred))
        row["error"] = ""
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"[:600]
    row["seconds"] = time.perf_counter() - start
    return row


def lazy_predict(name, a, b, y, truth):
    from lazypredict.Supervised import LazyClassifier, CLASSIFIERS
    cls = dict(CLASSIFIERS)[name]
    # Limit native thread pools. Each worker handles one complete fit at a time.
    def build(**kwargs):
        if name in {"LGBMClassifier", "XGBClassifier"}:
            kwargs["n_jobs"] = 1
        if name == "LGBMClassifier":
            kwargs["verbosity"] = -1
        return cls(**kwargs)
    build.__name__ = name
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        lazy = LazyClassifier(classifiers=[build], predictions=True, ignore_warnings=False, random_state=42)
        _, prediction = lazy.fit(a, b, y, truth)
    if name not in prediction:
        raise ValueError(output.getvalue()[-500:])
    return prediction[name].to_numpy()


def pipeline(variant, columns):
    if variant == BASE:
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(C=1, gamma="scale")), list(columns)
    from benchmark_variants import configure
    return configure(variant, columns)


def setups():
    from lazypredict.Supervised import CLASSIFIERS
    # Abstract wrappers need an estimator, outlier detectors do not support six labels.
    skip = {"StackingClassifier", "VotingClassifier", "ClassifierChain", "MultiOutputClassifier",
            "OneVsRestClassifier", "OneVsOneClassifier", "OutputCodeClassifier", "FixedThresholdClassifier",
            "TunedThresholdClassifierCV"}
    for source in SOURCES:
        yield source, BASE, "SVC"
    for name, _ in CLASSIFIERS:
        if name not in skip:
            for source in SOURCES:
                yield source, "LazyPredict", name


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Reuse completed folds only with unchanged inputs and settings")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tune", action="store_true", help="Run additional tuned models and feature comparisons")
    args = parser.parse_args()
    out = args.output or (OUT / "tuning" if args.tune else OUT)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "folds.csv"
    keys = ["source", "setup", "model", "fold"]
    from benchmark_variants import candidates
    jobs = list(candidates(SOURCES) if args.tune else setups())
    work = [(*job, f) for f in range(5) for job in jobs]
    print(f"{len(jobs)} setups, {len(work)} folds", flush=True)
    done = set()
    if path.exists() and args.resume:
        history = pd.read_csv(path)
        history = history[history.error.isna()].drop_duplicates(keys, keep="last")
        done = set(history[keys].itertuples(index=False, name=None))
        history.to_csv(path, index=False)
    elif path.exists():
        raise FileExistsError("Use --resume or specify a different --output")
    columns = keys + ["n_val", "features", "accuracy", "balanced_accuracy", "macro_f1"] + [
        "recall_" + e for e in LABELS] + ["seconds", "error"]
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        pending = [pool.submit(evaluate, task) for task in work if task not in done]
        for count, future in enumerate(as_completed(pending), 1):
            result = future.result()
            pd.DataFrame([result], columns=columns).to_csv(path, mode="a", header=not path.exists(), index=False)
            if count % 10 == 0 or result["error"]:
                print(count, "/", len(pending), result["model"], result["error"], flush=True)
    print("Saved", path)


if __name__ == "__main__":
    run()

