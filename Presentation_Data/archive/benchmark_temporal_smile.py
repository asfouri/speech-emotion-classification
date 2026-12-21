"""Run a 28-model LazyPredict screen and full speaker CV for its finalists."""
import prepare_temporal_smile as data
from benchmark_setups import metrics, LABELS, setups, ROOT
import argparse
import contextlib
import io
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.svm import SVC, NuSVC, LinearSVC
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer

OUT = data.OUT
KEY = ["segments", "smile", "model"]
SCORES = ["accuracy", "balanced_accuracy", "macro_f1"]
RECALL = ["recall_" + e for e in LABELS]
REF = "SVC_242_weights_C2"
# (C, multiplier on new standardized descriptors)
EXTRA = {REF: (2, 1.), "SVC_242_weights_C1": (1, 1.), "SVC_242_weights_C3": (3, 1.),
         "SVC_242_weights_C2_half_new": (2, .5)}
# Numeric predictors are already median-imputed and standardized within each training fold.
# Restrict the tree budgets and solver costs consistently across all feature combinations.
PARAMS = {
    "AdaBoostClassifier": dict(n_estimators=12),
    "BaggingClassifier": dict(n_estimators=6, max_features=.3),
    "ExtraTreesClassifier": dict(n_estimators=50, n_jobs=1),
    "RandomForestClassifier": dict(n_estimators=40, n_jobs=1),
    "LGBMClassifier": dict(n_estimators=35, num_leaves=12, colsample_bytree=.35, n_jobs=1, verbosity=-1),
    "XGBClassifier": dict(n_estimators=35, max_depth=3, colsample_bytree=.35, n_jobs=1, tree_method="hist"),
    "LinearSVC": dict(C=.01, dual=False, max_iter=3000),
    "LogisticRegression": dict(C=.03, max_iter=1000),
    "CalibratedClassifierCV": dict(estimator=LinearSVC(C=.01, dual=False, random_state=42), cv=3, n_jobs=1),
    "SGDClassifier": dict(max_iter=300, tol=.001),
}


class FastRBF(BaseEstimator):
    """Equivalent RBF SVM, using a precomputed kernel and optional column weights."""
    def __init__(self, variant, weights=None):
        self.variant = variant
        self.weights = weights

    def fit(self, x, y):
        self.x = x if self.weights is None else x * self.weights
        self.gamma = 1.0 / (x.shape[1] * self.x.var())
        kernel = rbf_kernel(self.x, gamma=self.gamma)
        if self.variant == "NuSVC":
            self.est = NuSVC(kernel="precomputed", cache_size=96)
        else:
            self.est = SVC(C=EXTRA.get(self.variant, (1, 1))[0], kernel="precomputed", cache_size=96)
        self.est.fit(kernel, y)
        return self

    def predict(self, x):
        query = x if self.weights is None else x * self.weights
        return self.est.predict(rbf_kernel(query, self.x, gamma=self.gamma))


def classifier(name, width, prosody):
    def build(**kwargs):
        if name in EXTRA:
            weights = np.full(width, EXTRA[name][1], dtype=float)
            weights[:242] = np.where(prosody, 1.5, 1.)
            return FastRBF(name, weights)
        if name in ("SVC", "NuSVC"):
            return FastRBF(name)
        from lazypredict.Supervised import CLASSIFIERS
        cls = dict(CLASSIFIERS)[name]
        if name == "CategoricalNB":
            return make_pipeline(KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="quantile"),
                                 cls(min_categories=10))
        return cls(**PARAMS.get(name, {}), **kwargs)
    build.__name__ = name
    return build


def init():
    global y, folds, prosody
    with np.load(data.CACHE / "target.npz") as targets:
        y, folds, prosody = (targets[k] for k in ("y", "folds", "prosody"))


def evaluate(task):
    from lazypredict.Supervised import LazyClassifier
    t, s, name, fold = task
    start = time.perf_counter()
    mask = folds == fold
    cols = data.columns(t, s)
    row = dict(segments=t, smile=s, model=name, fold=fold, features=len(cols),
               n_fit=int((~mask).sum()), n_val=int(mask.sum()))
    log = io.StringIO()
    try:
        mat = np.load(data.CACHE / f"fold_{fold}.npy", mmap_mode="r")
        x = np.asarray(mat[:, cols], order="C")
        del mat
        algo = classifier(name, len(cols), prosody)
        lazy = LazyClassifier(classifiers=[algo], predictions=True, ignore_warnings=False, random_state=42)
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            _, pred = lazy.fit(x[~mask], x[mask], y[~mask], y[mask])
        if name not in pred:
            raise ValueError(" ".join(log.getvalue().split())[-500:])
        row.update(metrics(y[mask], pred[name].to_numpy()))
        row["error"] = ""
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"[:700]
    row["seconds"] = time.perf_counter() - start
    return row


def short_list(screen, n):
    # All 16 cells get the same tuned SVC comparisons and the top n screening models.
    leaders = screen.sort_values(SCORES, ascending=False).groupby(["segments", "smile"]).head(n)
    jobs = list(leaders[KEY].itertuples(index=False, name=None))
    jobs.extend((t, s, m) for t, s in data.GRID for m in EXTRA
                if not (t == 0 and s == "none" and m.endswith("half_new")))
    return jobs


def write_results(tasks, workers, path):
    done = set()
    if path.exists():
        old = pd.read_csv(path)
        if old.duplicated(KEY+["fold"]).any():
            raise ValueError("Duplicate folds in checkpoint")
        old = old[old.error.isna()]
        done = set(old[KEY+["fold"]].itertuples(index=False, name=None))
        old.to_csv(path, index=False)
    pending = [task for task in tasks if task not in done]
    print("Remaining:", len(pending), "/", len(tasks), flush=True)
    fields = KEY + ["fold", "features", "n_fit", "n_val"] + SCORES + RECALL + ["error", "seconds"]
    if pending:
        with ProcessPoolExecutor(workers, initializer=init) as pool:
            futures = [pool.submit(evaluate, job) for job in pending]
            for i, future in enumerate(as_completed(futures), 1):
                row = future.result()
                pd.DataFrame([row], columns=fields).to_csv(path, index=False, mode="a", header=not path.exists())
                if i % 16 == 0 or row["error"]:
                    print(i, len(pending), row["model"], row["error"], flush=True)
    result = pd.read_csv(path)
    actual = set(result[KEY+["fold"]].itertuples(index=False, name=None))
    if actual != set(tasks) or result.error.notna().any():
        raise RuntimeError(f"Check errors or outdated configuration in {path} before ranking")
    return result

def parameters(name):
    if name in EXTRA:
        c, ratio = EXTRA[name]
        return f"RBF C={c} gamma=scale, base prosody x1.5, added columns x{ratio:g}"
    if name == "CategoricalNB":
        return "10 quantile bins fitted to training data"
    return " ".join(str(PARAMS.get(name, "default")).split())


def summarize(all_rows):
    from benchmark_setups import OUT as PREVIOUS
    if all_rows.duplicated(KEY + ["fold"]).any() or all_rows.error.notna().any():
        raise ValueError("Duplicate or failed results")
    if not np.allclose(all_rows[RECALL].mean(axis=1), all_rows.balanced_accuracy):
        raise ValueError("Balanced accuracy disagrees with per-class recalls")
    ref = all_rows[(all_rows.model == REF) & (all_rows.segments == 0) &
                   (all_rows.smile == "none")].sort_values("fold")
    previous = pd.read_csv(PREVIOUS / "combined_folds.csv")
    previous = previous[(previous.source == "both") &
                        (previous.setup == "prosody_x1.5 C=2 gamma=1*scale")].sort_values("fold")
    if len(ref) != 5 or len(previous) != 5 or not np.allclose(ref[SCORES], previous[SCORES], atol=1e-7):
        raise ValueError("Reference differs from the prior weighted 242-feature SVM")
    records = []
    for (t, s, model), g in all_rows.groupby(KEY):
        g = g.sort_values("fold")
        if list(g.fold) != list(range(5)) or g.n_val.sum() != 5889 or not (g.n_fit+g.n_val).eq(5889).all():
            raise ValueError(f"Incomplete validation for {t} {s} {model}")
        gain = 100*(g.accuracy.to_numpy()-ref.accuracy.to_numpy())
        row = dict(segments=t, smile=s, model=model, features=int(g.features.iloc[0]),
                   accuracy_pct=100*g.accuracy.mean(), gain_pp=gain.mean(),
                   folds_won=(gain>0).sum(), balanced_accuracy_pct=100*g.balanced_accuracy.mean(),
                   macro_f1_pct=100*g.macro_f1.mean(), accuracy_sd_pp=100*g.accuracy.std(ddof=0),
                   folds=len(g), recordings=g.n_val.sum(), parameters=parameters(model),
                   **{f"fold_{i}_accuracy_pct":100*v for i,v in enumerate(g.accuracy)},
                   **{r+"_pct":g[r].mean()*100 for r in RECALL})
        records.append(row)
    result = pd.DataFrame(records).sort_values(
        ["accuracy_pct", "balanced_accuracy_pct", "macro_f1_pct"], ascending=False)
    result.insert(0, "rank", range(1, len(result)+1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--top", type=int, default=2, choices=range(1,29))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    names = [name for source, kind, name in setups() if source == "highpass" and kind == "LazyPredict"]
    if len(set(names)) != 28:
        raise RuntimeError("Expected the pinned LazyPredict classifier set")
    tasks = [(t, s, name, 0) for t, s in data.GRID for name in names]
    screen = write_results(tasks, args.workers, OUT / "screen_folds.csv")
    screen = screen.sort_values(SCORES, ascending=False)
    screen.insert(0, "screen_rank", range(1,len(screen)+1))
    screen["rank_in_group"] = screen.groupby(["segments","smile"]).cumcount()+1
    screen["parameters"] = screen.model.map(parameters)
    for metric in SCORES:
        screen[metric+"_pct"] = screen[metric]*100
    screen[["screen_rank", "rank_in_group"]+KEY+["features"]+[m+"_pct" for m in SCORES]+
           ["parameters", "fold", "n_fit", "n_val"]].to_csv(
               OUT / "screen_ranked.csv", index=False, float_format="%.5f", encoding="utf-8-sig")
    jobs = short_list(screen, args.top)
    print("Five-fold candidates:", len(jobs), flush=True)
    extra = [(*job, fold) for job in jobs for fold in range(5) if fold != 0 or job[-1] in EXTRA]
    validation = write_results(extra, args.workers, OUT / f"validation_top{args.top}.csv")
    all_rows = pd.concat([screen.loc[screen.rank_in_group<=args.top, validation.columns], validation],
                         ignore_index=True).sort_values(KEY+["fold"])
    ranked = summarize(all_rows)
    all_rows.to_csv(OUT / "all_folds.csv", index=False)
    ranked.to_csv(OUT / "ranked_setups.csv", index=False, float_format="%.5f", encoding="utf-8-sig")
    print(ranked.iloc[:12,:11].to_string(index=False))


if __name__ == "__main__":
    main()

