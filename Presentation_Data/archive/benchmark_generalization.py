"""Compare generalization on fixed actor folds, with inner splits for model selection."""
from prepare_generalization import WORK, OUT, FOLDS, SIZES, matrix_file
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations, product
from time import perf_counter
import argparse

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.svm import SVC

BASELINE = "all_rbf_C2_g1"
GAP_LIMIT = 5.0
BLOCKS = ("all", "anova160", "anova320", "pca100", "pca220", "acoustic350")
GRID = list(product((1., .5, .25, .125, .0625), (.5, 2., 8.)))
GRID += [(g, c) for g in (1., .5) for c in (.25, 1.)]
REDUCED = [(1., 2.), (.5, 1.), (.25, 2.)]
ALPHAS = (100., 1000., 10000.)
PARTS = OUT / "parts"


def configs():
    for block in BLOCKS:
        for g, c in GRID if block == "all" else REDUCED:
            yield f"{block}_rbf_C{c:g}_g{g:g}", block, "rbf", c, g
        for alpha in ALPHAS:
            yield f"{block}_ridge_a{alpha:g}", block, "ridge", alpha, 0.


def reduce_features(x, y, fit, block):
    if block == "all":
        return x
    if block == "acoustic350":
        return x[:, :350]
    if block.startswith("anova"):
        count = int(block[5:])
        valid = x[fit].std(axis=0) > 1e-10
        indices = np.flatnonzero(valid)
        scores = f_classif(x[fit][:, indices], y[fit])[0]
        order = np.argsort(-scores, kind="stable")[:count]
        return x[:, indices[order]]
    if block.startswith("pca"):
        return PCA(n_components=int(block[3:]), svd_solver="full").fit(x[fit]).transform(x)
    raise ValueError(block)


def predictions(x, y, fit, wanted, grid=None):
    """Reuse squared distances. Gamma is a multiple of sklearn's scale on fit rows."""
    grid = list(configs()) if grid is None else grid
    for block in dict.fromkeys(c[1] for c in grid):
        group = [c for c in grid if c[1] == block and c[0] in wanted]
        if not group:
            continue
        inputs = reduce_features(x, y, fit, block)
        train = np.ascontiguousarray(inputs[fit])
        distances = kernel = last_gamma = None
        for name, _, model, strength, multiple in group:
            if model == "rbf":
                if distances is None:
                    distances = euclidean_distances(inputs, train, squared=True)
                    distances[np.flatnonzero(fit), np.arange(len(train))] = 0
                if multiple != last_gamma:
                    if kernel is None:
                        kernel = np.empty_like(distances)
                    np.multiply(distances, -multiple / (train.shape[1] * train.var()), out=kernel)
                    np.exp(kernel, out=kernel)
                    last_gamma = multiple
                classifier = SVC(kernel="precomputed", C=strength, cache_size=64)
                pred = classifier.fit(kernel[fit], y[fit]).predict(kernel)
            else:
                distances = kernel = None
                classifier = RidgeClassifier(alpha=strength, solver="cholesky")
                pred = classifier.fit(train, y[fit]).predict(inputs)
            yield name, inputs.shape[1], pred
        del distances, kernel


def metrics(y, pred, fit, valid):
    tr = accuracy_score(y[fit], pred[fit]) * 100
    val = accuracy_score(y[valid], pred[valid]) * 100
    return dict(train_pct=tr, val_pct=val, gap_pp=tr-val,
                balanced_pct=100*balanced_accuracy_score(y[valid], pred[valid]),
                macro_f1_pct=100*f1_score(y[valid], pred[valid], average="macro"))


def run_job(excluded, percent, wanted, grid=None, output=PARTS):
    started = perf_counter()
    with np.load(WORK / "labels.npz") as data:
        y, actors, folds = data["y"], data["actors"], data["folds"]
    with np.load(matrix_file(excluded, percent)) as matrix:
        x, fit = matrix["x"], matrix["fit"]
    if set(actors[fit]) & set(actors[np.isin(folds, excluded)]):
        raise ValueError("Speaker leaked across split")
    # Omit unused speakers at partial learning-curve sizes.
    use = fit | np.isin(folds, excluded)
    if not use.all():
        x, y, actors, folds, fit = (a[use] for a in (x, y, actors, folds, fit))
    results = []
    for name, width, pred in predictions(x, y, fit, wanted, grid):
        for valid_fold in excluded:
            valid = folds == valid_fold
            # When two folds are excluded, each serves as validation for the other's inner search.
            outer = next((f for f in excluded if f != valid_fold), -1)
            results.append(dict(setup=name, width=width, outer=outer, fold=valid_fold,
                                percent=percent, train_actors=len(np.unique(actors[fit])),
                                val_actors=len(np.unique(actors[valid])), n_fit=int(fit.sum()),
                                n_val=int(valid.sum()), **metrics(y, pred, fit, valid)))
    path = output / (matrix_file(excluded, percent).stem + ".csv")
    pd.DataFrame(results).to_csv(path, index=False)
    return f"{path.name}: {len(results)} scores in {perf_counter()-started:.1f}s"


def run(workers, jobs):
    PARTS.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        tasks = [pool.submit(run_job, *job) for job in jobs]
        for i, future in enumerate(as_completed(tasks), 1):
            print(f"{i}/{len(tasks)} {future.result()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--curves", nargs="+", help="Specific configuration names for the learning curves")
    args = parser.parse_args()
    wanted = {cfg[0] for cfg in configs()}
    if args.curves:
        if not set(args.curves) <= wanted:
            parser.error("Unknown curve setup")
        jobs = [((f,), p, set(args.curves)) for p in SIZES[:-1] for f in FOLDS]
    else:
        jobs = [((i,), 100, wanted) for i in FOLDS]
        jobs += [(pair, 100, wanted) for pair in combinations(FOLDS, 2)]
    run(args.workers, jobs)


if __name__ == "__main__":
    main()
