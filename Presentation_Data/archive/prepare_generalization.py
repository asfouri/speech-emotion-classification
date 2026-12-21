"""Build fold-local 566-feature matrices for the generalization study (development speakers only)."""
from itertools import combinations
from pathlib import Path

import pipeline_566 as audio
import numpy as np
from src.compare_selection import select_compare
from final_model_566 import make_pipeline

WORK = audio.ROOT / ".validation" / "generalization"
OUT = audio.ROOT / "results" / "generalization"
FOLDS = tuple(range(5))
SIZES = (25, 50, 75, 100)


def fit_mask(folds, actors, excluded, percent):
    """Nested subsets of whole training speakers. The validation speakers never move."""
    allowed = ~np.isin(folds, excluded)
    speakers = np.unique(actors[allowed])
    order = np.random.default_rng(42 + excluded[0]).permutation(speakers)
    chosen = order[:round(len(order) * percent / 100)]
    fit = np.isin(actors, chosen)
    if np.any(fit & ~allowed) or not fit.any():
        raise ValueError("Invalid speaker subset or overlap")
    return fit


def matrix_file(excluded, percent=100):
    return WORK / ("exclude_" + "_".join(map(str, excluded)) + f"_pct{percent}.npz")


def prepare():
    train, _ = audio.partitions()
    base, extra = audio.features(train.index, "train")
    y = train.emotion.map(audio.LABELS.index).to_numpy()
    actors = train.actor.to_numpy(dtype=str)
    folds = train.fold.to_numpy()
    compare = extra.loc[:, extra.columns.str.startswith("comp_")]
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(WORK / "labels.npz", y=y, actors=actors, folds=folds, files=train.index.to_numpy(dtype=str))
    jobs = [((i,), 100) for i in FOLDS] + [(pair, 100) for pair in combinations(FOLDS, 2)]
    jobs += [((i,), pct) for pct in SIZES[:-1] for i in FOLDS]
    for num, (excluded, pct) in enumerate(jobs, 1):
        fit = fit_mask(folds, actors, excluded, pct)
        selected = compare.columns[select_compare(compare.to_numpy(), fit, y)].tolist()
        x = audio.assemble(base, extra, selected)
        transform = make_pipeline(x.columns)[:-1]
        z = transform.fit(x.loc[fit]).transform(x)
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite matrix")
        np.savez(matrix_file(excluded, pct), x=z, fit=fit, selected=selected)
        print(f"Matrix {num}/{len(jobs)}: exclude {excluded}, {pct}%, {fit.sum()} fit rows", flush=True)


if __name__ == "__main__":
    prepare()
