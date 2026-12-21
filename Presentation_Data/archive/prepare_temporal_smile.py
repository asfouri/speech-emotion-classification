"""Prepare fold-local CREMA-D matrices without accessing evaluation recordings."""
from pathlib import Path
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from sklearn.preprocessing import StandardScaler
from src.compare_selection import NBEST, fill, select_compare
from benchmark_setups import read_data, ROOT
from benchmark_variants import combined

CACHE = ROOT / "data" / "processed" / "temporal_smile"
OUT = ROOT / "results" / "temporal_smile"
TIMES = (0, 2, 3, 5)
SMILES = ("none", "eGeMAPS", "ComParE", "both")
GRID = [(t, s) for t in TIMES for s in SMILES]


def groups(t, s):
    """Column ranges in the prepared matrix."""
    blocks = [(0, 242)]
    if t:
        first = 242 + sum(36*i for i in TIMES if i < t)
        blocks.append((first, first + 36*t))
    if s in ("eGeMAPS", "both"):
        blocks.append((602, 690))
    if s in ("ComParE", "both"):
        blocks.append((690, 690 + NBEST))
    return blocks


def columns(t, s):
    return np.concatenate([np.arange(i, j) for i, j in groups(t, s)])


def main():
    tables, y, folds = read_data()
    base = combined(tables)
    if base.shape != (5889, 242):
        raise ValueError("Unexpected reference shape")
    feature_names = (CACHE / "columns.txt").read_text(encoding="utf-8").splitlines()
    if len(feature_names) != 6821 or not feature_names[448].startswith("comp_"):
        raise ValueError("Incompatible OpenSMILE schema")
    all_values = np.empty((len(base), len(feature_names)), dtype=np.float32)
    names = []
    for path in sorted(CACHE.glob("part_[0-9][0-9][0-9][0-9][0-9].npz")):
        with np.load(path) as batch:
            start = len(names)
            names.extend(batch["files"].tolist())
            all_values[start:len(names)] = batch["values"]
    if names != list(base.index):
        raise ValueError("Cache is incomplete or misaligned with the speaker split")
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez(CACHE / "target.npz", y=y, folds=folds,
             prosody=base.columns.str.startswith(("energy_", "pitch_", "timing_")))
    for fold in range(5):
        fit = folds != fold
        selected = select_compare(all_values[:, 448:], fit, y)
        augmented = np.column_stack((base.to_numpy(), all_values[:, :448], all_values[:, 448+selected]))
        augmented = fill(augmented, fit)
        x = StandardScaler().fit(augmented[fit]).transform(augmented)
        if x.shape != (5889, 818) or not np.isfinite(x).all():
            raise ValueError("Invalid design matrix")
        np.save(CACHE / f"fold_{fold}.npy", np.ascontiguousarray(x))
        (OUT / f"selected_compare_{fold}.txt").write_text(
            "\n".join(feature_names[i+448] for i in selected), encoding="utf-8")
        print("Prepared", fold, x.shape, flush=True)


if __name__ == "__main__":
    main()
