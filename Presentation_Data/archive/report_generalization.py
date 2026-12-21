"""Rank the development experiments and estimate the selection rules with nested actor CV."""
from benchmark_generalization import BASELINE, GAP_LIMIT, PARTS, OUT, FOLDS, SIZES, configs, matrix_file
from itertools import combinations
import argparse
import numpy as np
import pandas as pd

SCORES = ["train_pct", "val_pct", "gap_pp", "balanced_pct", "macro_f1_pct"]
RULES = ("baseline", "accuracy", "gap5", "near_best")


def read_part(excluded, pct=100):
    path = PARTS / (matrix_file(excluded, pct).stem + ".csv")
    data = pd.read_csv(path)
    if not np.isfinite(data[SCORES].to_numpy()).all() or (data.percent != pct).any():
        raise ValueError(f"Invalid scores in {path}")
    if data.duplicated(["setup", "fold"]).any() or set(data.fold) != set(excluded):
        raise ValueError(f"Invalid fold assignments in {path}")
    if pct == 100 and set(data.setup) != {c[0] for c in configs()}:
        raise ValueError(f"Incomplete grid in {path}")
    return data


def rank(data, expected):
    if data.duplicated(["setup", "fold"]).any() or not data.groupby("setup").size().eq(expected).all():
        raise ValueError("Missing or repeated validation scores")
    groups = data.groupby("setup")
    table = groups[SCORES].mean()
    table["abs_gap_pp"] = groups.gap_pp.apply(lambda v: v.abs().mean())
    table["max_gap_pp"] = groups.gap_pp.apply(lambda v: v.abs().max())
    table["val_sd_pp"] = groups.val_pct.std(ddof=0)
    table["gap_ok"] = table.abs_gap_pp <= GAP_LIMIT
    table["width"] = groups.width.first()
    table = table.reset_index().sort_values(["val_pct", "balanced_pct", "macro_f1_pct", "setup"],
                                           ascending=[False, False, False, True]).reset_index(drop=True)
    table.insert(0, "rank", np.arange(len(table))+1)
    return table


def choose(table):
    # Rank by accuracy subject to a cap on the mean absolute within-fold gap.
    eligible = table[table.gap_ok]
    if eligible.empty:
        raise ValueError("No configuration satisfies the specified gap target")
    near = table[table.val_pct >= table.val_pct.max()-1.0]
    return dict(baseline=BASELINE, accuracy=table.iloc[0].setup, gap5=eligible.iloc[0].setup,
                near_best=near.sort_values(["abs_gap_pp", "rank"]).iloc[0].setup)


def nested(outer, inner):
    selected = []
    for fold in FOLDS:
        data = inner[inner.outer == fold]
        if set(data.fold) != set(FOLDS) - {fold}:
            raise ValueError("Inner search includes the outer validation fold or is incomplete")
        table = rank(data, 4)
        for rule, setup in choose(table).items():
            row = outer[(outer.fold == fold) & (outer.setup == setup)].iloc[0].to_dict()
            ref = table.loc[table.setup == setup].iloc[0]
            selected.append(dict(rule=rule, inner_val_pct=ref.val_pct, inner_abs_gap_pp=ref.abs_gap_pp, **row))
    return pd.DataFrame(selected)


def write(df, filename):
    df.to_csv(OUT / filename, index=False, float_format="%.8f")


def overview():
    outer = pd.concat([read_part((i,)) for i in FOLDS], ignore_index=True)
    reference = pd.read_csv(OUT.parent / "final_566" / "validation_folds.csv")
    ref = outer[outer.setup == BASELINE].sort_values("fold")
    np.testing.assert_allclose(ref.val_pct, reference.accuracy * 100, atol=1e-6)
    table = rank(outer, 5)
    meta = pd.DataFrame(configs(), columns=["setup", "features", "model", "C_or_alpha", "gamma_scale_factor"])
    table = table.merge(meta, on="setup", validate="one_to_one")
    names = choose(table)
    table["selected_by"] = table.setup.map(lambda x: "+".join(k for k,v in names.items() if v == x))
    write(outer, "fold_scores.csv")
    write(table, "ranked_setups.csv")
    print(table[table.selected_by != ""].round(3).to_string(index=False))
    print("Curve IDs:", *dict.fromkeys(names.values()))
    return outer, table, names


def curves(outer, names):
    small = pd.concat([read_part((i,), p) for p in SIZES[:-1] for i in FOLDS])
    all_sizes = pd.concat([small, outer])
    data = all_sizes[all_sizes.setup.isin(names.values())]
    if len(data) != len(set(names.values()))*len(SIZES)*len(FOLDS) or data.duplicated(["setup","fold","percent"]).any():
        raise ValueError("Incomplete learning curves")
    write(data, "learning_curve_folds.csv")
    summary = data.groupby(["setup", "percent"])[["train_actors", "n_fit"] + SCORES].mean().reset_index()
    write(summary, "learning_curves.csv")
    print(summary.round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overview", action="store_true", help="Rank the five-fold scores before inner fits finish")
    args = parser.parse_args()
    outer, table, names = overview()
    if args.overview:
        return
    inner = pd.concat([read_part(pair) for pair in combinations(FOLDS, 2)], ignore_index=True)
    chosen = nested(outer, inner)
    write(inner, "inner_scores.csv")
    write(chosen, "nested_folds.csv")
    summary = chosen.groupby("rule")[SCORES].mean()
    summary["abs_gap_pp"] = chosen.groupby("rule").gap_pp.apply(lambda v:v.abs().mean())
    summary["val_sd_pp"] = chosen.groupby("rule").val_pct.std(ddof=0)
    write(summary.reset_index(), "nested_summary.csv")
    print(summary.round(3).to_string())
    curves(outer, names)


if __name__ == "__main__":
    main()
