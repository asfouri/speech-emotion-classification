"""Exploratory ANOVA follow-up. Its settings were informed by early fold results."""
from benchmark_generalization import OUT, FOLDS, SIZES, run_job
from report_generalization import rank, write
from itertools import product
import argparse
import pandas as pd

FOLDER = OUT / "exploratory"
GRID = [(f"anova{k}_rbf_C{c:g}_g{g:g}", f"anova{k}", "rbf", c, g)
        for k, (c, g) in product((300, 320, 360, 400), ((2., .125), (2., .18), (1.5, .25), (1., .3)))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curve", help="Only build the learning curve for a follow-up configuration")
    args = parser.parse_args()
    FOLDER.mkdir(exist_ok=True, parents=True)
    wanted = {row[0] for row in GRID}
    if args.curve:
        if args.curve not in wanted:
            parser.error("Unknown exploratory model")
        wanted = {args.curve}
    for pct in (SIZES[:-1] if args.curve else [100]):
        for f in FOLDS:
            print(run_job((f,), pct, wanted, GRID, FOLDER), flush=True)
    folds = pd.concat([pd.read_csv(p) for p in sorted(FOLDER.glob("*_pct100.csv"))])
    summary = rank(folds, 5)
    write(folds, "exploratory_folds.csv")
    write(summary, "exploratory_ranked.csv")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
