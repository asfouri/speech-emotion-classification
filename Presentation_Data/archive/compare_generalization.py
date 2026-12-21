"""Combine primary and exploratory results while retaining which grid each row belongs to."""
from benchmark_generalization import OUT, SIZES, BASELINE, GAP_LIMIT, configs, run_job, FOLDS
from report_generalization import choose, rank, write
from refine_generalization import GRID, FOLDER

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def combine():
    primary = pd.read_csv(OUT / "fold_scores.csv")
    followup = pd.read_csv(OUT / "exploratory_folds.csv")
    scores = pd.concat([primary, followup], ignore_index=True)
    table = rank(scores, 5)
    details = pd.DataFrame(list(configs()) + GRID, columns=[
        "setup", "features", "model", "C_or_alpha", "gamma_scale_factor"])
    table = table.merge(details, on="setup", validate="one_to_one")
    table["study"] = table.setup.isin(primary.setup).map({True: "primary", False: "exploratory"})
    if len(table) != len(details):
        raise ValueError("Missing results")
    table["frontier"] = table.abs_gap_pp < table.abs_gap_pp.cummin().shift(fill_value=1e6)
    table["within_5_every_fold"] = table.max_gap_pp <= GAP_LIMIT
    write(table, "all_ranked.csv")
    write(scores, "all_folds.csv")
    print(table[table.frontier].round(3).to_string(index=False))
    return table


def plot(table, curves):
    colors = ["#26548A", "#077F74", "#C65B18"]
    names = choose(table)
    fig, (ax, right) = plt.subplots(1, 2, figsize=(12.6, 5.6), gridspec_kw={"wspace": .25})
    fig.subplots_adjust(left=.065, right=.977, top=.77, bottom=.18)
    fig.text(.064, .916, "How much accuracy do we keep when the gap shrinks?",
             fontsize=18, weight="bold", color="#132a40")
    fig.text(.065, .85, "CREMA-D   /   72 development speakers   /   five actor folds   /   no augmentation",
             color="#42566A", fontsize=11)
    for axis in (ax, right):
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#CFD6DD")
        axis.grid(axis="y", color="#E2E7EB")
        axis.tick_params(length=0, colors="#42566A", pad=7)
        axis.set_axisbelow(True)
    ax.set_title("Validation accuracy (%)", loc="left", weight="bold", fontsize=12)
    right.set_title("Learning curves, mean accuracy (%)", loc="left", weight="bold", fontsize=12)
    ax.axvspan(0, GAP_LIMIT, color="#E2F4EB")
    ax.axvline(GAP_LIMIT, ls=":", color="#077F74")
    ax.scatter(table.abs_gap_pp, table.val_pct, c="#99A7B4", s=25, alpha=.8)
    ax.set(xlim=(-.5, 42), ylim=(42, 63), xlabel="Mean absolute training–validation gap (points)")
    ax.text(5.7, 43.2, "5-point target", color="#077F74", fontsize=9)
    right.set(xlim=(21, 104), xticks=SIZES, ylim=(40, 102),
              xlabel="Share of training speakers in each fold (%)")
    for i, (rule, label) in enumerate([("baseline", "Original SVM"), ("gap5", "Ridge, 320 features"),
                                        ("near_best", "Ridge, 566 features")]):
        name = names[rule]
        if name in [names[j] for j in ["baseline", "gap5", "near_best"][:i]]:
            continue
        row = table[table.setup == name].iloc[0]
        ax.scatter(row.abs_gap_pp, row.val_pct, color=colors[i], s=68, edgecolor="white", zorder=4)
        ax.annotate(f"{label}   {row.val_pct:.2f}%", xy=(row.abs_gap_pp, row.val_pct),
                    xytext=[(23, 56), (9, 50), (15, 53)][i], textcoords="data",
                    arrowprops=dict(arrowstyle="-", lw=.9, color=colors[i]),
                    fontsize=9, color=colors[i], weight="bold")
        c = curves[curves.setup == name].sort_values("percent")
        right.plot(c.percent, c.train_pct, "--", lw=1.8, color=colors[i])
        right.plot(c.percent, c.val_pct, "-o", ms=5, lw=2, color=colors[i], label=label)
    right.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, .80), fontsize=9)
    fig.text(.065, .03, "Each dot represents one setup. The shaded region marks the 5-point target. "
             "Learning curves use dashed lines for training and solid lines for validation.",
             color="#42566A", fontsize=9.5)
    fig.savefig(OUT / "generalization.png", dpi=155)
    plt.close(fig)


def main():
    table = combine()
    names = choose(table)
    df = pd.read_csv(OUT / "learning_curve_folds.csv")
    extra = set(names.values()) - set(df.setup)
    if extra:
        rows = [pd.read_csv(OUT / "all_folds.csv")]
        for p in SIZES[:-1]:
            for f in FOLDS:
                print(run_job((f,), p, extra, list(configs()) + GRID, FOLDER), flush=True)
                rows.append(pd.read_csv(FOLDER / f"exclude_{f}_pct{p}.csv"))
        rows = pd.concat(rows)
        df = pd.concat([df, rows[rows.setup.isin(extra)]])
    if df.duplicated(["setup", "percent", "fold"]).any() or not df.groupby("setup").size().eq(20).all():
        raise ValueError("Incomplete learning curves")
    write(df, "all_curve_folds.csv")
    summary = df.groupby(["setup", "percent"])[["train_actors", "n_fit", "train_pct", "val_pct", "gap_pp"]].mean()
    write(summary.reset_index(), "all_learning_curves.csv")
    print(summary.round(3).to_string())
    plot(table, summary.reset_index())


if __name__ == "__main__":
    main()
