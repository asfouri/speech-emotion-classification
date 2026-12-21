"""Check the two Ridge candidates and export their out-of-fold predictions for each speaker."""
from benchmark_generalization import WORK, OUT, FOLDS, matrix_file
from report_generalization import write
from pipeline_566 import LABELS
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import RidgeClassifier
import pandas as pd
import numpy as np


def main():
    with np.load(WORK / "labels.npz") as data:
        y, folds, actors, files = (data[key] for key in ("y", "folds", "actors", "files"))
    rows = pd.DataFrame(dict(filename=files, actor=actors, fold=folds, truth=np.array(LABELS)[y]))
    scores = pd.read_csv(OUT / "fold_scores.csv").set_index(["setup", "fold"])
    per_actor = []
    for name, k, alpha in [("anova320_ridge_a1000", 320, 1000), ("all_ridge_a100", 566, 100)]:
        predicted = np.full_like(y, -1)
        for fold in FOLDS:
            with np.load(matrix_file((fold,))) as data:
                x, fit = data["x"], data["fit"]
            np.testing.assert_array_equal(fit, folds != fold)
            if k < 566:
                x = x[:, x[fit].std(axis=0) > 1e-10]
                x = SelectKBest(f_classif, k=k).fit(x[fit], y[fit]).transform(x)
            model = RidgeClassifier(alpha=alpha, solver="cholesky").fit(x[fit], y[fit])
            predicted[~fit] = model.predict(x[~fit])
            for key, mask in [("val_pct", ~fit), ("train_pct", fit)]:
                actual = 100 * model.score(x[mask], y[mask])
                np.testing.assert_allclose(actual, scores.loc[(name, fold), key], atol=1e-7)
        assert np.all(predicted >= 0)
        rows[name] = np.array(LABELS)[predicted]
        result = rows.assign(correct=predicted == y).groupby(["actor", "fold"]).correct.agg(
            correct="sum", n="size", accuracy="mean").reset_index()
        result["setup"] = name
        per_actor.append(result)
        print(name, "OOF correct", int((y == predicted).sum()), "of", len(y), "speakers", len(result))
    write(rows, "ridge_oof_predictions.csv")
    write(pd.concat(per_actor), "ridge_actor_scores.csv")


if __name__ == "__main__":
    main()
