"""Leakage controls and scoring checks for speaker-independent model comparisons."""
import unittest

from benchmark_generalization import BASELINE, configs, metrics, predictions, reduce_features
from prepare_generalization import fit_mask
from report_generalization import choose, rank
import numpy as np
import pandas as pd
from sklearn.svm import SVC


class GeneralizationTests(unittest.TestCase):
    def test_smaller_sets_are_nested_whole_speakers(self):
        actors = np.repeat(np.arange(30), 5)
        folds = actors % 5
        prev = set()
        for size in (25, 50, 75, 100):
            fit = fit_mask(folds, actors, (2, 4), size)
            chosen = set(actors[fit])
            self.assertTrue(prev < chosen)
            self.assertFalse(set(folds[fit]) & {2, 4})
            self.assertFalse(chosen & set(actors[~fit]))
            prev = chosen

    def test_no_validation_effect_on_reduction(self):
        x = np.random.default_rng(3).normal(size=(260, 350))
        y = np.arange(len(x)) % 6
        fit = np.arange(len(x)) < 230
        for block in ("anova160", "pca100"):
            first = reduce_features(x, y, fit, block)
            changed = x.copy()
            changed[~fit] *= 1e5
            other = y.copy()
            other[~fit] = 0
            second = reduce_features(changed, other, fit, block)
            np.testing.assert_allclose(first[fit], second[fit])

    def test_kernel_matches_sklearn(self):
        x = np.random.default_rng(11).normal(size=(200, 60))
        y = np.arange(200) % 6
        fit = np.arange(200) % 5 != 0
        for model, _, pred in predictions(x, y, fit, {BASELINE, "all_rbf_C2_g0.25"}):
            scale = 1 if model == BASELINE else .25
            gamma = scale / (x.shape[1] * x[fit].var())
            direct = SVC(C=2, gamma=gamma).fit(x[fit], y[fit])
            np.testing.assert_array_equal(direct.predict(x), pred)
        self.assertEqual(len(set(c[0] for c in configs())), 52)

    def test_gap_rule_rejects_cancelling_signed_gaps_and_trivial_models(self):
        rows = []
        for name, val, gaps in [(BASELINE, 61, [30, 31]), ("unstable", 60.8, [-6, 6]),
                                ("stable", 60.2, [3, 4]), ("weak", 48, [0, 1])]:
            for fold, gap in enumerate(gaps):
                rows.append(dict(setup=name, width=566, fold=fold, train_pct=val+gap, val_pct=val,
                                 gap_pp=gap, balanced_pct=val, macro_f1_pct=val))
        selected = choose(rank(pd.DataFrame(rows), 2))
        self.assertEqual(selected["accuracy"], BASELINE)
        self.assertEqual(selected["gap5"], "stable")
        self.assertEqual(selected["near_best"], "stable")

    def test_scores_exclude_unused_rows(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        pred = np.array([0, 1, 1, 1, 1, 0])
        result = metrics(y, pred, np.arange(6) < 2, np.isin(np.arange(6), [2, 3]))
        self.assertEqual(result["train_pct"], 100)
        self.assertEqual(result["val_pct"], 50)
        self.assertEqual(result["gap_pp"], 50)
