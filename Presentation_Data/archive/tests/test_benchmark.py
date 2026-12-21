"""Small regression checks for the benchmark, with synthetic data only."""
import unittest
import numpy as np
import pandas as pd

from benchmark_setups import metrics, predict_rbf
from benchmark_variants import configure
from rank_setups import summarize


class BenchmarkTests(unittest.TestCase):
    def test_kernel_matches_normal_svc(self):
        rng = np.random.default_rng(94)
        x = pd.DataFrame(rng.normal(size=(180, 10)), columns=[f"energy_{i}" for i in range(10)])
        x.loc[4, "energy_1"] = np.nan
        y = np.arange(144) % 6
        for setting in ("balanced", "rbf_c=2_gamma=0.003", "pca_0.95", "prosody_x1.5"):
            clf, _ = configure(setting, x.columns)
            a, b = x.iloc[:144], x.iloc[144:]
            expected = clf.fit(a, y).predict(b)
            actual, count = predict_rbf(clf, a, b, y)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(count, clf[-1].n_features_in_)

    def test_aggregation(self):
        rows = []
        for variant in ("reference", "better", "broken"):
            for fold in range(5):
                truth = np.arange(6)
                pred = truth.copy()
                if variant == "reference":
                    pred[0] = 1
                err = "test failure" if variant == "broken" and fold == 4 else np.nan
                rows.append(dict(source="highpass", setup=variant, model="SVC", fold=fold, n_val=6,
                                 features=121, error=err, **metrics(truth, pred)))
        data = pd.DataFrame(rows).sample(frac=1, random_state=0)
        sizes = dict.fromkeys(range(5), 6)
        ranked, excluded = summarize(data, sizes)
        self.assertEqual(list(ranked.setup), ["better", "reference"])
        self.assertEqual(list(excluded.setup), ["broken"])
        self.assertEqual(list(ranked.folds_won), [5, 0])
        self.assertAlmostEqual(ranked.gain_pp.iloc[0], 100 / 6)
        with self.assertRaises(ValueError):
            summarize(pd.concat([data, data.iloc[:1]]), sizes)

    def test_f1_is_unweighted(self):
        y = [0, 0, 0, 1, 2, 3, 4, 5]
        scores = metrics(y, [0] * len(y))
        self.assertAlmostEqual(scores["macro_f1"], (6 / 11) / 6)
        self.assertAlmostEqual(scores["balanced_accuracy"], 1 / 6)


if __name__ == "__main__":
    unittest.main()

