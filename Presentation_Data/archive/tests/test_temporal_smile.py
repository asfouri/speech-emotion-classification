"""Regression checks for the temporal / OpenSMILE experiment."""
import unittest
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

from extract_temporal_smile import temporal
from prepare_temporal_smile import GRID, columns, select_compare
from benchmark_temporal_smile import REF, classifier


class TemporalSmileTests(unittest.TestCase):
    def test_bins_follow_audio_order(self):
        t = np.arange(16000)/16000
        tone = np.sin(2*np.pi*220*t).astype("float32")
        rising = temporal(np.r_[.1*tone, tone])
        falling = temporal(np.r_[tone, .1*tone])
        self.assertEqual(rising.shape, (360,))
        self.assertGreater(rising[36+13]-rising[13], 15)
        self.assertGreater(falling[13]-falling[36+13], 15)
        self.assertAlmostEqual(rising[17], 220, delta=5)

    def test_all_designs_preserve_reference(self):
        self.assertEqual(len(set(GRID)), 16)
        for t, s in GRID:
            cols = columns(t, s)
            np.testing.assert_array_equal(cols[:242], np.arange(242))
            self.assertEqual(len(np.unique(cols)), 242 + 36*t +
                             {"none": 0, "eGeMAPS": 88, "ComParE": 128, "both": 216}[s])
            self.assertTrue(cols.max() < 818)

    def test_selection_cannot_use_held_out_data(self):
        x = np.random.default_rng(42).normal(size=(120, 180))
        y = np.arange(120) % 6
        fit = np.arange(120) < 90
        before = select_compare(x, fit, y)
        x[~fit] = 1e12
        y[~fit] = 0
        np.testing.assert_array_equal(before, select_compare(x, fit, y))

    def test_weighted_kernel_predictions(self):
        x = np.random.default_rng(22).normal(size=(180, 330))
        y = np.arange(144) % 6
        scale = StandardScaler().fit(x[:144])
        x = scale.transform(x)
        mask = np.arange(242) % 3 == 1
        clf = classifier(REF, x.shape[1], mask)()
        actual = clf.fit(x[:144], y).predict(x[144:])
        x[:, np.flatnonzero(mask)] *= 1.5
        expected = SVC(C=2).fit(x[:144], y).predict(x[144:])
        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()

