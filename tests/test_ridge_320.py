"""Offline checks for the independent 320-feature Ridge model."""
from io import BytesIO
import unittest

import ridge_320 as ridge
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import f_classif


class RidgeTests(unittest.TestCase):
    def test_live_outputs_are_separate_from_the_archive(self):
        self.assertEqual(ridge.MODEL, ridge.audio.ROOT / "models" / "emotion_ridge_320.joblib")
        self.assertEqual(ridge.OUT, ridge.audio.ROOT / "Presentation_Data" / "results" / "ridge_320")

    def test_selection_skips_constants_and_uses_stable_order(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(60, 566))
        x[:, 0] = 1
        y = np.arange(60) % 6
        x[:, 2] = x[:, 1] = y + rng.normal(scale=.1, size=len(y))
        idx = ridge.anova_indices(x, y)
        self.assertEqual(len(set(idx)), 320)
        self.assertNotIn(0, idx)
        np.testing.assert_array_equal(idx[:2], [1, 2])

    def test_fit_save_predict_and_order(self):
        rng = np.random.default_rng(23)
        rows = pd.DataFrame({"actor": np.repeat(["1", "2", "3"], 18),
                             "emotion": list(ridge.audio.LABELS) * 9})
        base = pd.DataFrame(rng.normal(size=(54, 242)), columns=[
            ("pitch_" if i < 34 else "mfcc_") + str(i) for i in range(242)])
        base.iloc[0, 4] = np.nan
        extra = pd.DataFrame(rng.normal(size=(54, 6569)), columns=[
            f"{key}_{i}" for key, count in [("t3", 108), ("eg", 88), ("comp", 6373)]
            for i in range(count)])
        bundle = ridge.fit_model(rows[:36], base[:36], extra[:36])
        with BytesIO() as stream:
            joblib.dump(bundle, stream)
            stream.seek(0)
            saved = joblib.load(stream)
        model = saved["model"]
        self.assertEqual(model["ridge"].alpha, 100)
        self.assertEqual(model["ridge"].solver, "cholesky")
        self.assertEqual(model["ridge"].n_features_in_, 320)
        self.assertFalse(saved["augmentation"])
        frame = ridge.audio.model_input(base, extra, saved)
        z = model[:3].transform(frame)
        order = np.argsort(-f_classif(z[:36], rows.emotion[:36])[0], kind="stable")[:320]
        self.assertEqual(saved["selected_features"], frame.columns[order].tolist())
        np.testing.assert_allclose(model[:-1].transform(frame), z[:, order])
        predictions, _ = ridge.score(saved, rows[36:], base[36:], extra[36:])
        np.testing.assert_array_equal(predictions, bundle["model"].predict(frame.iloc[36:]))
        with self.assertRaisesRegex(ValueError, "seen in training"):
            ridge.score(saved, rows[:18], base[:18], extra[:18])

    def test_refitting_relearns_feature_ranking(self):
        rng = np.random.default_rng(52)
        cols = [("pitch_" if j < 34 else "mfcc_") + str(j) for j in range(566)]
        frame = pd.DataFrame(rng.normal(size=(90, 566)), columns=cols)
        y = np.arange(90) % 6
        frame.iloc[:, 110] = y + rng.normal(scale=.01, size=len(y))
        frame.iloc[:, 300] = 0.0
        model = ridge.make_pipeline(frame.columns).fit(frame, y)
        self.assertEqual(model["anova"].indices_[0], 110)
        self.assertNotIn(300, model["anova"].indices_)
        new_frame = frame.copy()
        new_frame.iloc[:, 300] = frame.iloc[:, 110]
        new_frame.iloc[:, 110] = 0.0
        for candidate in (clone(model), model):
            candidate.fit(new_frame, y)
            self.assertEqual(candidate["anova"].indices_[0], 300)
            self.assertNotIn(110, candidate["anova"].indices_)
            self.assertEqual(candidate[:-1].get_feature_names_out()[0], cols[300])
            self.assertEqual(candidate[:-1].transform(new_frame).shape, (90, 320))

    def test_insufficient_columns_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonconstant"):
            ridge.anova_indices(np.zeros((18, 566)), np.arange(18) % 6)
