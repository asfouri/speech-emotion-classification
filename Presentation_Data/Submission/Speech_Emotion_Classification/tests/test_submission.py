"""Reproduce the submitted test set predictions from the bundled unscaled inputs."""
import unittest
import joblib
import pandas as pd
import numpy as np
import ridge_320 as ridge


class SubmissionTests(unittest.TestCase):
    def test_replay_reserved_speakers(self):
        bundle = joblib.load(ridge.MODEL)
        train, test = ridge.audio.partitions()
        self.assertSetEqual(set(train.actor), set(bundle["train_actors"]))
        base, extra = ridge.heldout_inputs(test, bundle)
        predictions, metrics = ridge.score(bundle, test, base, extra)
        recorded = pd.read_csv(ridge.OUT / "predictions.csv").set_index("filename")
        self.assertTrue(test.index.equals(recorded.index))
        np.testing.assert_array_equal(predictions, recorded.predicted)
        self.assertAlmostEqual(metrics["accuracy"], 914 / 1552)

    def test_replay_rejects_changed_input_order(self):
        _, test = ridge.audio.partitions()
        with self.assertRaisesRegex(ValueError, "filenames"):
            ridge.heldout_inputs(test.iloc[::-1], joblib.load(ridge.MODEL))
