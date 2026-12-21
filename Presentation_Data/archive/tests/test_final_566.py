"""Small offline checks for the selected production feature layout and estimator."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import soundfile as sf
import numpy as np
import pandas as pd
import pipeline_566 as pipe
from final_model_566 import fit_model, make_pipeline, score


class FinalModelTests(unittest.TestCase):
    def setUp(self):
        self.base = pd.DataFrame(np.ones((2, 242)), columns=[
            ("pitch_" if j < 34 else "mfcc_") + str(j) for j in range(242)])
        self.selected = [f"comp_{j}" for j in reversed(range(128))]
        self.extra = pd.DataFrame(np.ones((2, 325)), columns=[
            f"{prefix}_{j}" for prefix,n in [("t2",1),("t3",108),("eg",88),("comp",128)]
            for j in range(n)])

    def test_training_selection_order_is_preserved(self):
        x = pipe.assemble(self.base, self.extra, self.selected)
        self.assertEqual(x.shape, (2, 566))
        self.assertEqual(list(x.columns[-128:]), self.selected)
        self.assertNotIn("t2_0", x.columns)

    def test_misaligned_audio_rejected(self):
        with self.assertRaises(ValueError):
            pipe.assemble(self.base, self.extra.iloc[::-1], self.selected)

    def test_weighting_and_model_parameters(self):
        x = pipe.assemble(self.base, self.extra, self.selected)
        model = make_pipeline(x.columns)
        scaled = model["weight"].transform(np.ones((1, 566)))
        np.testing.assert_array_equal(scaled[0, :34], np.full(34, 1.5))
        np.testing.assert_array_equal(scaled[0, 34:], np.ones(532))
        self.assertEqual((model["svc"].C, model["svc"].gamma, model["svc"].kernel), (2, "scale", "rbf"))

    def test_metadata_rejected(self):
        with self.assertRaisesRegex(ValueError, "metadata"):
            pipe.assemble(self.base.rename(columns={"pitch_0": "actor"}), self.extra, self.selected)

    def test_mismatched_schema_rejected(self):
        saved = dict(selected_compare=self.selected, columns=[])
        with self.assertRaisesRegex(ValueError, "order"):
            pipe.model_input(self.base, self.extra, saved)

    def test_evaluation_speaker_cannot_be_in_training(self):
        with self.assertRaisesRegex(ValueError, "seen in training"):
            score({"train_actors": ["1010"]}, pd.DataFrame({"actor": ["1010"]}), self.base, self.extra)

    def test_fitting_preserves_selection_and_handles_missing_values(self):
        rng = np.random.default_rng(8)
        labels = list(pipe.LABELS) * 6
        rows = pd.DataFrame({"actor": np.repeat(["1", "2", "3"], 12), "emotion": labels})
        base = pd.DataFrame(rng.normal(size=(36, 242)), columns=self.base.columns)
        base.iloc[0, 2] = np.nan
        extra_columns = [c for c in self.extra if not c.startswith("comp_")]
        extra_columns += [f"comp_{i}" for i in range(6373)]
        extra = pd.DataFrame(rng.normal(size=(36, len(extra_columns))), columns=extra_columns)
        bundle = fit_model(rows.iloc[:24], base.iloc[:24], extra.iloc[:24])
        self.assertEqual(len(bundle["selected_compare"]), 128)
        self.assertEqual(bundle["columns"][-128:], bundle["selected_compare"])
        self.assertAlmostEqual(bundle["model"]["impute"].statistics_[2], base.iloc[:24, 2].median())
        predictions, _ = score(bundle, rows.iloc[24:], base.iloc[24:], extra.iloc[24:])
        self.assertEqual(len(predictions), 12)
        self.assertFalse(bundle["augmentation"])

    def test_stereo_wav_matches_cached_features_and_changed_audio_invalidates_cache(self):
        try:
            pipe.smile.init()
        except ModuleNotFoundError as exc:
            if exc.name == "opensmile":
                self.skipTest("Install requirements-566.txt to run the WAV integration test")
            raise
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "audio").mkdir()
            path = root / "audio" / "example.wav"
            t = np.arange(22050) / 22050
            wave = np.sin(2 * np.pi * (200 * t + 45 * t**2)) * (0.25 + 0.2 * np.sin(19*t))
            sf.write(path, np.column_stack((wave, wave/2)), 22050)
            index = pd.Index([path.name], name="filename")
            with patch.object(pipe, "DATA", root), patch.object(pipe, "CACHE", root / "cache"):
                base, extra = pipe.features(index, "train", workers=1)
                selected = list(extra.columns[-128:])
                expected = pipe.assemble(base, extra, selected)
                saved = dict(selected_compare=selected, columns=expected.columns.tolist())
                actual = pipe.recording_row(path, saved)
                pd.testing.assert_frame_equal(expected.reset_index(drop=True), actual)
                with patch.object(pipe, "extract_batch", side_effect=AssertionError("cache missed")):
                    pipe.features(index, "train", workers=1)
                sf.write(path, np.zeros(16000), 16000)
                with self.assertRaisesRegex(ValueError, "non-silent"):
                    pipe.features(index, "train", workers=1)
