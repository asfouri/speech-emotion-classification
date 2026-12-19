"""Check the acoustic features on synthetic signals with known properties."""

import unittest

import numpy as np
import pandas as pd

from src.features import FEATURE_GROUPS, extract_features, feature_columns


SAMPLE_RATE = 16000


def voice(f0=200, seconds=1.0, amplitude=0.1):
    """Harmonic signal like a sustained vowel: f0 plus 9 harmonics."""
    time = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    signal = sum(np.sin(2 * np.pi * k * f0 * time) / k for k in range(1, 11))
    return (amplitude * signal / np.max(np.abs(signal))).astype(np.float32)


def noise(seconds=1.0, amplitude=0.1):
    return (amplitude * np.random.default_rng(0).standard_normal(int(SAMPLE_RATE * seconds))).astype(np.float32)


class FeatureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vowel = extract_features(voice(), SAMPLE_RATE)

    def test_returns_121_named_features_in_a_fixed_order(self):
        self.assertEqual(len(self.vowel), 121)
        self.assertEqual(list(self.vowel), list(extract_features(voice(150), SAMPLE_RATE)))
        self.assertTrue(all(name.split("_")[0] in FEATURE_GROUPS for name in self.vowel))

    def test_group_sizes(self):
        sizes = {group: sum(name.startswith(group + "_") for name in self.vowel) for group in FEATURE_GROUPS}
        self.assertEqual(sizes, {"mfcc": 78, "spec": 26, "energy": 5, "pitch": 7, "timing": 5})

    def test_all_values_are_finite_for_a_voiced_signal(self):
        self.assertTrue(np.all(np.isfinite(list(self.vowel.values()))))

    def test_measures_pitch(self):
        self.assertAlmostEqual(self.vowel["pitch_mean_hz"], 200, delta=6)  # within 3%
        self.assertGreater(self.vowel["pitch_voiced_ratio"], 0.8)
        self.assertLess(self.vowel["pitch_std_st"], 0.2)  # steady pitch

    def test_noise_is_mostly_unvoiced_and_brighter(self):
        hiss = extract_features(noise(), SAMPLE_RATE)
        self.assertLess(hiss["pitch_voiced_ratio"], 0.2)
        self.assertGreater(hiss["spec_flatness_mean"], self.vowel["spec_flatness_mean"])
        self.assertGreater(hiss["spec_centroid_mean"], self.vowel["spec_centroid_mean"])

    def test_energy_follows_loudness(self):
        loud = extract_features(voice(amplitude=1.0), SAMPLE_RATE)
        self.assertAlmostEqual(loud["energy_mean_db"] - self.vowel["energy_mean_db"], 20, delta=0.5)

    def test_timing_measures_duration_and_pauses(self):
        gap = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32)
        features = extract_features(np.concatenate([voice(seconds=0.8), gap, voice(seconds=0.8)]), SAMPLE_RATE)
        self.assertAlmostEqual(features["timing_duration_s"], 2.0, delta=0.01)
        self.assertEqual(features["timing_pause_count"], 1)
        self.assertAlmostEqual(features["timing_pause_ratio"], 0.2, delta=0.03)
        self.assertEqual(self.vowel["timing_pause_count"], 0)

    def test_rejects_silent_or_too_short_audio(self):
        with self.assertRaises(ValueError):
            extract_features(np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)
        with self.assertRaises(ValueError):
            extract_features(voice(seconds=0.05), SAMPLE_RATE)

    def test_feature_columns_selects_groups(self):
        table = pd.DataFrame([{"filename": "x.wav", **self.vowel}])
        self.assertEqual(len(feature_columns(table)), 121)
        self.assertEqual(len(feature_columns(table, ["pitch", "timing"])), 12)
        with self.assertRaises(ValueError):
            feature_columns(table, ["chroma"])


if __name__ == "__main__":
    unittest.main()
