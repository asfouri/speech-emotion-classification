"""Check the preprocessing steps (filters, silence trimming) on synthetic signals."""

import unittest

import numpy as np

from src.preprocessing import (
    highpass_filter,
    preprocess_audio,
    reduce_noise,
    silence_bounds,
    trim_silence,
    wiener_filter,
)


SAMPLE_RATE = 16000


def tone(frequency, seconds=1.0):
    time = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return np.sin(2 * np.pi * frequency * time).astype(np.float32)


def rms(signal):
    # Skip the edges, where any filter has a short transient.
    middle = signal[..., SAMPLE_RATE // 10 : -SAMPLE_RATE // 10]
    return np.sqrt(np.mean(np.square(middle, dtype=np.float64)))


class HighpassFilterTest(unittest.TestCase):
    def test_removes_rumble_below_cutoff(self):
        filtered = highpass_filter(tone(20), SAMPLE_RATE, cutoff_hz=80)
        self.assertLess(rms(filtered), 0.01 * rms(tone(20)))  # more than 40 dB lower

    def test_keeps_speech_frequencies(self):
        for frequency in (300, 1000, 4000):
            filtered = highpass_filter(tone(frequency), SAMPLE_RATE, cutoff_hz=80)
            self.assertAlmostEqual(rms(filtered) / rms(tone(frequency)), 1, delta=0.01)

    def test_mixture_keeps_only_the_high_tone(self):
        filtered = highpass_filter(tone(20) + tone(1000), SAMPLE_RATE, cutoff_hz=80)
        error = filtered - tone(1000)
        self.assertLess(rms(error), 0.01)

    def test_does_not_shift_the_signal_in_time(self):
        # Random noise never repeats, so only the true shift lines up.
        signal = np.random.default_rng(0).standard_normal(SAMPLE_RATE).astype(np.float32)
        filtered = highpass_filter(signal, SAMPLE_RATE, cutoff_hz=80)
        lags = np.arange(-20, 21)
        best = lags[np.argmax([np.dot(np.roll(filtered, lag), signal) for lag in lags])]
        self.assertEqual(best, 0)

    def test_keeps_shape_and_dtype_for_stereo(self):
        stereo = np.stack([tone(1000), tone(500)])
        filtered = highpass_filter(stereo, SAMPLE_RATE)
        self.assertEqual(filtered.shape, stereo.shape)
        self.assertEqual(filtered.dtype, np.float32)

    def test_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            highpass_filter(tone(1000), SAMPLE_RATE, cutoff_hz=0)
        with self.assertRaises(ValueError):
            highpass_filter(tone(1000), SAMPLE_RATE, cutoff_hz=SAMPLE_RATE)
        with self.assertRaises(ValueError):
            highpass_filter(np.array([0.0, np.nan, 0.0]), SAMPLE_RATE)
        with self.assertRaises(ValueError):
            highpass_filter(np.array([]), SAMPLE_RATE)


def noisy_speech_like(noise_level=0.01):
    """1 kHz bursts with pauses (like words) plus steady white noise."""
    clean = np.zeros(2 * SAMPLE_RATE, dtype=np.float32)
    burst = 0.1 * tone(1000, 0.4)
    for start in (0.3, 1.2):
        index = int(start * SAMPLE_RATE)
        clean[index : index + burst.size] = burst
    noise = noise_level * np.random.default_rng(1).standard_normal(clean.size).astype(np.float32)
    return clean, clean + noise


def segment_rms(signal, start, end):
    return np.sqrt(np.mean(np.square(signal[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)], dtype=np.float64)))


class WienerFilterTest(unittest.TestCase):
    def test_brings_noisy_signal_closer_to_clean(self):
        clean, noisy = noisy_speech_like()
        filtered = wiener_filter(noisy, SAMPLE_RATE)
        before = np.sqrt(np.mean((noisy - clean) ** 2))
        after = np.sqrt(np.mean((filtered - clean) ** 2))
        self.assertLess(after, before / 2)  # error at least 6 dB lower

    def test_turns_down_noise_in_pauses(self):
        _, noisy = noisy_speech_like()
        filtered = wiener_filter(noisy, SAMPLE_RATE, min_gain_db=-20)
        ratio = segment_rms(filtered, 0.8, 1.1) / segment_rms(noisy, 0.8, 1.1)
        self.assertLess(ratio, 10 ** (-15 / 20))  # pause at least 15 dB quieter

    def test_keeps_speech_level(self):
        _, noisy = noisy_speech_like()
        filtered = wiener_filter(noisy, SAMPLE_RATE)
        ratio = segment_rms(filtered, 0.35, 0.65) / segment_rms(noisy, 0.35, 0.65)
        self.assertAlmostEqual(20 * np.log10(ratio), 0, delta=0.5)  # within 0.5 dB

    def test_keeps_shape_and_dtype_for_stereo(self):
        _, noisy = noisy_speech_like()
        stereo = np.stack([noisy, noisy[::-1]])
        filtered = wiener_filter(stereo, SAMPLE_RATE)
        self.assertEqual(filtered.shape, stereo.shape)
        self.assertEqual(filtered.dtype, np.float32)

    def test_silence_stays_silent(self):
        filtered = wiener_filter(np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)
        self.assertTrue(np.all(filtered == 0))

    def test_rejects_invalid_settings(self):
        _, noisy = noisy_speech_like()
        for settings in ({"noise_percentile": 0}, {"noise_percentile": 100}, {"min_gain_db": 3}, {"smoothing": 1}):
            with self.assertRaises(ValueError):
                wiener_filter(noisy, SAMPLE_RATE, **settings)


class ReduceNoiseTest(unittest.TestCase):
    def test_is_highpass_then_wiener(self):
        _, noisy = noisy_speech_like()
        expected = wiener_filter(highpass_filter(noisy, SAMPLE_RATE), SAMPLE_RATE)
        np.testing.assert_allclose(reduce_noise(noisy, SAMPLE_RATE), expected)


def padded_speech(lead=0.5, trail=0.7, pause=0.0):
    """Silence (with faint noise), 1 kHz "speech", optional pause, silence."""
    rng = np.random.default_rng(2)
    parts = [np.zeros(int(lead * SAMPLE_RATE)), 0.1 * tone(1000, 0.5)]
    if pause:
        parts += [np.zeros(int(pause * SAMPLE_RATE)), 0.1 * tone(1000, 0.5)]
    parts.append(np.zeros(int(trail * SAMPLE_RATE)))
    signal = np.concatenate(parts).astype(np.float32)
    return signal + 1e-4 * rng.standard_normal(signal.size).astype(np.float32)  # about -80 dBFS


HOP = SAMPLE_RATE // 100  # 10 ms: the detection resolution


class TrimSilenceTest(unittest.TestCase):
    def test_finds_speech_edges(self):
        start, end = silence_bounds(padded_speech(), SAMPLE_RATE, padding_ms=0)
        self.assertAlmostEqual(start, 0.5 * SAMPLE_RATE, delta=2 * HOP)
        self.assertAlmostEqual(end, 1.0 * SAMPLE_RATE, delta=2 * HOP)

    def test_keeps_padding_around_speech(self):
        start, end = silence_bounds(padded_speech(), SAMPLE_RATE, padding_ms=50)
        self.assertAlmostEqual(start, 0.45 * SAMPLE_RATE, delta=2 * HOP)
        self.assertAlmostEqual(end, 1.05 * SAMPLE_RATE, delta=2 * HOP)

    def test_keeps_pauses_between_words(self):
        trimmed = trim_silence(padded_speech(pause=0.3), SAMPLE_RATE, padding_ms=0)
        # 1.3 s of speech and pause, plus up to 2 hops of slack at each edge.
        self.assertAlmostEqual(trimmed.size, 1.3 * SAMPLE_RATE, delta=4 * HOP)

    def test_ignores_an_isolated_click_before_speech(self):
        signal = padded_speech()
        signal[800:1200] += 0.05 * tone(2000, 0.025)  # 25 ms click at 0.05 s
        start, _ = silence_bounds(signal, SAMPLE_RATE, padding_ms=0)
        self.assertAlmostEqual(start, 0.5 * SAMPLE_RATE, delta=2 * HOP)

    def test_keeps_a_short_sound_close_to_speech(self):
        signal = padded_speech()
        onset = int(0.4 * SAMPLE_RATE)  # 60 ms sound, 40 ms before speech (like "it's")
        signal[onset : onset + 960] += 0.05 * tone(2000, 0.06)
        start, _ = silence_bounds(signal, SAMPLE_RATE, padding_ms=0)
        self.assertAlmostEqual(start, 0.4 * SAMPLE_RATE, delta=2 * HOP)

    def test_pure_silence_is_left_unchanged(self):
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        self.assertEqual(trim_silence(silence, SAMPLE_RATE).size, silence.size)

    def test_trims_stereo_channels_together(self):
        signal = padded_speech()
        trimmed = trim_silence(np.stack([signal, signal]), SAMPLE_RATE)
        self.assertEqual(trimmed.shape[0], 2)
        self.assertLess(trimmed.shape[1], signal.size)

    def test_rejects_invalid_settings(self):
        with self.assertRaises(ValueError):
            silence_bounds(padded_speech(), SAMPLE_RATE, top_db=0)
        for setting in ("padding_ms", "merge_gap_ms", "min_sound_ms"):
            with self.assertRaises(ValueError):
                silence_bounds(padded_speech(), SAMPLE_RATE, **{setting: -1})


class PreprocessAudioTest(unittest.TestCase):
    def test_is_reduce_noise_then_trim(self):
        signal = padded_speech()
        expected = trim_silence(reduce_noise(signal, SAMPLE_RATE), SAMPLE_RATE)
        np.testing.assert_allclose(preprocess_audio(signal, SAMPLE_RATE), expected)


if __name__ == "__main__":
    unittest.main()
