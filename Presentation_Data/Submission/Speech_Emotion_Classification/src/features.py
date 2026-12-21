"""Acoustic features: one fixed-size row of numbers per recording.

Each feature is first measured on short frames (25 ms, every 10 ms) and then
summarised over the whole clip with statistics such as mean and standard
deviation, so recordings of any length give the same number of features.
Feature names start with their group, which makes it easy to compare sets:

    mfcc_    13 MFCCs, deltas and delta-deltas (spectral envelope, timbre)
    spec_    spectral shape: centroid, bandwidth, rolloff, flatness,
             contrast, zero-crossing rate, flux
    energy_  loudness in dB
    pitch_   fundamental frequency (F0) and voicing
    timing_  duration, pauses and voiced-stretch rhythm

Run on audio after preprocess_audio() (noise reduction and silence trimming).
"""

import numpy as np
import pandas as pd
import librosa

from .splits import load_splits


FEATURE_GROUPS = ("mfcc", "spec", "energy", "pitch", "timing")

N_MFCC = 13
N_MELS = 40
N_FFT = 512
PITCH_FMIN, PITCH_FMAX = 80, 600  # 80 Hz minimum: lower values lock onto rumble
SILENCE_DB = 30  # frames this far below the loudest are pauses, as in trimming


def _frames(sample_rate):
    """25 ms frames and a 10 ms hop, in samples."""
    return round(0.025 * sample_rate), round(0.010 * sample_rate)


def _mean_std(values, name, features):
    """Add the mean and standard deviation of each row of values."""
    values = np.atleast_2d(values)
    for index, row in enumerate(values):
        label = name if len(values) == 1 else f"{name}{index + 1}"
        features[f"{label}_mean"] = float(np.mean(row))
        features[f"{label}_std"] = float(np.std(row))


def _runs(mask):
    """Lengths of consecutive True stretches in a boolean array."""
    padded = np.concatenate([[False], mask, [False]]).astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return edges[1::2] - edges[::2]


def mfcc_features(spectrum_power, sample_rate, features):
    """13 MFCCs plus deltas and delta-deltas: mean and std of each (78)."""
    mel = librosa.feature.melspectrogram(S=spectrum_power, sr=sample_rate, n_mels=N_MELS)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)
    width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 else mfcc.shape[1] - 1)
    _mean_std(mfcc, "mfcc_", features)
    _mean_std(librosa.feature.delta(mfcc, width=width, order=1), "mfcc_d", features)
    _mean_std(librosa.feature.delta(mfcc, width=width, order=2), "mfcc_dd", features)
    return mel


def spectral_features(waveform, magnitude, mel, sample_rate, features):
    """Spectral shape descriptors: mean and std of each (26)."""
    frame, hop = _frames(sample_rate)
    _mean_std(librosa.feature.spectral_centroid(S=magnitude, sr=sample_rate), "spec_centroid", features)
    _mean_std(librosa.feature.spectral_bandwidth(S=magnitude, sr=sample_rate), "spec_bandwidth", features)
    _mean_std(librosa.feature.spectral_rolloff(S=magnitude, sr=sample_rate, roll_percent=0.85), "spec_rolloff", features)
    _mean_std(librosa.feature.spectral_flatness(S=magnitude), "spec_flatness", features)
    contrast = librosa.feature.spectral_contrast(S=magnitude, sr=sample_rate, n_bands=6, fmin=100)
    _mean_std(contrast, "spec_contrast", features)
    zcr = librosa.feature.zero_crossing_rate(waveform, frame_length=frame, hop_length=hop)
    _mean_std(zcr, "spec_zcr", features)
    flux = librosa.onset.onset_strength(S=librosa.power_to_db(mel), sr=sample_rate)
    _mean_std(flux, "spec_flux", features)


def energy_features(energy_db, features):
    """Loudness statistics in dB (5). The level is absolute: it is an emotion cue."""
    features["energy_mean_db"] = float(np.mean(energy_db))
    features["energy_std_db"] = float(np.std(energy_db))
    features["energy_max_db"] = float(np.max(energy_db))
    low, high = np.percentile(energy_db, [5, 95])
    features["energy_range_db"] = float(high - low)
    features["energy_high_ratio"] = float(np.mean(energy_db >= energy_db.max() - 10))


def pitch_features(waveform, sample_rate, features):
    """
    Fundamental frequency (F0) statistics over voiced frames (7).

    Uses librosa.pyin with an 80 Hz minimum, which keeps it from locking onto
    low-frequency rumble. Statistics other than the voiced ratio are NaN when
    fewer than 3 frames are voiced; fill them in the model pipeline.
    """
    _, hop = _frames(sample_rate)
    f0, voiced, _ = librosa.pyin(
        waveform, fmin=PITCH_FMIN, fmax=PITCH_FMAX, sr=sample_rate,
        frame_length=1024, hop_length=hop, resolution=0.25,
    )
    features["pitch_voiced_ratio"] = float(np.mean(voiced))
    names = ("pitch_mean_hz", "pitch_p5_hz", "pitch_p95_hz", "pitch_range_st", "pitch_std_st", "pitch_slope_st_per_s")
    if voiced.sum() < 3:
        features.update({name: np.nan for name in names})
        return voiced

    hz = f0[voiced]
    semitones = 12 * np.log2(hz / np.median(hz))  # relative to the speaker's median
    low, high = np.percentile(hz, [5, 95])
    times = np.flatnonzero(voiced) * hop / sample_rate
    features["pitch_mean_hz"] = float(np.mean(hz))
    features["pitch_p5_hz"] = float(low)
    features["pitch_p95_hz"] = float(high)
    features["pitch_range_st"] = float(12 * np.log2(high / low))
    features["pitch_std_st"] = float(np.std(semitones))
    features["pitch_slope_st_per_s"] = float(np.polyfit(times, semitones, 1)[0]) if np.ptp(times) > 0 else 0.0
    return voiced


def timing_features(waveform, energy_db, voiced, sample_rate, features):
    """Duration, pauses between words, and voiced-stretch rhythm (5)."""
    _, hop = _frames(sample_rate)
    frame_seconds = hop / sample_rate
    duration = waveform.shape[-1] / sample_rate
    pauses = energy_db < energy_db.max() - SILENCE_DB
    stretches = _runs(voiced)
    stretches = stretches[stretches >= 3]  # at least 30 ms

    features["timing_duration_s"] = float(duration)
    features["timing_pause_ratio"] = float(np.mean(pauses))
    features["timing_pause_count"] = int(np.sum(_runs(pauses) >= round(0.1 / frame_seconds)))
    features["timing_voiced_rate"] = float(len(stretches) / duration)
    features["timing_voiced_mean_s"] = float(stretches.mean() * frame_seconds) if len(stretches) else 0.0


def extract_features(waveform, sample_rate):
    """
    Compute all features of one recording.

    Parameters:
        waveform: Samples after preprocess_audio(), shape (samples,) or
            (channels, samples); channels are averaged.
        sample_rate: Sampling rate in Hz.

    Returns:
        dict of feature name to value, always in the same order (121 features).
    """

    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=0)
    frame, hop = _frames(sample_rate)
    if waveform.size < 5 * hop + frame or not np.isfinite(waveform).all() or not np.any(waveform):
        raise ValueError("Audio must be finite, not silent, and at least about 75 ms long.")

    magnitude = np.abs(librosa.stft(waveform, n_fft=N_FFT, hop_length=hop, win_length=frame))
    energy = librosa.feature.rms(y=waveform, frame_length=frame, hop_length=hop)[0]
    energy_db = 20 * np.log10(energy + 1e-10)

    features = {}
    mel = mfcc_features(magnitude**2, sample_rate, features)
    spectral_features(waveform, magnitude, mel, sample_rate, features)
    energy_features(energy_db, features)
    voiced = pitch_features(waveform, sample_rate, features)
    length = min(len(voiced), len(energy_db))
    timing_features(waveform, energy_db[:length], voiced[:length], sample_rate, features)
    return features


def feature_columns(table, groups=FEATURE_GROUPS):
    """Names of the feature columns that belong to the given groups."""
    unknown = set(groups) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"Unknown feature groups: {sorted(unknown)}")
    return [column for column in table.columns if column.split("_")[0] in groups]


def load_features(path="data/processed/features.csv", splits_path="data/splits.csv"):
    """Read the feature table joined with the speaker split (actor, emotion, split, fold)."""
    features = pd.read_csv(path)
    table = load_splits(splits_path).merge(features, on="filename", how="inner", validate="one_to_one")
    if len(table) != len(features):
        raise ValueError("Some feature rows have no entry in the split file.")
    return table
