"""Temporal statistics and openSMILE functionals shared by the benchmark and final model."""
from importlib.util import find_spec
from pathlib import Path
import sys

import numpy as np
from scipy.fft import dct, irfft, rfft

PARTS = (2, 3, 5)
FIELDS = [f"mfcc{i}" for i in range(1, 14)] + ["energy_db", "centroid", "zcr", "periodicity", "pitch_hz"]


def mel_filters():
    """Build forty triangular mel filters, from zero to the 8 kHz Nyquist limit."""
    edges = 700 * np.expm1(np.linspace(0, np.log1p(8000/700), 42))
    freqs = np.fft.rfftfreq(512, 1/16000)
    left = (freqs - edges[:-2, None]) / np.diff(edges)[:-1, None]
    right = (edges[2:, None] - freqs) / np.diff(edges)[1:, None]
    return np.maximum(0, np.minimum(left, right)).astype(np.float32)


MEL = mel_filters()
WINDOW = np.hanning(400).astype(np.float32)


def temporal(audio, bins=PARTS):
    """Describe ordered time bins, keeping time order, using 25 ms frames and 10 ms steps."""
    frames = np.lib.stride_tricks.sliding_window_view(audio, 400)[::160]
    if len(frames) < max(bins):
        raise ValueError("Recording too short for temporal bins")
    spec = np.abs(rfft(frames * WINDOW, n=512))
    mfcc = dct(10*np.log10(np.maximum(spec**2 @ MEL.T, 1e-10)), norm="ortho")[:, :13]
    energy = 10*np.log10(np.maximum(np.mean(frames**2, axis=1), 1e-12))
    centroid = (spec @ np.fft.rfftfreq(512, 1/16000)) / np.maximum(spec.sum(axis=1), 1e-10)
    zcr = np.mean(np.diff(np.signbit(frames), axis=1), axis=1)
    # Approximate pitch from normalized autocorrelation at 80-600 Hz. Missing for unvoiced frames.
    centered = frames - frames.mean(axis=1, keepdims=True)
    corr = irfft(abs(rfft(centered, n=800))**2, n=800)
    corr = corr[:, 27:201] / np.maximum(corr[:, :1], 1e-9)
    periodicity = corr.max(axis=1)
    pitch = 16000 / (27 + corr.argmax(axis=1))
    pitch[(periodicity < .35) | (energy < energy.max()-35)] = np.nan
    frame_table = np.column_stack((mfcc, energy, centroid, zcr, periodicity, pitch))
    values = []
    for parts in bins:
        for section in np.array_split(frame_table, parts):
            voiced = section[np.isfinite(section[:, -1]), -1]
            for fn in (np.mean, np.std):
                values.extend(fn(section[:, :-1], axis=0))
                values.append(fn(voiced) if voiced.size else np.nan)
    return np.asarray(values, dtype=np.float32)


def init():
    """Load the two openSMILE extractors. Call once per process, before names() or descriptors()."""
    # Older project environments installed openSMILE into a separate prefix.
    if find_spec("opensmile") is None:
        prefix = Path(__file__).resolve().parents[1] / ".validation"
        for folder in (prefix / "smile_arrow", prefix / "smile" / "Lib" / "site-packages"):
            if folder.is_dir() and str(folder) not in sys.path:
                sys.path.append(str(folder))
    import opensmile as sm
    global eg, comp
    eg = sm.Smile(feature_set=sm.FeatureSet.eGeMAPSv02, feature_level=sm.FeatureLevel.Functionals)
    comp = sm.Smile(feature_set=sm.FeatureSet.ComParE_2016, feature_level=sm.FeatureLevel.Functionals)


def names(bins=PARTS):
    """Return the descriptor names, in the order of descriptors()."""
    return [f"t{n}_bin{i}_{stat}_{field}" for n in bins for i in range(1, n+1)
            for stat in ("mean", "std") for field in FIELDS] + [
                "eg_" + c for c in eg.feature_names] + ["comp_" + c for c in comp.feature_names]


def descriptors(x, sr, name, bins=PARTS):
    """Extract temporal and openSMILE descriptors in the same order as names()."""
    if x.ndim != 1 or sr != 16000 or not np.isfinite(x).all():
        raise ValueError(f"Unexpected audio in {name}")
    smile = eg(x, sr).ravel()
    compare = comp(x, sr).ravel()
    if smile.size != 88 or compare.size != 6373 or not np.isfinite(smile).any() or not np.isfinite(compare).any():
        raise ValueError(f"Failed OpenSMILE extraction on {name}")
    row = np.concatenate([temporal(x, bins), smile, compare]).astype(np.float32)
    row[~np.isfinite(row)] = np.nan
    return row
