"""Deterministic audio cleaning and fixed-length acoustic features."""

import librosa
import numpy as np


def extract_features(path, settings):
    """Compute MFCC and spectral feature means/stds from one recording."""
    sample_rate = int(settings["sample_rate"])
    duration = float(settings["duration_seconds"])
    if sample_rate <= 0 or duration <= 0:
        raise ValueError("sample_rate and duration_seconds must be positive.")
    try:
        audio, _ = librosa.load(path, sr=sample_rate, mono=True, duration=duration)
    except Exception as exc:
        raise ValueError(f"Cannot decode audio {path}: {exc}") from exc
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Audio is empty or contains non-finite samples: {path}")
    audio = audio - audio.mean()
    if np.max(np.abs(audio)) < 1e-8:
        raise ValueError(f"Audio contains only silence: {path}")
    audio, _ = librosa.effects.trim(audio, top_db=float(settings["trim_top_db"]))
    audio = librosa.util.normalize(audio)
    audio = librosa.util.fix_length(audio, size=round(sample_rate * duration))
    n_fft = int(settings["n_fft"])
    hop = int(settings["hop_length"])
    spectrum = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop))
    mel = librosa.feature.melspectrogram(
        S=spectrum**2, sr=sample_rate, n_mels=int(settings["n_mels"])
    )
    mfcc = librosa.feature.mfcc(
        S=librosa.power_to_db(mel), n_mfcc=int(settings["n_mfcc"])
    )
    blocks = [
        mfcc,
        librosa.feature.spectral_centroid(S=spectrum, sr=sample_rate),
        librosa.feature.spectral_bandwidth(S=spectrum, sr=sample_rate),
        librosa.feature.spectral_rolloff(S=spectrum, sr=sample_rate),
        librosa.feature.zero_crossing_rate(audio, frame_length=n_fft, hop_length=hop),
        librosa.feature.rms(S=spectrum, frame_length=n_fft, hop_length=hop),
    ]
    features = np.concatenate([stat for block in blocks for stat in (block.mean(axis=1), block.std(axis=1))])
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite features extracted from {path}")
    return features.astype(np.float32)


def build_feature_matrix(paths, settings):
    return np.stack([extract_features(path, settings) for path in paths])
