"""Clean one raw recording in two ways and extract all its features."""
from io import BytesIO

import librosa
import numpy as np
import soundfile as sf

from . import speech_descriptors as smile
from .data import decode_audio
from .features import extract_features
from .preprocessing import highpass_filter, trim_silence, wiener_filter

RATE = 16000
BINS = (3,)


def branches(path):
    """
    Return the two cleaned versions of a recording, as 16 kHz mono audio.

    Both are high-pass filtered and trimmed. The second is also denoised with
    the Wiener filter. Raises ValueError for silent or too short recordings.
    """
    signal, rate = decode_audio(path)
    if signal.ndim > 1:
        signal = signal.mean(axis=0)
    if rate != RATE:
        signal = librosa.resample(signal, orig_sr=rate, target_sr=RATE)
    if signal.size < 1200 or not np.isfinite(signal).all() or not np.any(signal):
        raise ValueError(f"{path}: expected non-silent, finite audio of at least 75 ms")

    high = highpass_filter(signal, RATE)
    first = np.clip(trim_silence(high, RATE), -1, 1)
    second = np.clip(trim_silence(wiener_filter(high, RATE), RATE), -1, 1)
    # Only the Wiener branch was stored as a 16-bit WAV in the original experiment.
    with BytesIO() as buf:
        sf.write(buf, second, RATE, format="WAV", subtype="PCM_16")
        buf.seek(0)
        second, _ = sf.read(buf, dtype="float32")
    return first, second


def extract_recording(path):
    """Return named acoustic features and unselected descriptors. Call smile.init() once per worker."""
    first, second = branches(path)
    base = extract_features(first, RATE)
    base.update({key + "_wiener": val for key, val in extract_features(second, RATE).items()})
    # Preserve the six significant digits of the two benchmark CSVs.
    base = {key: float("%.6g" % value) for key, value in base.items()}
    return base, smile.descriptors(second, RATE, path, BINS)
