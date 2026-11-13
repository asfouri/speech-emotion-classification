"""Interfaces for preparing waveforms and extracting acoustic features."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray


def preprocess_audio(
    waveform: NDArray[np.floating], sample_rate: int, config: Mapping[str, Any]
) -> tuple[NDArray[np.floating], int]:
    """Return the processed waveform and its sample rate in Hz.

    Accept floating-point audio with shape (samples,) for mono or
    (channels, samples) for multichannel audio and use the configured audio settings.
    """
    raise NotImplementedError("Waveform preprocessing is planned for a later ticket.")


def extract_features(
    waveform: NDArray[np.floating], sample_rate: int, config: Mapping[str, Any]
) -> NDArray[np.floating]:
    """Return configured MFCCs with shape (n_mfcc, frames) for one processed clip."""
    raise NotImplementedError("MFCC feature extraction is planned for a later ticket.")
