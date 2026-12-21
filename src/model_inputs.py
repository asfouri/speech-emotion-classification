"""Combine the extracted feature groups into the table the model expects."""
import numpy as np
import pandas as pd

from . import speech_descriptors as smile
from .extraction import BINS, extract_recording

ACOUSTIC_PREFIXES = ("mfcc_", "spec_", "energy_", "pitch_", "timing_")


def assemble(base, extra, selected):
    """
    Join acoustic, temporal, eGeMAPS and selected ComParE features.

    Parameters:
        base: DataFrame with the 242 acoustic features of both audio branches.
        extra: DataFrame with the 108 temporal, 88 eGeMAPS and 6,373 ComParE features.
        selected: Names of the ComParE columns to keep, in order.

    Returns:
        DataFrame of float64 features, one row per recording.
    """
    temporal = [c for c in extra if c.startswith("t3_")]
    egemaps = [c for c in extra if c.startswith("eg_")]
    if (len(base.columns), len(temporal), len(egemaps)) != (242, 108, 88):
        raise ValueError("Expected 242 acoustic, 108 temporal and 88 eGeMAPS features")
    if not base.index.equals(extra.index) or not all(c.startswith("comp_") for c in selected):
        raise ValueError("Misaligned input or invalid ComParE selection")
    if not base.columns.str.startswith(ACOUSTIC_PREFIXES).all():
        raise ValueError("Unexpected metadata in acoustic features")
    frame = pd.concat([base, extra[temporal + egemaps + list(selected)]], axis=1).astype(np.float64)
    if not frame.columns.is_unique:
        raise ValueError("Duplicate feature columns")
    return frame


def model_input(base, extra, bundle):
    """Assemble the columns a trained model bundle was fitted on, checking their order."""
    frame = assemble(base, extra, bundle["selected_compare"])
    if frame.columns.tolist() != bundle["columns"]:
        raise ValueError("Saved model and extracted feature order differ")
    return frame


def recording_row(source, bundle):
    """Extract one recording (path or file object) as a single-row model input."""
    base, extra = extract_recording(source)
    return model_input(pd.DataFrame([base]), pd.DataFrame([extra], columns=smile.names(BINS)), bundle)
