"""Read a CSV manifest and validate its audio files."""

from pathlib import Path

import pandas as pd
import librosa

def load_dataset(audio_dir, labels_csv, group_column=None):
    """Return paths, emotion labels, and optional speaker/group identifiers."""
    audio_dir = Path(audio_dir).resolve()
    labels_csv = Path(labels_csv)
    if not labels_csv.is_file():
        raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")
    table = pd.read_csv(labels_csv, dtype=str, keep_default_na=False)
    required = ["filename", "emotion"] + ([group_column] if group_column else [])
    if not set(required).issubset(table.columns):
        raise ValueError(f"Labels CSV must contain columns: {', '.join(required)}")
    if table.empty:
        raise ValueError("Labels CSV is empty. Add filename,emotion rows for your WAV files.")
    for column in required:
        table[column] = table[column].str.strip()
        if table[column].eq("").any():
            raise ValueError(f"Labels CSV contains a blank {column} value.")
    if table["filename"].duplicated().any():
        raise ValueError("Labels CSV contains duplicate filenames.")
    paths = []
    for name in table["filename"]:
        path = (audio_dir / name).resolve()
        if not path.is_relative_to(audio_dir):
            raise ValueError(f"Audio filename must stay inside audio_dir: {name}")
        if path.suffix.lower() != ".wav":
            raise ValueError(f"Expected a WAV file: {name}")
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        with path.open("rb") as stream:
            if stream.read(80).startswith(b"version https://git-lfs.github.com/spec/"):
                raise ValueError(f"{path} is a Git LFS pointer, not audio. Download the actual WAV recording first.")
        paths.append(path)
    groups = table[group_column].to_numpy() if group_column else None
    return paths, table["emotion"].to_numpy(), groups


#Decode audio files into waveforms
def decode_audio(audio_path):
    """
    Decode an audio file into a waveform.

    Parameters:
        audio_path: Path to the audio file.

    Returns:
        waveform: NumPy array of audio samples.
        sample_rate: Original sampling rate in Hz.
    """

    waveform, sample_rate = librosa.load(
        audio_path,
        sr=None,
        mono=False
    )

    return waveform, sample_rate