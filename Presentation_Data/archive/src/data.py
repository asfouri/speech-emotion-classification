"""Decode recordings for waveform inspection."""

import librosa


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
