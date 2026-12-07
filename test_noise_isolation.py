"""Make a level-matched WAV preview with low-frequency rumble reduced."""

import argparse
from itertools import count
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from src.data import decode_audio


PROJECT_DIR = Path(__file__).resolve().parent
CUTOFF_HZ = 40
PCM_PEAK = 32767 / 32768


def frame_power(waveform, frame_length, hop_length):
    # Average across channels before framing so stereo channels share one gain.
    power = np.square(np.atleast_2d(waveform), dtype=np.float64).mean(axis=0)
    frames = np.lib.stride_tricks.sliding_window_view(power, frame_length)
    return frames[::hop_length].mean(axis=1)


def filter_for_playback(waveform, sample_rate):
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("Audio must contain finite samples.")
    if sample_rate <= 2 * CUTOFF_HZ:
        raise ValueError(f"Sample rate must be above {2 * CUTOFF_HZ} Hz.")

    sections = butter(2, CUTOFF_HZ, btype="highpass", fs=sample_rate, output="sos")
    filtered = sosfiltfilt(sections, waveform, axis=-1)

    frame_length = min(round(0.025 * sample_rate), waveform.shape[-1])
    hop_length = max(1, round(0.010 * sample_rate))
    original_power = frame_power(waveform, frame_length, hop_length)
    filtered_power = frame_power(filtered, frame_length, hop_length)
    loud_frames = original_power >= np.quantile(original_power, 0.70)
    reference_power = original_power[loud_frames].mean()
    output_power = filtered_power[loud_frames].mean()

    if reference_power > 0 and output_power > 0:
        filtered *= np.sqrt(reference_power / output_power)

    # Reduce gain only if the level-matched preview would clip in 16-bit PCM.
    peak = np.max(np.abs(filtered))
    return filtered / max(1, peak / PCM_PEAK)


def save_preview(source, waveform, sample_rate):
    output_dir = PROJECT_DIR / "results" / "noise-isolation"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{source.stem}_highpass{CUTOFF_HZ}"
    for index in count(1):
        name = stem if index == 1 else f"{stem}_{index}"
        output = output_dir / f"{name}.wav"
        try:
            stream = output.open("x+b")
        except FileExistsError:
            continue

        try:
            with stream:
                sf.write(stream, waveform.T, sample_rate, format="WAV", subtype="PCM_16")
        except Exception:
            output.unlink(missing_ok=True)
            raise
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Audio path, absolute or relative to the project")
    source = PROJECT_DIR / parser.parse_args().audio
    if not source.is_file():
        parser.error(f"Audio file does not exist: {source}")

    try:
        waveform, sample_rate = decode_audio(source)
    except Exception as error:
        parser.exit(1, f"Could not decode {source}: {error}\n")

    try:
        filtered = filter_for_playback(waveform, sample_rate)
        output = save_preview(source, filtered, sample_rate)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Could not make a preview: {error}\n")

    print(f"Saved {CUTOFF_HZ} Hz high-pass preview to {output}")


if __name__ == "__main__":
    main()
