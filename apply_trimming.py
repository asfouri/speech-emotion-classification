"""Trim silence from one recording and show what was cut."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save figures to files; works on the host and in Docker.
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from src.data import decode_audio
from src.preprocessing import reduce_noise, silence_bounds


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "results" / "trimming"


def frame_levels(waveform, sample_rate):
    """Level of each 25 ms frame (10 ms hop) in dBFS."""
    mono = np.atleast_2d(waveform).mean(axis=0)
    frame, hop = round(0.025 * sample_rate), round(0.010 * sample_rate)
    if mono.size < frame:
        mono = np.pad(mono, (0, frame - mono.size))
    frames = np.lib.stride_tricks.sliding_window_view(mono, frame)[::hop]
    return 10 * np.log10(np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-20)


def save_plot(waveform, sample_rate, start, end, top_db, title, path):
    time = np.arange(waveform.shape[-1]) / sample_rate
    levels = frame_levels(waveform, sample_rate)
    level_time = np.arange(levels.size) * 0.010 + 0.0125
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    top.plot(time, np.atleast_2d(waveform)[0], linewidth=0.6)
    bottom.plot(level_time, levels, label="Frame level")
    bottom.axhline(levels.max() - top_db, color="red", linestyle="--", label=f"Threshold ({top_db:g} dB below peak)")
    for axis in (top, bottom):
        axis.axvspan(0, start / sample_rate, color="grey", alpha=0.3)
        axis.axvspan(end / sample_rate, time[-1], color="grey", alpha=0.3, label="Removed")
        axis.grid(True, alpha=0.3)
    top.set(title=f"{title}: grey areas are removed", ylabel="Amplitude")
    bottom.set(xlabel="Time (seconds)", ylabel="dBFS")
    bottom.legend(loc="lower center")

    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Audio path, absolute or relative to the project")
    parser.add_argument("--top-db", type=float, default=30, help="Silence threshold below the peak in dB (default: 30)")
    parser.add_argument("--padding", type=float, default=50, help="Audio kept around speech in ms (default: 50)")
    parser.add_argument("--no-denoise", action="store_true", help="Trim the original audio, without reduce_noise() first")
    args = parser.parse_args()

    source = PROJECT_DIR / args.audio
    if not source.is_file():
        parser.error(f"Audio file does not exist: {source}")

    try:
        waveform, sample_rate = decode_audio(source)
        if not args.no_denoise:
            waveform = reduce_noise(waveform, sample_rate)
        start, end = silence_bounds(waveform, sample_rate, top_db=args.top_db, padding_ms=args.padding)
    except Exception as error:
        parser.exit(1, f"Could not trim {source}: {error}\n")

    length = waveform.shape[-1]
    version = "original" if args.no_denoise else "after reduce_noise()"
    print(f"File:      {source.name} ({version})")
    print(f"Settings:  threshold {args.top_db:g} dB below peak, padding {args.padding:g} ms")
    print(f"Duration:  {length / sample_rate:.2f} s -> {(end - start) / sample_rate:.2f} s")
    print(f"Removed:   {start / sample_rate:.2f} s at the start, {(length - end) / sample_rate:.2f} s at the end")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{source.stem}_trimmed{'_no-denoise' if args.no_denoise else ''}"
    wav_path, png_path = OUTPUT_DIR / f"{stem}.wav", OUTPUT_DIR / f"{stem}.png"
    trimmed = waveform[..., start:end]
    sf.write(wav_path, np.clip(trimmed, -1, 1).T, sample_rate, subtype="PCM_16")
    save_plot(waveform, sample_rate, start, end, args.top_db, source.name, png_path)
    print(f"Saved trimmed audio: {wav_path}")
    print(f"Saved plot:          {png_path}")


if __name__ == "__main__":
    main()
