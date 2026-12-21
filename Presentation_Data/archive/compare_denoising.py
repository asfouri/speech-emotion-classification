"""Compare original, high-pass, and high-pass + Wiener versions of one recording."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save figures to files; works on the host and in Docker.
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import stft

from src.data import decode_audio
from src.preprocessing import highpass_filter, wiener_filter


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "results" / "denoising"


def frame_levels(waveform, sample_rate):
    """Level of each 25 ms frame (10 ms hop) in dBFS."""
    mono = np.atleast_2d(waveform).mean(axis=0)
    frame, hop = round(0.025 * sample_rate), round(0.010 * sample_rate)
    if mono.size < frame:
        mono = np.pad(mono, (0, frame - mono.size))
    frames = np.lib.stride_tricks.sliding_window_view(mono, frame)[::hop]
    return 10 * np.log10(np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-20)


def measure(waveform, sample_rate):
    levels = frame_levels(waveform, sample_rate)
    noise, speech = np.percentile(levels, [5, 95])
    return {"noise": noise, "speech": speech, "snr": speech - noise}


def save_comparison(versions, sample_rate, title, path):
    figure, axes = plt.subplots(len(versions) + 1, 1, figsize=(12, 11), sharex=True)
    spectra = {}
    for name, waveform in versions.items():
        mono = np.atleast_2d(waveform).mean(axis=0)
        freqs, times, spectrum = stft(mono, sample_rate, nperseg=512, noverlap=384)
        spectra[name] = 20 * np.log10(np.abs(spectrum) + 1e-10)
    top = max(spectrum.max() for spectrum in spectra.values())

    for axis, (name, spectrum) in zip(axes, spectra.items()):
        image = axis.pcolormesh(times, freqs, spectrum, vmin=top - 80, vmax=top, cmap="magma", shading="auto")
        axis.set(title=f"{name}: {title}", ylabel="Hz", ylim=(0, 4000))
    figure.colorbar(image, ax=axes[:-1], label="dB", pad=0.01)

    for name, waveform in versions.items():
        levels = frame_levels(waveform, sample_rate)
        axes[-1].plot(np.arange(levels.size) * 0.010, levels, label=name)
    axes[-1].set(title="Loudness over time", xlabel="Time (seconds)", ylabel="dBFS")
    axes[-1].legend()
    axes[-1].grid(True, alpha=0.3)

    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Audio path, absolute or relative to the project")
    parser.add_argument("--cutoff", type=float, default=80, help="High-pass cutoff in Hz (default: 80)")
    parser.add_argument("--min-gain", type=float, default=-20, help="Strongest Wiener attenuation in dB (default: -20)")
    args = parser.parse_args()

    source = PROJECT_DIR / args.audio
    if not source.is_file():
        parser.error(f"Audio file does not exist: {source}")

    try:
        original, sample_rate = decode_audio(source)
        highpassed = highpass_filter(original, sample_rate, cutoff_hz=args.cutoff)
        denoised = wiener_filter(highpassed, sample_rate, min_gain_db=args.min_gain)
    except Exception as error:
        parser.exit(1, f"Could not process {source}: {error}\n")

    cutoff = f"{args.cutoff:g}"
    wiener_name = f"highpass{cutoff}_wiener{args.min_gain:g}dB"
    versions = {"original": original, f"highpass{cutoff}": highpassed, wiener_name: denoised}

    print(f"File: {source.name} ({sample_rate} Hz, {original.shape[-1] / sample_rate:.2f} s)\n")
    print(f"{'Version':<26}{'Noise (dBFS)':>14}{'Speech (dBFS)':>15}{'SNR (dB)':>10}{'Speech change':>15}")
    reference = measure(original, sample_rate)
    for name, waveform in versions.items():
        values = measure(waveform, sample_rate)
        change = values["speech"] - reference["speech"]
        print(f"{name:<26}{values['noise']:>14.1f}{values['speech']:>15.1f}{values['snr']:>10.1f}{change:>+14.2f} dB")

    output_dir = OUTPUT_DIR / source.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    clipped = 0
    for name, waveform in versions.items():
        clipped += int(np.sum(np.abs(waveform) > 1))
        sf.write(output_dir / f"{name}.wav", np.clip(waveform, -1, 1).T, sample_rate, subtype="PCM_16")
    plot_name = f"comparison_wiener{args.min_gain:g}dB.png"
    save_comparison(versions, sample_rate, source.name, output_dir / plot_name)

    if clipped:
        print(f"\nNote: {clipped} samples exceeded full scale and were clipped in the saved WAVs.")
    print(f"\nSaved {len(versions)} WAVs and {plot_name} to {output_dir}")


if __name__ == "__main__":
    main()
