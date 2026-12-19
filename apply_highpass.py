"""Apply the high-pass filter to one recording and compare before and after."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save figures to files; works on the host and in Docker.
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from src.data import decode_audio
from src.preprocessing import highpass_filter


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "results" / "highpass"


def energy_below(waveform, sample_rate, cutoff_hz):
    """Share of the signal's energy below cutoff_hz, in percent."""
    spectrum = np.abs(np.fft.rfft(np.atleast_2d(waveform), axis=-1)) ** 2
    freqs = np.fft.rfftfreq(waveform.shape[-1], 1 / sample_rate)
    return 100 * spectrum[:, (freqs > 0) & (freqs < cutoff_hz)].sum() / spectrum[:, freqs > 0].sum()


def rms_dbfs(waveform):
    return 10 * np.log10(np.mean(np.square(waveform, dtype=np.float64)) + 1e-20)


def spectrum_db(waveform, sample_rate):
    mono = np.atleast_2d(waveform).mean(axis=0)
    power = np.abs(np.fft.rfft(mono * np.hanning(mono.size))) ** 2
    return np.fft.rfftfreq(mono.size, 1 / sample_rate), 10 * np.log10(power + 1e-20)


def save_comparison(original, filtered, sample_rate, cutoff_hz, title, path):
    time = np.arange(original.shape[-1]) / sample_rate
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(12, 7))

    top.plot(time, np.atleast_2d(original)[0], label="Original", alpha=0.6)
    top.plot(time, np.atleast_2d(filtered)[0], label="High-pass", alpha=0.6)
    top.set(title=f"Waveform: {title}", xlabel="Time (seconds)", ylabel="Amplitude")
    top.legend()
    top.grid(True)

    for waveform, label in ((original, "Original"), (filtered, "High-pass")):
        freqs, power = spectrum_db(waveform, sample_rate)
        bottom.semilogx(freqs[1:], power[1:], label=label, alpha=0.7)
    bottom.axvline(cutoff_hz, color="red", linestyle="--", label=f"Cutoff {cutoff_hz} Hz")
    bottom.set(title="Spectrum", xlabel="Frequency (Hz, log scale)", ylabel="Power (dB)", xlim=(10, sample_rate / 2))
    bottom.legend()
    bottom.grid(True, which="both", alpha=0.3)

    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Audio path, absolute or relative to the project")
    parser.add_argument("--cutoff", type=float, default=80, help="Cutoff frequency in Hz (default: 80)")
    args = parser.parse_args()

    source = PROJECT_DIR / args.audio
    if not source.is_file():
        parser.error(f"Audio file does not exist: {source}")

    try:
        waveform, sample_rate = decode_audio(source)
        filtered = highpass_filter(waveform, sample_rate, cutoff_hz=args.cutoff)
    except Exception as error:
        parser.exit(1, f"Could not filter {source}: {error}\n")

    cutoff = args.cutoff
    print(f"File:         {source.name}")
    print(f"Sample rate:  {sample_rate} Hz, duration {waveform.shape[-1] / sample_rate:.2f} s")
    print(f"Cutoff:       {cutoff:g} Hz")
    print(f"Energy below {cutoff:g} Hz: {energy_below(waveform, sample_rate, cutoff):.3f}% -> "
          f"{energy_below(filtered, sample_rate, cutoff):.3f}%")
    print(f"Overall level: {rms_dbfs(waveform):.2f} dBFS -> {rms_dbfs(filtered):.2f} dBFS")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{source.stem}_highpass{cutoff:g}"
    wav_path = OUTPUT_DIR / f"{stem}.wav"
    png_path = OUTPUT_DIR / f"{stem}.png"

    # 16-bit WAV cannot hold values beyond +-1; clip and report if the filter overshoots.
    clipped = int(np.sum(np.abs(filtered) > 1))
    sf.write(wav_path, np.clip(filtered, -1, 1).T, sample_rate, subtype="PCM_16")
    save_comparison(waveform, filtered, sample_rate, cutoff, source.name, png_path)

    if clipped:
        print(f"Note: {clipped} samples exceeded full scale and were clipped in the saved WAV.")
    print(f"Saved filtered audio: {wav_path}")
    print(f"Saved comparison plot: {png_path}")


if __name__ == "__main__":
    main()
