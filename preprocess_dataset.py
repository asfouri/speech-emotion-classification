"""Apply preprocess_audio() to every recording and save the cleaned copies."""

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src.data import decode_audio
from src.preprocessing import reduce_noise, silence_bounds


PROJECT_DIR = Path(__file__).resolve().parent
AUDIO_DIR = PROJECT_DIR / "data" / "audio"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"


def process(filename):
    """Clean one recording: reduce_noise(), then trim silence at both ends."""
    waveform, sample_rate = decode_audio(AUDIO_DIR / filename)
    cleaned = reduce_noise(waveform, sample_rate)
    start, end = silence_bounds(cleaned, sample_rate)
    trimmed = cleaned[..., start:end]

    clipped = int(np.sum(np.abs(trimmed) > 1))
    sf.write(OUTPUT_DIR / "audio" / filename, np.clip(trimmed, -1, 1).T, sample_rate, subtype="PCM_16")
    length = waveform.shape[-1]
    return {
        "filename": filename,
        "original_s": round(length / sample_rate, 4),
        "removed_start_s": round(start / sample_rate, 4),
        "removed_end_s": round((length - end) / sample_rate, 4),
        "duration_s": round((end - start) / sample_rate, 4),
        "clipped_samples": clipped,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="Parallel processes (default: all cores)")
    args = parser.parse_args()

    # splits.csv lists every usable recording (the silent file is already left out).
    filenames = pd.read_csv(PROJECT_DIR / "data" / "splits.csv")["filename"].tolist()
    (OUTPUT_DIR / "audio").mkdir(parents=True, exist_ok=True)

    print(f"Processing {len(filenames)} recordings with {args.workers} workers...")
    started = time.perf_counter()
    with Pool(args.workers) as pool:
        rows = pool.map(process, filenames, chunksize=40)

    report = pd.DataFrame(rows)
    report.to_csv(OUTPUT_DIR / "preprocessing.csv", index=False)

    total_before, total_after = report["original_s"].sum(), report["duration_s"].sum()
    print(f"Done in {time.perf_counter() - started:.0f} s")
    print(f"Audio: {total_before / 60:.1f} min -> {total_after / 60:.1f} min "
          f"({100 * (1 - total_after / total_before):.1f}% silence removed)")
    print(f"Clip length after trimming: {report['duration_s'].min():.2f} s to {report['duration_s'].max():.2f} s")
    if report["clipped_samples"].sum():
        affected = int((report["clipped_samples"] > 0).sum())
        print(f"Note: {affected} recordings had samples beyond full scale, clipped when saving.")
    print(f"Saved cleaned audio to {OUTPUT_DIR / 'audio'}")
    print(f"Saved per-file report to {OUTPUT_DIR / 'preprocessing.csv'}")


if __name__ == "__main__":
    main()
