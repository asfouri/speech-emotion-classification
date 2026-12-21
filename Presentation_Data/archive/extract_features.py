"""Extract acoustic features from every preprocessed recording into one CSV."""

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from src.data import decode_audio
from src.features import FEATURE_GROUPS, extract_features


PROJECT_DIR = Path(__file__).resolve().parent
AUDIO_DIR = PROJECT_DIR / "data" / "processed" / "audio"
OUTPUT = PROJECT_DIR / "data" / "processed" / "features.csv"


def process(filename):
    waveform, sample_rate = decode_audio(AUDIO_DIR / filename)
    return {"filename": filename, **extract_features(waveform, sample_rate)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="Parallel processes (default: all cores)")
    args = parser.parse_args()

    filenames = pd.read_csv(PROJECT_DIR / "data" / "splits.csv")["filename"].tolist()
    missing = [name for name in filenames if not (AUDIO_DIR / name).is_file()]
    if missing:
        parser.exit(1, f"{len(missing)} preprocessed recordings are missing from {AUDIO_DIR}. "
                       "Run python preprocess_dataset.py first.\n")

    print(f"Extracting features from {len(filenames)} recordings with {args.workers} workers...")
    started = time.perf_counter()
    with Pool(args.workers) as pool:
        rows = pool.map(process, filenames, chunksize=20)

    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT, index=False, float_format="%.6g")

    features = table.drop(columns="filename")
    print(f"Done in {time.perf_counter() - started:.0f} s")
    print(f"{len(table)} recordings x {features.shape[1]} features")
    for group in FEATURE_GROUPS:
        print(f"  {group:<7}{sum(column.startswith(group + '_') for column in features.columns):>4}")
    incomplete = features.isna().any(axis=1)
    if incomplete.any():
        columns = sorted(features.columns[features.isna().any()])
        print(f"{int(incomplete.sum())} recordings have no reliable pitch; NaN in: {', '.join(columns)}")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
