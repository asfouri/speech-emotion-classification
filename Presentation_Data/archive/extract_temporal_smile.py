"""Extract local timing information and OpenSMILE functionals from training audio only."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
import soundfile as sf
from src.speech_descriptors import descriptors, init, names, temporal
from src.splits import load_splits

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "processed" / "temporal_smile"
AUDIO = ROOT / "data" / "processed" / "audio"


def extract(name):
    x, sr = sf.read(AUDIO / name, dtype="float32")
    return descriptors(x, sr, name)


def batch(task):
    path, files = task
    if path.is_file():
        with np.load(path) as saved:
            if np.array_equal(saved["files"], files) and saved["values"].shape == (len(files), 6821):
                return len(files)
        raise ValueError(f"Unexpected cached rows in {path}")
    rows = np.stack([extract(name) for name in files])
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, files=files, values=rows)
    temp.replace(path)
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    split = load_splits(ROOT / "data" / "splits.csv")
    files = split.loc[split.split == "train", "filename"].tolist()
    if len(files) != 5889 or len(set(files)) != len(files):
        raise ValueError("Unexpected training set")
    CACHE.mkdir(exist_ok=True, parents=True)
    init()
    columns = names()
    if len(set(columns)) != 6821:
        raise ValueError("Unexpected feature schema")
    print(len(columns), "new features per training recording", flush=True)
    jobs = [(CACHE / f"part_{i:05d}.npz", files[i:i+48]) for i in range(0, len(files), 48)]
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        count = 0
        for n in pool.map(batch, jobs):
            count += n
            if count % 480 == 0 or count in (48, len(files)):
                print(count, "/", len(files), flush=True)
    (CACHE / "columns.txt").write_text("\n".join(columns), encoding="utf-8")


if __name__ == "__main__":
    main()
