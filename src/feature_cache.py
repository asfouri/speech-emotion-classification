"""Extract features from the WAV files in parallel and cache them on disk."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from . import speech_descriptors as smile
from .extraction import BINS, extract_recording

BATCH = 48  # recordings per cache file; changing it invalidates the cache
# Editing any of these files, even a comment, invalidates the cache.
EXTRACTION_MODULES = ("extraction", "speech_descriptors", "features", "preprocessing", "data")


def schema_digest(columns):
    """Hash the extraction code and descriptor order, so stale cache files are detected."""
    key = sha256("\n".join(columns).encode())
    for module in EXTRACTION_MODULES:
        key.update((Path(__file__).parent / f"{module}.py").read_bytes())
    return key


def batch_digest(schema, audio_dir, files):
    """Extend the schema hash with the names and contents of one batch of recordings."""
    key = schema.copy()
    for name in files:
        key.update(name.encode())
        key.update(sha256((audio_dir / name).read_bytes()).digest())
    return key.hexdigest()


def save_batch(path, files, digest, base, values):
    """Write one cache file through a temporary file, so an interruption leaves no partial file."""
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, files=list(files), digest=digest, source="raw", columns=base.columns.to_list(),
             base=base.to_numpy(dtype=np.float64), values=values.astype(np.float32, copy=False))
    temp.replace(path)


def extract_batch(job):
    """Extract and save one batch in a worker process. Returns the number of recordings."""
    path, audio_dir, files, digest = job
    base, values = zip(*(extract_recording(audio_dir / name) for name in files))
    save_batch(path, files, digest, pd.DataFrame(base), np.stack(values))
    return len(files)


def is_current(path, digest):
    """Tell whether a cache file exists and matches the current code and audio."""
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as part:
        return part["digest"].item() == digest


def run_jobs(jobs, split, workers):
    """Extract the given batches, in parallel when workers is above 1, and print progress."""
    total = sum(len(files) for _, _, files, _ in jobs)
    count = 0
    executor = nullcontext() if workers == 1 else ProcessPoolExecutor(workers, initializer=smile.init)
    with executor as pool:
        run = map if pool is None else pool.map
        for size in run(extract_batch, jobs):
            count += size
            print(f"{split}: extracted {count}/{total}", flush=True)


def read_batches(jobs, columns):
    """Load cache files and return the acoustic table and the descriptor array, in job order."""
    acoustic, descriptors = [], []
    for path, _, files, digest in jobs:
        with np.load(path, allow_pickle=False) as part:
            values = part["values"]
            if (part["digest"].item() != digest or not np.array_equal(part["files"], files)
                    or values.shape != (len(files), len(columns))):
                raise ValueError(f"Invalid feature cache {path}. Retry with --force.")
            acoustic.append(pd.DataFrame(part["base"], index=files, columns=part["columns"]))
            descriptors.append(values)
    return pd.concat(acoustic), np.concatenate(descriptors)


def cached_features(index, split, config, workers=None, force=False):
    """
    Return the features of the given recordings, extracting only what is not cached.

    The cache holds per-recording values only: no labels and no fitted statistics.

    Parameters:
        index: pandas Index of WAV file names.
        split: "train" or "test", the cache subfolder.
        config: Config with the audio and cache folders.
        workers: Number of extraction processes. Defaults to the configured value.
        force: Extract every recording again.

    Returns:
        (base, extra): the 242 acoustic features, and the 6,569 temporal,
        eGeMAPS and ComParE descriptors, both indexed by file name.
    """
    smile.init()
    columns = smile.names(BINS)
    if len(set(columns)) != 6569 or len(columns) != 6569:
        raise ValueError("Expected 108 temporal, 88 eGeMAPS and 6373 ComParE descriptors")
    directory = config.feature_cache / split
    directory.mkdir(exist_ok=True, parents=True)
    schema = schema_digest(columns)
    jobs = []
    for start in range(0, len(index), BATCH):
        files = index[start:start + BATCH].tolist()
        digest = batch_digest(schema, config.audio, files)
        jobs.append((directory / f"part_{start:05d}.npz", config.audio, files, digest))
    pending = [job for job in jobs if force or not is_current(job[0], job[3])]

    remaining = sum(len(files) for _, _, files, _ in pending)
    print(f"{split}: {len(index) - remaining} cached, {remaining} to extract from WAV", flush=True)
    if pending:
        run_jobs(pending, split, config.workers if workers is None else workers)

    base, values = read_batches(jobs, columns)
    base.index.name = index.name
    if base.shape != (len(index), 242) or not base.index.equals(index):
        raise ValueError("Inconsistent acoustic columns or row order")
    return base, pd.DataFrame(values, index=index, columns=columns)
