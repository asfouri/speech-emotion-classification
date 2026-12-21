"""CREMA-D split, per-recording feature cache and shared 566-column model input."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio_566 import BINS, extract_recording, smile
from src.splits import load_splits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = DATA / "processed" / "final_566"
BATCH = 48
MODEL = ROOT / "models" / "emotion_svc_566.joblib"
OUT = ROOT / "results" / "final_566"
LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad")


def partitions():
    split = load_splits(DATA / "splits.csv").set_index("filename", verify_integrity=True)
    if not split.actor.eq(split.index.str[:4]).all() or set(split.emotion) != set(LABELS):
        raise ValueError("Invalid actor or emotion in the split")
    train, test = split[split.split == "train"], split[split.split == "test"]
    if (len(train), train.actor.nunique(), len(test), test.actor.nunique()) != (5889, 72, 1552, 19):
        raise ValueError("Expected the original 72/19 speaker partition")
    if set(train.actor) & set(test.actor) or len(split) != 7441:
        raise ValueError("Unexpected or overlapping speaker assignments")
    if set(train.fold) != set(range(5)):
        raise ValueError("Expected five fixed training folds")
    return train, test


def schema_digest(columns):
    """Invalidate previously extracted rows when feature code or descriptor order changes."""
    key = sha256("\n".join(columns).encode())
    for module in ("audio_566", "speech_descriptors", "features", "preprocessing", "data"):
        key.update((ROOT / "src" / f"{module}.py").read_bytes())
    return key


def batch_digest(schema, files):
    key = schema.copy()
    for name in files:
        key.update(name.encode())
        key.update(sha256((DATA / "audio" / name).read_bytes()).digest())
    return key.hexdigest()


def save_batch(path, files, digest, base, values, source="raw"):
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, files=list(files), digest=digest, source=source, columns=base.columns.to_list(),
             base=base.to_numpy(dtype=np.float64), values=values.astype(np.float32, copy=False))
    temp.replace(path)


def extract_batch(job):
    path, files, digest = job
    rows = [extract_recording(DATA / "audio" / name) for name in files]
    base, values = zip(*rows)
    save_batch(path, files, digest, pd.DataFrame(base), np.stack(values))
    return len(files)


def features(index, split, workers=4, force=False):
    """Prepare requested rows only. Caches contain no labels or fitted statistics."""
    smile.init()
    columns = smile.names(BINS)
    if len(set(columns)) != 6569 or len(columns) != 6569:
        raise ValueError("Expected 108 temporal, 88 eGeMAPS and 6373 ComParE descriptors")
    directory = CACHE / split
    directory.mkdir(exist_ok=True, parents=True)
    schema = schema_digest(columns)
    jobs = []
    pending = []
    for start in range(0, len(index), BATCH):
        files = index[start:start+BATCH].tolist()
        path = directory / f"part_{start:05d}.npz"
        job = path, files, batch_digest(schema, files)
        jobs.append(job)
        if not force and path.is_file():
            with np.load(path, allow_pickle=False) as part:
                if part["digest"].item() == job[2]:
                    continue
        pending.append(job)

    total = sum(len(files) for _, files, _ in pending)
    print(f"{split}: {len(index)-total} cached, {total} to extract from WAV", flush=True)
    if pending:
        count = 0
        executor = nullcontext() if workers == 1 else ProcessPoolExecutor(workers, initializer=smile.init)
        with executor as pool:
            run = map if pool is None else pool.map
            for size in run(extract_batch, pending):
                count += size
                print(f"{split}: extracted {count}/{total}", flush=True)

    acoustic = []
    values = np.empty((len(index), len(columns)), dtype=np.float32)
    for i, (path, files, digest) in enumerate(jobs):
        with np.load(path, allow_pickle=False) as part:
            block = part["values"]
            if (part["digest"].item() != digest or not np.array_equal(part["files"], files)
                    or block.shape != (len(files), len(columns))):
                raise ValueError(f"Invalid feature cache {path}. Retry with --force.")
            acoustic.append(pd.DataFrame(part["base"], index=files, columns=part["columns"]))
            values[i*BATCH:i*BATCH+len(files)] = block
    base = pd.concat(acoustic)
    base.index.name = index.name
    if base.shape != (len(index), 242) or not base.index.equals(index):
        raise ValueError("Inconsistent acoustic columns or row order")
    return base, pd.DataFrame(values, index=index, columns=columns)


def assemble(base, extra, selected):
    temporal = [c for c in extra if c.startswith("t3_")]
    egemaps = [c for c in extra if c.startswith("eg_")]
    if (len(base.columns), len(temporal), len(egemaps), len(set(selected))) != (242, 108, 88, 128):
        raise ValueError("Expected 242 + 108 + 88 + 128 features")
    if not base.index.equals(extra.index) or not all(c.startswith("comp_") for c in selected):
        raise ValueError("Misaligned input or invalid ComParE selection")
    if not base.columns.str.startswith(("mfcc_", "spec_", "energy_", "pitch_", "timing_")).all():
        raise ValueError("Unexpected metadata in acoustic features")
    frame = pd.concat([base, extra[temporal + egemaps + list(selected)]], axis=1).astype(np.float64)
    if not frame.columns.is_unique or frame.shape[1] != 566:
        raise ValueError("Unexpected feature order or duplicate columns")
    return frame


def model_input(base, extra, bundle):
    frame = assemble(base, extra, bundle["selected_compare"])
    if frame.columns.tolist() != bundle["columns"]:
        raise ValueError("Saved model and extracted feature order differ")
    return frame


def recording_row(path, bundle):
    base, extra = extract_recording(path)
    return model_input(pd.DataFrame([base]), pd.DataFrame([extra], columns=smile.names(BINS)), bundle)
