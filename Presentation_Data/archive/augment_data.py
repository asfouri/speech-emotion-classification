"""Aspect 2 of the guidelines: does audio data augmentation help?

Makes one modified copy of every TRAINING recording for each augmentation,
extracts the 121 features from it with the final preprocessing (high-pass
80 Hz + silence trimming), then compares the final SVC trained with and
without these copies.

  noise   white noise added 30 dB below the voice (light background noise)
  pitch   voice shifted 1 or 2 semitones up or down (another voice height)
  speed   speech 10 % slower or faster, pitch unchanged

Fair comparison: in each of the 5 speaker folds, copies are added to the
training part only, and the score is always measured on ORIGINAL recordings
of the held-out actors. Test actors are never touched.

The first run builds data/processed/features_aug_<name>.csv (about
10 minutes each on 8 cores); later runs reuse them.

  python augment_data.py
"""

import os
import zlib
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import decode_audio
from src.features import extract_features, feature_columns
from src.preprocessing import highpass_filter, silence_bounds
from src.splits import load_splits

PROCESSED = Path("data/processed")
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]
AUGMENTATIONS = ("noise", "pitch", "speed")


def augment(waveform, sample_rate, kind, rng):
    if kind == "noise":
        voice_power = np.mean(waveform ** 2)
        return waveform + rng.normal(0, np.sqrt(voice_power / 10 ** (30 / 10)), waveform.shape)
    if kind == "pitch":
        return librosa.effects.pitch_shift(waveform, sr=sample_rate, n_steps=rng.choice([-2, -1, 1, 2]))
    return librosa.effects.time_stretch(waveform, rate=rng.choice([0.9, 1.1]))


def augmented_features(filename, kind):
    """Augment one recording, then the same steps as the final model (see predict.py)."""
    waveform, sample_rate = decode_audio(Path("data/audio") / filename)
    rng = np.random.default_rng(zlib.crc32(f"{filename}-{kind}".encode()))  # same copy on every run
    cleaned = highpass_filter(augment(waveform, sample_rate, kind, rng), sample_rate)
    start, end = silence_bounds(cleaned, sample_rate)
    return {"filename": filename, **extract_features(np.clip(cleaned[..., start:end], -1, 1), sample_rate)}


def build(kind, filenames):
    path = PROCESSED / f"features_aug_{kind}.csv"
    if not path.is_file():
        print(f"  building {path} ({len(filenames)} training recordings)...", flush=True)
        with Pool(os.cpu_count()) as pool:
            rows = pool.map(partial(augmented_features, kind=kind), filenames, chunksize=20)
        pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")
    return pd.read_csv(path)


def score_fold(model, original, extra, columns, fold):
    """Train on original + augmented rows of the other folds, score on original rows of this fold."""
    fit = pd.concat([original[original["fold"] != fold], extra[extra["fold"] != fold]])
    held_out = original[original["fold"] == fold]
    predicted = clone(model).fit(fit[columns], fit["emotion"]).predict(held_out[columns])
    return held_out["emotion"].to_numpy(), predicted


def main():
    splits = load_splits()
    train_splits = splits[splits["split"] == "train"]
    original = train_splits.merge(pd.read_csv(PROCESSED / "features_highpass_only.csv"), on="filename")
    columns = feature_columns(original)

    copies = {}
    for kind in AUGMENTATIONS:
        print(f"{kind}:", flush=True)
        copies[kind] = train_splits.merge(build(kind, train_splits["filename"].tolist()), on="filename")

    experiments = {
        "no augmentation": [],
        "+ noise": ["noise"],
        "+ pitch": ["pitch"],
        "+ speed": ["speed"],
        "+ noise + pitch + speed": list(AUGMENTATIONS),
    }
    model = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                      ("model", SVC(C=1, gamma="scale"))])

    rows = []
    for name, kinds in experiments.items():
        extra = pd.concat([copies[k] for k in kinds]) if kinds else original.iloc[:0]
        folds = Parallel(n_jobs=5)(delayed(score_fold)(model, original, extra, columns, f) for f in range(5))
        per_fold = [balanced_accuracy_score(y, p) for y, p in folds]
        y_all, p_all = np.concatenate([y for y, _ in folds]), np.concatenate([p for _, p in folds])
        rows.append({"experiment": name,
                     "train_size": len(original) + len(extra),
                     "balanced_acc": np.mean(per_fold), "bacc_std": np.std(per_fold),
                     "f1_macro": f1_score(y_all, p_all, average="macro"),
                     **{f"recall_{e}": r for e, r in zip(EMOTIONS, recall_score(y_all, p_all, labels=EMOTIONS, average=None))}})
        print(f"{name:26} balanced acc {rows[-1]['balanced_acc']:.3f} ± {rows[-1]['bacc_std']:.3f}", flush=True)

    results = pd.DataFrame(rows).round(3)
    pd.set_option("display.width", 220)
    print("\n" + results.to_string(index=False))
    Path("results").mkdir(exist_ok=True)
    results.to_csv("results/augmentation_comparison.csv", index=False)
    print("\nSaved results/augmentation_comparison.csv")


if __name__ == "__main__":  # needed on Windows for the worker processes
    main()
