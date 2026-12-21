"""Step 5 (TODO.md): does each preprocessing choice help classification?

Rebuilds the 121 features with one preprocessing step changed at a time, then
scores the best model (SVC, C=1) on the same 5 speaker folds (training actors only):

  no_denoise      no noise reduction, silence trimmed
  highpass_only   high-pass 80 Hz only, silence trimmed
  loudness_norm   high-pass 80 Hz, then every recording set to the same loudness, silence trimmed
  current         high-pass + Wiener, silence trimmed   (data/processed/features.csv)
  no_trim         high-pass + Wiener, silence kept

Each variant's features are saved in data/processed/features_<variant>.csv and
reused on the next run, so only a new variant is built (about 8 minutes on 8 cores).

  python compare_preprocessing.py
"""

import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import recall_score
from sklearn.model_selection import PredefinedSplit, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import decode_audio
from src.features import extract_features, feature_columns
from src.preprocessing import highpass_filter, reduce_noise, silence_bounds
from src.splits import load_splits

PROCESSED = Path("data/processed")
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]


def no_denoise(waveform, sample_rate):
    return waveform


TARGET_RMS = 0.05  # -26 dBFS: loud enough for speech, leaves headroom so few peaks clip


def highpass_loudness_norm(waveform, sample_rate):
    """High-pass, then scale the recording to the same average loudness as all the others."""
    filtered = highpass_filter(waveform, sample_rate)
    start, end = silence_bounds(filtered, sample_rate)  # measure loudness on speech only, not on silence
    rms = np.sqrt(np.mean(filtered[..., start:end] ** 2))
    return filtered * (TARGET_RMS / rms) if rms > 0 else filtered


# variant -> (noise reduction, trim silence); None = the features run.py already built
VARIANTS = {
    "no_denoise": (no_denoise, True),
    "highpass_only": (highpass_filter, True),
    "loudness_norm": (highpass_loudness_norm, True),
    "current": None,
    "no_trim": (reduce_noise, False),
}


def features_of(filename, denoise, trim):
    """Same steps as preprocess_dataset.py + extract_features.py, kept in memory."""
    waveform, sample_rate = decode_audio(Path("data/audio") / filename)
    cleaned = denoise(waveform, sample_rate)
    if trim:
        start, end = silence_bounds(cleaned, sample_rate)
        cleaned = cleaned[..., start:end]
    # run.py saves 16-bit WAVs, which clips loud samples; do the same so variants stay comparable
    return {"filename": filename, **extract_features(np.clip(cleaned, -1, 1), sample_rate)}


def build_features(name, denoise, trim, filenames):
    path = PROCESSED / f"features_{name}.csv"
    if not path.is_file():
        print(f"  building {path} ({len(filenames)} recordings)...", flush=True)
        with Pool(os.cpu_count()) as pool:
            rows = pool.map(partial(features_of, denoise=denoise, trim=trim), filenames, chunksize=20)
        pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")
    return pd.read_csv(path)


def main():
    splits = load_splits()
    rows = []
    for name, steps in VARIANTS.items():
        print(f"{name}:", flush=True)
        features = pd.read_csv(PROCESSED / "features.csv") if steps is None else \
            build_features(name, *steps, splits["filename"].tolist())
        table = splits.merge(features, on="filename", validate="one_to_one")
        train = table[table["split"] == "train"]
        X, y = train[feature_columns(train)], train["emotion"]

        model = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                          ("model", SVC(C=1, gamma="scale"))])
        folds = PredefinedSplit(train["fold"])
        scores = cross_validate(model, X, y, cv=folds, n_jobs=-1, scoring=["balanced_accuracy", "f1_macro"])
        # every training recording is predicted once, by the model that did not see its actor
        predicted = cross_val_predict(model, X, y, cv=folds, n_jobs=-1)
        recalls = recall_score(y, predicted, labels=EMOTIONS, average=None)

        rows.append({"variant": name,
                     "balanced_acc": scores["test_balanced_accuracy"].mean(),
                     "bacc_std": scores["test_balanced_accuracy"].std(),
                     "f1_macro": scores["test_f1_macro"].mean(),
                     **{f"recall_{e}": r for e, r in zip(EMOTIONS, recalls)}})
        print(f"  balanced acc {rows[-1]['balanced_acc']:.3f} ± {rows[-1]['bacc_std']:.3f}", flush=True)

    results = pd.DataFrame(rows).round(3)
    pd.set_option("display.width", 200)
    print("\n" + results.to_string(index=False))
    Path("results").mkdir(exist_ok=True)
    results.to_csv("results/preprocessing_comparison.csv", index=False)
    print("\nSaved results/preprocessing_comparison.csv")


if __name__ == "__main__":  # needed on Windows for the worker processes
    main()
