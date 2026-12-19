"""Create data/splits.csv: a fixed speaker-independent test set and CV folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src.splits import make_speaker_splits


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"


def unusable_reason(path):
    """Return why a recording cannot be used, or None if it is fine."""
    if not path.is_file():
        return "file not found"
    try:
        waveform, _ = sf.read(path, dtype="float32")
    except Exception as error:
        return f"cannot be decoded ({error})"
    if waveform.size == 0 or not np.any(waveform):
        return "completely silent"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-size", type=float, default=0.2, help="Share of actors in the test set (default: 0.2)")
    parser.add_argument("--folds", type=int, default=5, help="Cross-validation folds (default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "splits.csv")
    args = parser.parse_args()

    labels = pd.read_csv(DATA_DIR / "labels.csv", dtype=str)
    reasons = {name: unusable_reason(DATA_DIR / "audio" / name) for name in labels["filename"]}
    excluded = {name: reason for name, reason in reasons.items() if reason}
    for name, reason in excluded.items():
        print(f"Left out {name}: {reason}")
    labels = labels[~labels["filename"].isin(excluded)]

    try:
        splits = make_speaker_splits(labels, args.test_size, args.folds, args.seed)
    except ValueError as error:
        parser.exit(1, f"Could not split: {error}\n")

    output = PROJECT_DIR / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(output, index=False)

    part = np.where(splits["split"] == "test", "test", "fold " + splits["fold"].astype(str))
    summary = pd.crosstab(pd.Series(part, name="part"), splits["emotion"])
    summary.insert(0, "actors", splits.groupby(part)["actor"].nunique())
    summary["clips"] = summary.drop(columns="actors").sum(axis=1)
    print(f"\n{summary.to_string()}\n")
    test_actors = sorted(splits.loc[splits["split"] == "test", "actor"].unique())
    print(f"Test actors ({len(test_actors)}): {', '.join(test_actors)}")
    print(f"Saved {len(splits)} recordings to {output}")


if __name__ == "__main__":
    main()
