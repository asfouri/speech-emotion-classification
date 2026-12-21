"""Classify one or more WAV files with the fitted 566-feature SVM."""
import argparse
from pathlib import Path

from pipeline_566 import MODEL, recording_row, smile
import joblib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="+")
    args = parser.parse_args()
    if not MODEL.is_file():
        parser.error("Run python final_model_566.py --train-only to create the model first")
    saved = joblib.load(MODEL)
    smile.init()
    for path in args.audio:
        if not path.is_file():
            parser.error(f"Audio file not found: {path}")
        try:
            row = recording_row(path, saved)
        except (ValueError, OSError, RuntimeError) as error:
            parser.error(f"Could not extract features from {path}: {error}")
        print(f"{path.name}: {saved['model'].predict(row)[0]}")


if __name__ == "__main__":
    main()
