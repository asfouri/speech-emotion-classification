"""Step 7: predict the emotion of new recordings with the final model.

Applies the same steps as training (high-pass 80 Hz, silence trimming,
121 features), then the SVC saved by final_model.py.

  python predict.py data/audio/1001_DFA_ANG_XX.wav
  python predict.py my_voice.wav another.wav
"""

import argparse
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd

from src.data import decode_audio
from src.features import extract_features
from src.preprocessing import highpass_filter, silence_bounds

TRAINING_RATE = 16000  # CREMA-D sample rate


def recording_features(path):
    """Same preprocessing as the training data: high-pass, trim, clip like a 16-bit WAV, features."""
    waveform, sample_rate = decode_audio(path)
    if sample_rate != TRAINING_RATE:  # phone/PC recordings are 44.1 or 48 kHz; features were learned at 16 kHz
        waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=TRAINING_RATE)
        sample_rate = TRAINING_RATE
    cleaned = highpass_filter(waveform, sample_rate)
    start, end = silence_bounds(cleaned, sample_rate)
    return extract_features(np.clip(cleaned[..., start:end], -1, 1), sample_rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="+", help="WAV file(s) to classify")
    parser.add_argument("--model", type=Path, default=Path("models/emotion_svc.joblib"))
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"{args.model} not found: run python final_model.py first.")
    saved = joblib.load(args.model)
    model, columns = saved["model"], saved["columns"]

    for path in args.audio:
        if not path.is_file():
            print(f"{path}: file not found")
            continue
        try:
            row = pd.DataFrame([recording_features(path)])[columns]
        except Exception as error:  # an unreadable or silent file should not stop the other files
            print(f"{path}: could not analyse ({error})")
            continue
        print(f"{path.name}: {model.predict(row)[0].upper()}")


if __name__ == "__main__":
    main()
