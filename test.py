"""Predict emotion from a WAV file using a trusted local model artifact."""

import argparse
import json
from pathlib import Path

import joblib

from src.preprocessing import extract_features
from src.utils import load_config
from src.data import decode_audio

def predict_emotion(audio_path, model_path):
    audio_path, model_path = Path(audio_path), Path(model_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}. Run main.py first.")
    # Pickle/joblib can execute code: load only artifacts you created or trust.
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or artifact.get("format_version") != 1:
        raise ValueError("Unsupported model artifact. Retrain with main.py.")
    features = extract_features(audio_path, artifact["features"])
    return str(artifact["pipeline"].predict(features.reshape(1, -1))[0])


def main():
    # parser = argparse.ArgumentParser(description=__doc__)
    # parser.add_argument("audio", help="Path to a WAV recording")
    # parser.add_argument("--model", help="Override the saved model path")
    # parser.add_argument("--config", default="configs/config.yaml")
    # args = parser.parse_args()
    # try:
    #     model_path = args.model or load_config(args.config)["paths"]["model_path"]
    #     emotion = predict_emotion(args.audio, model_path)
    # except (ValueError, FileNotFoundError) as exc:
    #     parser.exit(1, f"Error: {exc}\n")
    # print(json.dumps({"filename": str(args.audio), "emotion": emotion}))
    PROJECT_DIR = Path(__file__).resolve().parent
    audio_path = (
    PROJECT_DIR / "data" / "audio" / "1001_DFA_ANG_XX.wav"
    )

    waveform, sample_rate=decode_audio(audio_path)
    print(waveform)


if __name__ == "__main__":
    main()
