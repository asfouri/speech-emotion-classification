"""Integration checks using synthetic WAVs, never the user's dataset."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import joblib
import numpy as np
import soundfile as sf
import yaml

from main import run_pipeline
from src.data import load_dataset
from src.preprocessing import extract_features
from src.train import split_dataset
from src.utils import load_config
from test import predict_emotion


ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audio = self.root / "audio"
        self.audio.mkdir()
        self.manifest = self.root / "labels.csv"
        self.settings = load_config(ROOT / "configs/config.yaml")["features"]
        self.settings["duration_seconds"] = 0.15

    def write_manifest(self, rows, columns=("filename", "emotion")):
        with self.manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(rows)

    def test_empty_and_duplicate_labels_are_rejected(self):
        self.write_manifest([])
        with self.assertRaisesRegex(ValueError, "empty"):
            load_dataset(self.audio, self.manifest)
        self.write_manifest([("one.wav", "happy"), ("one.wav", "sad")])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_dataset(self.audio, self.manifest)

    def test_missing_files_and_lfs_pointers_are_rejected(self):
        self.write_manifest([("one.wav", "happy")])
        with self.assertRaisesRegex(FileNotFoundError, "Audio file not found"):
            load_dataset(self.audio, self.manifest)
        (self.audio / "one.wav").write_text("version https://git-lfs.github.com/spec/v1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Git LFS pointer"):
            load_dataset(self.audio, self.manifest)

    def test_manifest_cannot_escape_audio_directory(self):
        self.write_manifest([("../outside.wav", "happy")])
        with self.assertRaisesRegex(ValueError, "inside audio_dir"):
            load_dataset(self.audio, self.manifest)

    def test_silence_is_rejected(self):
        path = self.audio / "silence.wav"
        sf.write(path, np.zeros(2400), 16000)
        with self.assertRaisesRegex(ValueError, "silence"):
            extract_features(path, self.settings)

    def test_recording_split_is_stratified_and_disjoint(self):
        labels = np.array(["happy", "sad"] * 15)
        train, test = split_dataset(labels, {"test_size": 0.2, "random_state": 42})
        self.assertFalse(set(train) & set(test))
        self.assertEqual(set(labels[test]), {"happy", "sad"})

    def test_split_without_a_rare_emotion_is_rejected(self):
        labels = np.array(["happy"] * 98 + ["sad"] * 2)
        with self.assertRaisesRegex(ValueError, "missing an emotion"):
            split_dataset(labels, {"test_size": 0.2, "random_state": 42})

    def test_training_artifacts_and_prediction_round_trip(self):
        rows = []
        samples = np.arange(2400) / 16000
        for speaker in range(12):
            for emotion, frequency in (("happy", 800), ("sad", 200)):
                filename = f"{speaker}_{emotion}.wav"
                signal = 0.3 * np.sin(2 * np.pi * (frequency + speaker) * samples)
                sf.write(self.audio / filename, signal, 16000)
                rows.append((filename, emotion, str(speaker)))
        self.write_manifest(rows, ("filename", "emotion", "speaker"))
        config = load_config(ROOT / "configs/config.yaml")
        config["paths"] = {
            "audio_dir": "audio", "labels_csv": "labels.csv",
            "model_path": "models/best_model.pkl", "results_dir": "results",
        }
        config["features"] = self.settings
        config["training"].update(cv_folds=3, test_size=0.25, n_jobs=1, group_column="speaker")
        config["models"] = {
            "svm": {"classifier__C": [1.0]},
            "random_forest": {"classifier__n_estimators": [5]},
            "knn": {"classifier__n_neighbors": [1, 3]},
        }
        config_dir = self.root / "configs"
        config_dir.mkdir()
        config_path = config_dir / "config.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        metrics = run_pipeline(config_path)
        saved_metrics = json.loads((self.root / "results/metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_metrics, metrics)
        self.assertEqual(set(metrics["model_selection"]), {"svm", "random_forest", "knn"})
        self.assertEqual(metrics["train_samples"] + metrics["test_samples"], 24)
        train_speakers = {name.split("_")[0] for name in metrics["train_filenames"]}
        test_speakers = {name.split("_")[0] for name in metrics["test_filenames"]}
        self.assertFalse(train_speakers & test_speakers)
        self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), metrics["test_samples"])
        self.assertTrue((self.root / "results/confusion_matrix.png").read_bytes().startswith(b"\x89PNG"))
        model_path = self.root / "models/best_model.pkl"
        artifact = joblib.load(model_path)
        self.assertEqual(artifact["pipeline"].named_steps["scaler"].n_samples_seen_, metrics["train_samples"])
        audio_path = self.audio / rows[0][0]
        prediction = predict_emotion(audio_path, model_path)
        self.assertIn(prediction, {"happy", "sad"})
        result = subprocess.run(
            [sys.executable, str(ROOT / "test.py"), str(audio_path), "--model", str(model_path)],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(json.loads(result.stdout)["emotion"], prediction)


if __name__ == "__main__":
    unittest.main()
