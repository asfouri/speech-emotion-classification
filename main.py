"""Run feature extraction, model selection, and held-out evaluation."""

import argparse
from pathlib import Path

import joblib

from src.data import load_dataset
from src.evaluate import evaluate_model
from src.preprocessing import build_feature_matrix
from src.train import split_dataset, train_models
from src.utils import load_config


def run_pipeline(config_path="configs/config.yaml"):
    config = load_config(config_path)
    paths, labels, groups = load_dataset(
        config["paths"]["audio_dir"], config["paths"]["labels_csv"],
        config["training"].get("group_column"),
    )
    train, test = split_dataset(labels, config["training"], groups)
    print(f"Extracting features from {len(paths)} recordings...", flush=True)
    features = build_feature_matrix(paths, config["features"])
    model, name, scores = train_models(
        features[train], labels[train], config["training"], config["models"],
        groups[train] if groups is not None else None,
    )
    model_path = Path(config["paths"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "best_model": name, "model_selection": scores,
        "train_samples": len(train), "test_samples": len(test),
        "random_state": config["training"]["random_state"],
        "split": "speaker" if groups is not None else "stratified_recording",
        "train_filenames": [str(paths[i].relative_to(config["paths"]["audio_dir"])) for i in train],
        "test_filenames": [str(paths[i].relative_to(config["paths"]["audio_dir"])) for i in test],
    }
    metrics = evaluate_model(model, features[test], labels[test], config["paths"]["results_dir"], metadata)
    joblib.dump({"format_version": 1, "pipeline": model, "features": config["features"], "model_name": name}, model_path)
    print(f"Saved {name} to {model_path}; held-out macro F1: {metrics['f1_macro']:.4f}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    try:
        run_pipeline(args.config)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
