"""Configuration and output helpers shared by the command line tools."""

import json
from pathlib import Path

import yaml


def load_config(path="configs/config.yaml"):
    """Resolve project paths relative to the directory above configs/."""
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    root = path.parent.parent
    for key in ("audio_dir", "labels_csv", "model_path", "results_dir"):
        value = Path(config["paths"][key])
        config["paths"][key] = value if value.is_absolute() else root / value
    return config


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
