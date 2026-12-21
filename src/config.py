"""Load the project settings from configs/config.yaml."""
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class Config:
    """Settings used by training, evaluation and prediction. All paths are absolute."""

    audio: Path
    splits: Path
    feature_cache: Path
    model: Path
    results: Path
    dataset: dict
    compare_features: int
    selected_features: int
    prosody_weight: float
    ridge_alpha: float
    workers: int
    demo_recordings: tuple


def load_config(path=DEFAULT_CONFIG):
    """Read a YAML file and return a Config. Relative paths start at the project root."""
    with open(path, encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    return Config(
        **{name: ROOT / value for name, value in settings["paths"].items()},
        **settings["model"],
        **settings["extraction"],
        dataset=settings["dataset"],
        demo_recordings=tuple(settings["demo_recordings"]),
    )
