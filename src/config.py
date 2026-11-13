"""Load and validate the project's YAML settings."""

import math
import ntpath
from pathlib import Path
from typing import Any

import yaml

from .utils import LOG_LEVELS, resolve_project_path

DEFAULT_CONFIG_PATH = Path("configs/config.yaml")


class ConfigError(ValueError):
    """A configuration file could not be parsed or failed validation."""


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML from an absolute path or a path relative to the project root."""
    config_path = resolve_project_path(DEFAULT_CONFIG_PATH if path is None else path)
    try:
        with config_path.open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuration file not found: {config_path}") from exc
    except (yaml.YAMLError, UnicodeError) as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc
    except OSError as exc:
        raise OSError(f"Cannot read configuration file {config_path}: {exc}") from exc

    try:
        _validate_config(config)
    except ConfigError as exc:
        raise ConfigError(f"Invalid configuration in {config_path}: {exc}") from exc
    return config


def _require(config: Any, key: str, expected_type: type | tuple[type, ...]) -> Any:
    """Look up a dotted setting and enforce its type, excluding bool from numbers."""
    value = config
    parent = "configuration root"
    for part in key.split("."):
        if not isinstance(value, dict):
            raise ConfigError(f"{parent} must be a mapping")
        if part not in value:
            raise ConfigError(f"Missing required setting: {key}")
        value = value[part]
        parent = part

    expected_types = (
        expected_type if isinstance(expected_type, tuple) else (expected_type,)
    )
    if type(value) not in expected_types:
        names = " or ".join(item.__name__ for item in expected_types)
        raise ConfigError(f"{key} must be of type {names}")
    return value


def _require_positive_number(value: int | float, key: str) -> None:
    try:
        number = float(value)
    except OverflowError as exc:
        raise ConfigError(f"{key} must be a positive finite number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ConfigError(f"{key} must be a positive finite number")


def _validate_config(config: Any) -> None:
    for key in ("paths.raw_data_dir", "paths.processed_data_dir", "paths.model_dir"):
        path = _require(config, key, str)
        if not path.strip() or "\0" in path:
            raise ConfigError(f"{key} must be a nonempty path without null characters")

    for key in (
        "audio.sample_rate",
        "features.mfcc.n_mfcc",
        "features.mfcc.n_fft",
        "features.mfcc.hop_length",
    ):
        if _require(config, key, int) <= 0:
            raise ConfigError(f"{key} must be a positive integer")

    duration_key = "audio.duration_seconds"
    _require_positive_number(_require(config, duration_key, (int, float)), duration_key)
    for key in (
        "audio.mono",
        "audio.normalize",
        "audio.trim_silence",
        "training.cross_validation.enabled",
    ):
        _require(config, key, bool)

    if not 0 < _require(config, "training.test_size", (int, float)) < 1:
        raise ConfigError("training.test_size must be strictly between 0 and 1")
    if not 0 <= _require(config, "training.random_seed", int) < 2**32:
        raise ConfigError("training.random_seed must be between 0 and 4294967295")
    if _require(config, "training.cross_validation.folds", int) < 2:
        raise ConfigError("training.cross_validation.folds must be at least 2")

    if _require(config, "model.type", str) != "svm":
        raise ConfigError("model.type must be 'svm'")
    regularization_key = "model.hyperparameters.C"
    _require_positive_number(_require(config, regularization_key, (int, float)), regularization_key)
    kernel = _require(config, "model.hyperparameters.kernel", str)
    if kernel not in {"linear", "poly", "rbf", "sigmoid"}:
        raise ConfigError(
            "model.hyperparameters.kernel must be linear, poly, rbf, or sigmoid"
        )
    gamma = _require(config, "model.hyperparameters.gamma", (str, int, float))
    if isinstance(gamma, str):
        if gamma not in {"scale", "auto"}:
            raise ConfigError(
                "model.hyperparameters.gamma must be 'scale', 'auto', or a positive number"
            )
    else:
        _require_positive_number(gamma, "model.hyperparameters.gamma")

    filename = _require(config, "model.output_filename", str)
    if (
        not filename.strip()
        or filename in {".", ".."}
        or any(character in filename for character in "/\\:")
        or ntpath.isreserved(filename)
    ):
        raise ConfigError("model.output_filename must be a portable filename with no directory")

    if _require(config, "logging.level", str) not in LOG_LEVELS:
        raise ConfigError(f"logging.level must be one of: {', '.join(sorted(LOG_LEVELS))}")
