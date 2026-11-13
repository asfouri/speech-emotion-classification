"""Validate configuration loading, paths, and error messages."""

import math
from pathlib import Path

import pytest
import yaml

from src.config import ConfigError, load_config
from src.utils import ensure_output_directory, resolve_project_path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_config(path, config):
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_default_config_loads():
    config = load_config()
    assert {"paths", "audio", "features", "training", "model", "logging"} <= config.keys()
    assert config["model"]["type"] == "svm"
    assert type(config["audio"]["sample_rate"]) is int
    assert type(config["audio"]["duration_seconds"]) is float
    assert type(config["audio"]["mono"]) is bool
    assert type(config["audio"]["normalize"]) is bool
    assert type(config["audio"]["trim_silence"]) is bool
    assert type(config["features"]["mfcc"]["n_mfcc"]) is int
    assert type(config["training"]["test_size"]) is float
    assert type(config["training"]["random_seed"]) is int
    assert type(config["training"]["cross_validation"]["enabled"]) is bool
    assert type(config["training"]["cross_validation"]["folds"]) is int
    assert type(config["model"]["hyperparameters"]["C"]) is float
    assert isinstance(config["model"]["output_filename"], str)
    assert isinstance(config["logging"]["level"], str)


def test_project_paths_resolve_from_repository_root(tmp_path, monkeypatch):
    config = load_config()
    monkeypatch.chdir(tmp_path)
    for key, expected in (
        ("raw_data_dir", REPO_ROOT / "data" / "raw"),
        ("processed_data_dir", REPO_ROOT / "data" / "processed"),
        ("model_dir", REPO_ROOT / "models"),
    ):
        assert resolve_project_path(config["paths"][key]) == expected
    assert resolve_project_path(tmp_path) == tmp_path.resolve()


def test_create_output_directory_is_idempotent(tmp_path):
    output = tmp_path / "nested" / "output"
    assert ensure_output_directory(output) == output.resolve()
    assert ensure_output_directory(output).is_dir()


def test_load_default_and_project_relative_config_from_another_directory(tmp_path, monkeypatch):
    expected = load_config()
    monkeypatch.chdir(tmp_path)
    assert load_config() == expected
    assert load_config("configs/config.yaml") == expected


def test_load_custom_config(tmp_path):
    config = load_config()
    config["audio"]["sample_rate"] = 22050
    assert load_config(_write_config(tmp_path / "custom.yaml", config)) == config


def test_missing_config_has_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"Configuration file not found: .*missing\.yaml"):
        load_config(tmp_path / "missing.yaml")


def test_invalid_yaml_has_clear_error(tmp_path):
    broken_config = tmp_path / "broken.yaml"
    broken_config.write_text("audio: [", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"Invalid YAML in .*broken\.yaml"):
        load_config(broken_config)


@pytest.mark.parametrize("contents", ["", "[]", "hello"])
def test_config_requires_mapping(tmp_path, contents):
    path = tmp_path / "non-mapping.yaml"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ConfigError, match="configuration root must be a mapping"):
        load_config(path)


def test_config_requires_sections(tmp_path):
    config = load_config()
    del config["paths"]
    with pytest.raises(ConfigError, match=r"Missing required setting: paths\.raw_data_dir"):
        load_config(_write_config(tmp_path / "missing-section.yaml", config))


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("paths.model_dir", " "),
        ("audio.sample_rate", True),
        ("audio.sample_rate", 0),
        ("audio.duration_seconds", math.inf),
        ("audio.normalize", "yes"),
        ("features.mfcc.n_mfcc", -1),
        ("features.mfcc.hop_length", 1.5),
        ("training.test_size", 0),
        ("training.test_size", 1),
        ("training.random_seed", 2**32),
        ("training.cross_validation.folds", 1),
        ("model.type", "unknown"),
        ("model.hyperparameters.C", -1),
        ("model.hyperparameters.kernel", "unknown"),
        ("model.hyperparameters.gamma", 0),
        ("model.hyperparameters.gamma", "unknown"),
        ("model.output_filename", "../model.joblib"),
        ("model.output_filename", "C:model.joblib"),
        ("model.output_filename", "model.joblib:stream"),
        ("model.output_filename", "NUL.joblib"),
        ("logging.level", "VERBOSE"),
    ],
)
def test_invalid_values_name_the_setting(tmp_path, setting, value):
    config = load_config()
    keys = setting.split(".")
    section = config
    for key in keys[:-1]:
        section = section[key]
    section[keys[-1]] = value
    with pytest.raises(ConfigError, match=setting.replace(".", r"\.")):
        load_config(_write_config(tmp_path / "invalid.yaml", config))
