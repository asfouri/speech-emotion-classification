"""Smoke tests for clean imports and both command-line entry points."""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_imports_in_fresh_interpreter():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import src, src.config, src.data, src.preprocessing, src.model, "
            "src.train, src.evaluate, src.utils, main, test",
        ],
        cwd=REPO_ROOT,
        check=True,
    )


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        ("main.py", "Training will be implemented in a future task."),
        ("test.py", "Model loading and inference will be implemented in a future task."),
    ],
)
def test_cli_with_project_relative_config_from_another_directory(tmp_path, script, expected):
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / script), "--config", "configs/config.yaml"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert expected in result.stdout
    assert str(REPO_ROOT / "models" / "svm_emotion_classifier.joblib") in result.stdout


def test_build_classifier_returns_unfitted_svm():
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    from src.config import load_config
    from src.model import build_classifier

    config = load_config()
    classifier = build_classifier(config)
    for key, value in config["model"]["hyperparameters"].items():
        assert classifier.get_params()[key] == value
    assert classifier.random_state == config["training"]["random_seed"]
    with pytest.raises(NotFittedError):
        check_is_fitted(classifier)
