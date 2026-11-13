"""Shared path, logging, and reproducibility helpers."""

import logging
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def resolve_project_path(path: str | Path) -> Path:
    """Resolve relative paths from the repository root and accept absolute paths."""
    return (PROJECT_ROOT / Path(path).expanduser()).resolve()


def ensure_output_directory(path: str | Path) -> Path:
    """Create the output directory and its parents, or fail if the path is a file."""
    directory = resolve_project_path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def configure_logging(level: str) -> None:
    """Configure the application's root logger at the given level."""
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")


def set_random_seed(seed: int) -> None:
    """Seed Python's random module and NumPy's legacy global generator."""
    import numpy as np

    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 4294967295")
    random.seed(seed)
    np.random.seed(seed)
