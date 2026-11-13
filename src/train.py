"""Training pipeline interface for speech emotion classification."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any


def train(config: Mapping[str, Any]) -> Path:
    """Train from validated settings and return the saved model's path.

    Dataset integration, splitting, cross-validation, fitting, and persistence
    are planned for later tickets.
    """
    raise NotImplementedError("The training pipeline is planned for a later ticket.")
