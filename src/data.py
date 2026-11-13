"""Dataset discovery and validation interfaces for labeled audio."""

from pathlib import Path

from .utils import resolve_project_path

SUPPORTED_AUDIO_EXTENSIONS = frozenset({".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aiff"})


def validate_dataset_directory(path: str | Path) -> Path:
    """Return an existing dataset directory as an absolute path."""
    directory = resolve_project_path(path)
    if not directory.exists():
        raise FileNotFoundError(f"Dataset directory not found: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {directory}")
    return directory


def is_supported_audio_file(path: str | Path) -> bool:
    """Check the filename extension without reading the file."""
    return Path(path).suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS


def load_dataset(dataset_dir: str | Path) -> list[tuple[Path, str]]:
    """Discover audio files in a dataset and return (absolute path, emotion) pairs."""
    raise NotImplementedError("Dataset discovery and emotion label parsing are planned for a later ticket.")
