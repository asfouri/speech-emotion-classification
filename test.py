"""Command-line entry point for future standalone inference."""

import argparse

from src.config import ConfigError, load_config
from src.utils import resolve_project_path


def main() -> None:
    """Validate configuration and report the model path inference will use."""
    parser = argparse.ArgumentParser(description="Check the speech emotion inference setup.")
    parser.add_argument("--config", help="YAML configuration path, relative to the project root or absolute.")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except (ConfigError, OSError) as exc:
        parser.error(str(exc))

    model_path = resolve_project_path(config["paths"]["model_dir"]) / config["model"]["output_filename"]
    print(f"Configured model path: {model_path}")
    print("Model loading and inference will be implemented in a future task.")


if __name__ == "__main__":
    main()
