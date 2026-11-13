"""Command-line entry point for the future training pipeline."""

import argparse

from src.config import ConfigError, load_config
from src.utils import configure_logging, resolve_project_path


def main() -> None:
    """Validate configuration and report the paths training will use."""
    parser = argparse.ArgumentParser(description="Check the speech emotion training setup.")
    parser.add_argument("--config", help="YAML configuration path, relative to the project root or absolute.")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except (ConfigError, OSError) as exc:
        parser.error(str(exc))

    configure_logging(config["logging"]["level"])
    paths = config["paths"]
    raw_data = resolve_project_path(paths["raw_data_dir"])
    processed_data = resolve_project_path(paths["processed_data_dir"])
    model_path = resolve_project_path(paths["model_dir"]) / config["model"]["output_filename"]

    print("Configuration is valid and the project scaffold is ready.")
    print(f"Raw dataset directory: {raw_data}")
    print(f"Processed dataset directory: {processed_data}")
    print(f"Model output path: {model_path}")
    print("Training will be implemented in a future task.")


if __name__ == "__main__":
    main()
