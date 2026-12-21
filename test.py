"""Use the trained model on unseen recordings, without any training.

    python test.py                    classify the demo clips of held-out actors
    python test.py voice.wav ...      classify your own recordings
    python test.py --evaluate         score all recordings of the held-out actors
"""
import argparse
from pathlib import Path

from src.config import DEFAULT_CONFIG, load_config
from src.predict import load_model, predict_recording


def evaluate_held_out(bundle, config, workers):
    """Score the saved model on the 19 held-out actors and rewrite the reports."""
    from src.evaluate import evaluate
    from src.feature_cache import cached_features
    from src.splits import load_partitions
    _, test = load_partitions(config.splits, config.dataset)
    base, extra = cached_features(test.index, "test", config, workers)
    evaluate(bundle, test, base, extra, config.results)


def main():
    """Load the trained model, then predict or evaluate."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", nargs="*", type=Path, metavar="WAV", help="recordings to classify")
    parser.add_argument("--evaluate", action="store_true", help="score all held-out recordings")
    parser.add_argument("--workers", type=int, help="number of extraction processes")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="settings file")
    args = parser.parse_args()
    if args.evaluate and args.recordings:
        parser.error("Give recordings or --evaluate, not both")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    config = load_config(args.config)
    if not config.model.is_file():
        parser.error(f"Missing model {config.model}. Train it first with python main.py")

    bundle = load_model(config.model)
    if args.evaluate:
        evaluate_held_out(bundle, config, args.workers)
        return
    for path in args.recordings or [config.audio / name for name in config.demo_recordings]:
        if not path.is_file():
            parser.error(f"Missing file: {path}")
        try:
            emotion, _ = predict_recording(path, bundle)
        except (ValueError, OSError, RuntimeError) as error:
            parser.error(f"Could not extract features from {path}: {error}")
        print(f"{path.name}: {emotion}")


if __name__ == "__main__":
    main()
