"""Train the emotion classifier: load data, extract features, fit, save and evaluate."""
import argparse
from pathlib import Path

from src.config import DEFAULT_CONFIG, load_config
from src.evaluate import evaluate
from src.feature_cache import cached_features
from src.predict import load_model
from src.splits import load_partitions
from src.train import cross_validate, fit_model, save_model


def parse_arguments():
    """Read the command line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv", action="store_true", help="run the five fixed speaker folds before training")
    parser.add_argument("--train-only", action="store_true", help="skip the evaluation on held-out actors")
    parser.add_argument("--force", action="store_true", help="extract all features again from the WAV files")
    parser.add_argument("--workers", type=int, help="number of extraction processes")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="settings file")
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    return args


def main():
    """Run the complete training pipeline."""
    args = parse_arguments()
    config = load_config(args.config)
    train, test = load_partitions(config.splits, config.dataset)

    base, extra = cached_features(train.index, "train", config, args.workers, args.force)
    if args.cv:
        cross_validate(train, base, extra, config)
    save_model(fit_model(train, base, extra, config), base, extra, config)
    del base, extra  # the training matrix is large and no longer needed

    if not args.train_only:
        base, extra = cached_features(test.index, "test", config, args.workers, args.force)
        evaluate(load_model(config.model), test, base, extra, config.results)


if __name__ == "__main__":
    main()
