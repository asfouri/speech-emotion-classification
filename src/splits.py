"""Speaker-independent train/test split and cross-validation folds."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

EMOTIONS = ("angry", "disgust", "fear", "happy", "neutral", "sad")


def actor_of(filename):
    """CREMA-D actor ID: the first 4 digits of the filename, e.g. 1001."""
    return str(filename).split("/")[-1][:4]


def make_speaker_splits(labels, test_size=0.2, n_folds=5, random_state=42):
    """
    Assign every recording to the test set or to one training fold, by actor.

    All recordings of an actor go to the same place, so no voice is seen in
    both training and evaluation. The test set is a share of the actors; the
    remaining actors are divided into n_folds cross-validation folds with
    StratifiedGroupKFold, which keeps the emotion mix similar in every fold.

    Parameters:
        labels: DataFrame with filename and emotion columns.
        test_size: Share of actors held out for the final test.
        n_folds: Number of cross-validation folds among training actors.
        random_state: Seed, so the same split is produced every time.

    Returns:
        DataFrame with filename, actor, emotion, split ("train" or "test")
        and fold (0 to n_folds - 1 for training rows, -1 for test rows).
    """

    if not {"filename", "emotion"}.issubset(labels.columns):
        raise ValueError("labels must have filename and emotion columns.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")

    table = labels[["filename", "emotion"]].reset_index(drop=True).copy()
    table.insert(1, "actor", table["filename"].map(actor_of))
    actors = table["actor"].to_numpy()
    if len(np.unique(actors)) < n_folds + 1:
        raise ValueError("Not enough actors for a test set and the requested folds.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_index, test_index = next(splitter.split(table, table["emotion"], actors))

    table["split"] = "train"
    table.loc[test_index, "split"] = "test"
    table["fold"] = -1

    train = table.loc[train_index]
    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    for fold, (_, validation) in enumerate(folds.split(train, train["emotion"], train["actor"])):
        table.loc[train.index[validation], "fold"] = fold

    check_speaker_splits(table, n_folds)
    return table


def check_speaker_splits(table, n_folds=5):
    """Raise ValueError if an actor is in two places or a part lacks an emotion."""

    parts = np.where(table["split"] == "test", "test", "fold " + table["fold"].astype(str))
    places = pd.Series(parts).groupby(table["actor"].to_numpy()).nunique()
    if (places > 1).any():
        raise ValueError(f"Actors in more than one part: {list(places[places > 1].index)}")

    train = table[table["split"] == "train"]
    if sorted(train["fold"].unique()) != list(range(n_folds)):
        raise ValueError("Every training row needs a fold between 0 and n_folds - 1.")
    if (table.loc[table["split"] == "test", "fold"] != -1).any():
        raise ValueError("Test rows must have fold -1.")

    emotions = set(table["emotion"])
    for part, rows in table.groupby(parts):
        if set(rows["emotion"]) != emotions:
            raise ValueError(f"{part} is missing an emotion.")


def load_splits(path="data/splits.csv"):
    """Read the saved split file and check it before use."""

    table = pd.read_csv(path, dtype={"actor": str})
    check_speaker_splits(table, n_folds=table["fold"].max() + 1)
    return table


def load_partitions(path, expected):
    """
    Load the fixed split and separate the training and test recordings.

    Parameters:
        path: The split file.
        expected: dict with the recording, actor and fold counts (see config.yaml).

    Returns:
        (train, test) DataFrames indexed by file name, with no actor in common.
    """

    split = load_splits(path).set_index("filename", verify_integrity=True)
    if not split["actor"].eq(split.index.str[:4]).all() or set(split["emotion"]) != set(EMOTIONS):
        raise ValueError("Invalid actor or emotion in the split")
    train, test = split[split["split"] == "train"], split[split["split"] == "test"]
    found = {
        "train_recordings": len(train), "train_actors": train["actor"].nunique(),
        "test_recordings": len(test), "test_actors": test["actor"].nunique(),
        "folds": train["fold"].nunique(),
    }
    if found != expected or len(train) + len(test) != len(split):
        raise ValueError(f"The split has {found}, expected {expected}")
    return train, test
