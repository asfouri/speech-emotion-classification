"""Check that speaker splits keep every actor in exactly one place."""

import unittest

import pandas as pd

from src.config import ROOT, load_config
from src.splits import actor_of, check_speaker_splits, make_speaker_splits


EMOTIONS = {"ANG": "angry", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}


def fake_labels(n_actors=30, sentences=("DFA", "IEO", "IOM")):
    rows = [
        {"filename": f"{1001 + actor}_{sentence}_{code}_XX.wav", "emotion": emotion}
        for actor in range(n_actors)
        for sentence in sentences
        for code, emotion in EMOTIONS.items()
    ]
    return pd.DataFrame(rows)


class SpeakerSplitTest(unittest.TestCase):
    def setUp(self):
        self.labels = fake_labels()
        self.splits = make_speaker_splits(self.labels, test_size=0.2, n_folds=5, random_state=0)

    def test_reads_actor_from_filename(self):
        self.assertEqual(actor_of("1042_IEO_SAD_HI.wav"), "1042")
        self.assertEqual(actor_of("sub/1042_IEO_SAD_HI.wav"), "1042")

    def test_keeps_every_recording(self):
        self.assertEqual(sorted(self.splits["filename"]), sorted(self.labels["filename"]))

    def test_each_actor_is_in_one_place_only(self):
        place = self.splits["split"] + self.splits["fold"].astype(str)
        self.assertTrue((place.groupby(self.splits["actor"]).nunique() == 1).all())

    def test_test_set_is_about_a_fifth_of_actors(self):
        test_actors = self.splits.loc[self.splits["split"] == "test", "actor"].nunique()
        self.assertEqual(test_actors, 6)  # 20% of 30 actors

    def test_folds_cover_all_training_actors_with_all_emotions(self):
        train = self.splits[self.splits["split"] == "train"]
        self.assertEqual(sorted(train["fold"].unique()), [0, 1, 2, 3, 4])
        for _, rows in train.groupby("fold"):
            self.assertEqual(set(rows["emotion"]), set(EMOTIONS.values()))

    def test_same_seed_gives_same_split(self):
        again = make_speaker_splits(self.labels, test_size=0.2, n_folds=5, random_state=0)
        pd.testing.assert_frame_equal(self.splits, again)

    def test_recreates_the_split_used_by_the_project(self):
        labels = pd.read_csv(ROOT / "data" / "labels.csv")
        labels = labels[labels["filename"] != "1076_MTI_SAD_XX.wav"]  # the only silent recording
        saved = pd.read_csv(load_config().splits, dtype={"actor": str})
        pd.testing.assert_frame_equal(make_speaker_splits(labels), saved)

    def test_check_rejects_actor_in_two_parts(self):
        broken = self.splits.copy()
        first_test_row = broken.index[broken["split"] == "test"][0]
        broken.loc[first_test_row, ["split", "fold"]] = ["train", 0]
        with self.assertRaises(ValueError):
            check_speaker_splits(broken, n_folds=5)

    def test_rejects_too_few_actors(self):
        with self.assertRaises(ValueError):
            make_speaker_splits(fake_labels(n_actors=4), n_folds=5)


if __name__ == "__main__":
    unittest.main()
