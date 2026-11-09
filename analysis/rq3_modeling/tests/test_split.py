import unittest

import pandas as pd

from split import SplitContractError, validate_splits


def _manifest(split, games, prefix):
    return pd.DataFrame({
        "split": [split] * len(games),
        "game_pk": games,
        "pitch_uid": [f"{prefix}-{i}" for i in range(len(games))],
    })


class SplitTests(unittest.TestCase):
    def test_game_and_pitch_ids_must_not_cross_splits(self):
        manifests = {
            "train": _manifest("train", [1, 2], "t"),
            "validation": _manifest("validation", [2], "v"),
            "test": _manifest("test", [3], "x"),
        }
        with self.assertRaisesRegex(SplitContractError, "game_pk overlap"):
            validate_splits(manifests)

    def test_all_three_manifests_are_required(self):
        with self.assertRaisesRegex(SplitContractError, "missing split manifests"):
            validate_splits({"train": _manifest("train", [1], "t")})

    def test_unique_complete_manifests_return_counts(self):
        result = validate_splits({
            "train": _manifest("train", [1, 2], "t"),
            "validation": _manifest("validation", [3], "v"),
            "test": _manifest("test", [4], "x"),
        })
        self.assertEqual(result["train"]["games"], 2)
        self.assertEqual(result["validation"]["pitches"], 1)
