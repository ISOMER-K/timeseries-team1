import tempfile
import unittest
from pathlib import Path

import pandas as pd

from split_evidence import (
    read_membership_csv,
    validate_split_membership,
)


class SplitEvidenceTests(unittest.TestCase):
    def test_membership_reader_does_not_load_target_columns(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "test_manifest.csv"
            path.write_text(
                "split,pitch_uid,video_id,game_pk,zone_source_raw,zone_id\n"
                "test,p1,v1,10,DO_NOT_READ,DO_NOT_READ\n",
                encoding="utf-8",
            )
            frame = read_membership_csv(path)
        self.assertEqual(set(frame.columns), {"split", "pitch_uid", "video_id", "game_pk"})
        self.assertNotIn("DO_NOT_READ", frame.to_string())

    def test_validates_counts_assignments_and_approved_game_lists(self):
        manifests = {
            "train": pd.DataFrame([{"split": "train", "pitch_uid": "p1", "video_id": "v1", "game_pk": "10"}]),
            "validation": pd.DataFrame([{"split": "validation", "pitch_uid": "p2", "video_id": "v2", "game_pk": "20"}]),
            "test": pd.DataFrame([{"split": "test", "pitch_uid": "p3", "video_id": "v3", "game_pk": "30"}]),
        }
        combined = pd.concat(manifests.values(), ignore_index=True)
        assignment = pd.DataFrame([
            {"split": "train", "game_pk": "10"},
            {"split": "validation", "game_pk": "20"},
            {"split": "test", "game_pk": "30"},
        ])
        decision = """사용자 확정 — 2026-11-08
**Train (1):** 10
**Validation (1):** 20
**Test (1):** 30
"""
        result = validate_split_membership(
            manifests, combined, assignment, decision,
            expected_games={"train": 1, "validation": 1, "test": 1},
            expected_pitches={"train": 1, "validation": 1, "test": 1},
        )
        self.assertEqual(result["total_games"], 3)
        self.assertEqual(result["total_pitches"], 3)
        self.assertEqual(result["game_overlap_counts"], {"train/validation": 0, "train/test": 0, "validation/test": 0})

    def test_rejects_game_or_pitch_overlap(self):
        manifests = {
            "train": pd.DataFrame([{"split": "train", "pitch_uid": "p1", "video_id": "v1", "game_pk": "10"}]),
            "validation": pd.DataFrame([{"split": "validation", "pitch_uid": "p1", "video_id": "v2", "game_pk": "20"}]),
            "test": pd.DataFrame([{"split": "test", "pitch_uid": "p3", "video_id": "v3", "game_pk": "10"}]),
        }
        with self.assertRaises(ValueError):
            validate_split_membership(
                manifests,
                pd.concat(manifests.values()),
                pd.DataFrame(),
                "",
                expected_games={"train": 1, "validation": 1, "test": 1},
                expected_pitches={"train": 1, "validation": 1, "test": 1},
            )
