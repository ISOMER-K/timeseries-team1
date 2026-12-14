import csv
import tempfile
import unittest
from pathlib import Path

from e1_data import load_e1_records


class E1DataTests(unittest.TestCase):
    def test_loader_reads_only_train_validation_targets_and_fixed_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            delivery = root / "delivery"
            split = root / "split"
            (delivery / "data/labels").mkdir(parents=True)
            (delivery / "data/runs/gerrit_cole_v2").mkdir(parents=True)
            split.mkdir()
            manifest_fields = ("split", "pitch_uid", "video_id", "game_pk", "zone_source_raw", "zone_id")
            for name, rows in (
                ("train_manifest_v1.csv", [{
                    "split": "train", "pitch_uid": "p1", "video_id": "v1", "game_pk": "g1",
                    "zone_source_raw": "1", "zone_id": "0",
                }]),
                ("validation_manifest_v1.csv", [{
                    "split": "validation", "pitch_uid": "p2", "video_id": "v2", "game_pk": "g2",
                    "zone_source_raw": "14", "zone_id": "12",
                }]),
            ):
                with (split / name).open("w", newline="", encoding="utf-8") as output:
                    writer = csv.DictWriter(output, fieldnames=manifest_fields)
                    writer.writeheader()
                    writer.writerows(rows)
            label_fields = (
                "pitch_uid", "video_id", "game_pk", "zone_source_raw", "zone_id", "field_status", "balls", "strikes",
                "outs_when_up", "stand", "p_throws", "inning", "inning_topbot", "pitch_type",
            )
            label_rows = [
                {"pitch_uid": "p1", "video_id": "v1", "game_pk": "g1", "zone_source_raw": "1", "field_status": "observed",
                 "zone_id": "0", "balls": "1", "strikes": "2", "outs_when_up": "0",
                 "stand": "R", "p_throws": "R", "inning": "1", "inning_topbot": "Top", "pitch_type": "FF"},
                {"pitch_uid": "p2", "video_id": "v2", "game_pk": "g2", "zone_source_raw": "14", "field_status": "observed",
                 "zone_id": "12", "balls": "0", "strikes": "0", "outs_when_up": "1",
                 "stand": "L", "p_throws": "R", "inning": "2", "inning_topbot": "Bot", "pitch_type": "CH"},
                {"pitch_uid": "test-only", "video_id": "vt", "game_pk": "gt", "zone_source_raw": "NOT_A_ZONE", "field_status": "observed",
                 "zone_id": "NOT_A_CLASS", "balls": "0", "strikes": "0", "outs_when_up": "0",
                 "stand": "R", "p_throws": "R", "inning": "1", "inning_topbot": "Top", "pitch_type": "FF"},
            ]
            with (delivery / "data/labels/labels_context.csv").open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=label_fields)
                writer.writeheader()
                writer.writerows(label_rows)
            event_fields = ("pitch_uid", "video_id", "pkh_idx", "fs_idx", "t_pkh", "t_fs")
            event_rows = [
                {"pitch_uid": "p1", "video_id": "v1", "pkh_idx": "2", "fs_idx": "5", "t_pkh": "0.1", "t_fs": "0.2"},
                {"pitch_uid": "p2", "video_id": "v2", "pkh_idx": "3", "fs_idx": "9", "t_pkh": "0.3", "t_fs": "0.5"},
            ]
            with (delivery / "data/runs/gerrit_cole_v2/s4_events.csv").open(
                "w", newline="", encoding="utf-8"
            ) as output:
                writer = csv.DictWriter(output, fieldnames=event_fields)
                writer.writeheader()
                writer.writerows(event_rows)

            loaded = load_e1_records(delivery, split)

        self.assertEqual(len(loaded.records), 2)
        self.assertEqual(loaded.test_target_values_parsed, 0)
        self.assertAlmostEqual(loaded.records[0]["duration_sec"], 0.1)
        self.assertAlmostEqual(loaded.records[1]["duration_sec"], 0.2)
        self.assertEqual(loaded.records[0]["zone_id"], 0)
        self.assertEqual(loaded.records[1]["outside"], 1)
        self.assertNotIn("on_1b", loaded.context_features)
        self.assertIn("on_1b", loaded.missing_context_features)
        self.assertNotIn("pitch_type", loaded.context_features)
        self.assertNotIn("zone_source_raw", loaded.context_features)


if __name__ == "__main__":
    unittest.main()
