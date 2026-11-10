import csv
import hashlib
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from e1_data import E1Data
from e7_data import load_test_features_only, read_test_targets_after_predictions
import e7_data


class _TargetCellGuardRow:
    def __init__(self, values, forbidden_indexes):
        self.values = values
        self.forbidden_indexes = forbidden_indexes

    def __getitem__(self, index):
        if isinstance(index, int) and index in self.forbidden_indexes:
            raise AssertionError(f"target column at index {index} was accessed")
        if isinstance(index, slice) and self.forbidden_indexes.intersection(range(*index.indices(len(self.values)))):
            raise AssertionError(f"target columns in slice {index} were accessed")
        return self.values[index]


class _TargetCellGuardReader:
    def __init__(self, reader, header, forbidden_indexes):
        self.reader = reader
        self.header = header
        self.forbidden_indexes = forbidden_indexes
        self.header_pending = True
        self.line_num = reader.line_num

    def __iter__(self):
        return self

    def __next__(self):
        if self.header_pending:
            self.header_pending = False
            return self.header
        values = next(self.reader)
        self.line_num = self.reader.line_num
        return _TargetCellGuardRow(values, self.forbidden_indexes)


class E7TargetGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "data/labels").mkdir(parents=True)
        self.labels = self.root / "data/labels/labels_context.csv"
        with self.labels.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["pitch_uid", "video_id", "game_pk", "zone_source_raw", "zone_id", "field_status"])
            writer.writerow(["p1", "v1", "g1", "1", "0", "observed"])
            writer.writerow(["p2", "v2", "g2", "13", "11", "observed"])
        self.test_records = [
            {"pitch_uid": "p1", "video_id": "v1", "game_pk": "g1"},
            {"pitch_uid": "p2", "video_id": "v2", "game_pk": "g2"},
        ]
        self.predictions = self.root / "predictions.csv"
        self.marker = self.root / "test_access.lock"

    def tearDown(self):
        self.temp.cleanup()

    def _write_predictions(self, pitches):
        with self.predictions.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["stage", "model_id", "input_code", "target", "pitch_uid", "game_pk", "predicted_label"])
            writer.writeheader()
            for pitch, game in pitches:
                writer.writerow({"stage": "E1", "model_id": "B1", "input_code": "NONE", "target": "zone_id",
                                 "pitch_uid": pitch, "game_pk": game, "predicted_label": 0})
        return hashlib.sha256(self.predictions.read_bytes()).hexdigest()

    def test_targets_are_blocked_until_full_targetless_predictions_are_saved(self):
        digest = self._write_predictions([("p1", "g1")])
        with self.assertRaisesRegex(ValueError, "every fixed Test pitch"):
            read_test_targets_after_predictions(self.root, self.test_records, self.predictions, digest, self.marker)
        self.assertFalse(self.marker.exists())

    def test_prediction_hash_and_schema_are_verified_before_target_parse(self):
        digest = self._write_predictions([("p1", "g1"), ("p2", "g2")])
        with self.assertRaisesRegex(RuntimeError, "persisted and hash-verified"):
            read_test_targets_after_predictions(self.root, self.test_records, self.predictions, "bad", self.marker)
        self.assertFalse(self.marker.exists())
        targets, audit = read_test_targets_after_predictions(self.root, self.test_records, self.predictions, digest, self.marker)
        self.assertEqual(targets["p1"], {"zone_id": 0, "outside": 0})
        self.assertEqual(targets["p2"], {"zone_id": 11, "outside": 1})
        self.assertEqual(audit["test_target_values_parsed"], 2)
        self.assertTrue(self.marker.exists())

    def test_prediction_artifact_cannot_contain_test_truth(self):
        self._write_predictions([("p1", "g1"), ("p2", "g2")])
        text = self.predictions.read_text().replace("predicted_label", "y_true")
        self.predictions.write_text(text)
        digest = hashlib.sha256(self.predictions.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "contains Test target"):
            read_test_targets_after_predictions(self.root, self.test_records, self.predictions, digest, self.marker)
        self.assertFalse(self.marker.exists())


class E7FeatureSchemaTests(unittest.TestCase):
    observed_context = (
        "balls", "strikes", "outs_when_up", "inning", "stand", "p_throws", "inning_topbot",
    )
    unavailable_context = (
        "on_1b", "on_2b", "on_3b", "home_score", "away_score", "bat_score", "fld_score",
    )

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.delivery = self.root / "delivery"
        self.split = self.root / "split"
        (self.delivery / "data/labels").mkdir(parents=True)
        (self.delivery / "data/runs/gerrit_cole_v2").mkdir(parents=True)
        self.split.mkdir(parents=True)
        for filename, split, pitch, video, game in (
            ("train_manifest_v1.csv", "train", "train-p1", "train-v1", "train-game"),
            ("validation_manifest_v1.csv", "validation", "valid-p1", "valid-v1", "valid-game"),
        ):
            with (self.split / filename).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    "split", "pitch_uid", "video_id", "game_pk", "zone_source_raw", "zone_id",
                ])
                writer.writeheader()
                writer.writerow({"split": split, "pitch_uid": pitch, "video_id": video,
                                 "game_pk": game, "zone_source_raw": 1, "zone_id": 0})

        test_fields = ["split", "pitch_uid", "video_id", "game_pk"]
        with (self.split / "test_manifest_v1.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=test_fields)
            writer.writeheader()
            for index in range(333):
                writer.writerow({"split": "test", "pitch_uid": f"test-p{index:03}",
                                 "video_id": f"test-v{index:03}", "game_pk": f"test-game-{index % 13}"})

        self.labels = self.delivery / "data/labels/labels_context.csv"
        target_fields = ["zone_source_raw", "zone_id", "outside", "field_status"]
        label_fields = ["pitch_uid", "video_id", "game_pk", *target_fields, *self.observed_context]
        with self.labels.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=label_fields)
            writer.writeheader()
            for index in range(333):
                writer.writerow({
                    "pitch_uid": f"test-p{index:03}", "video_id": f"test-v{index:03}",
                    "game_pk": f"test-game-{index % 13}", "zone_source_raw": "DO_NOT_PARSE",
                    "zone_id": "DO_NOT_PARSE", "outside": "DO_NOT_PARSE", "field_status": "DO_NOT_PARSE",
                    "balls": "1", "strikes": "2", "outs_when_up": "1", "inning": "7",
                    "stand": "R", "p_throws": "L", "inning_topbot": "Top",
                })

        event_path = self.delivery / "data/runs/gerrit_cole_v2/s4_events.csv"
        with event_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["pitch_uid", "video_id", "pkh_idx", "fs_idx", "t_pkh", "t_fs"])
            writer.writeheader()
            for index in range(333):
                writer.writerow({"pitch_uid": f"test-p{index:03}", "video_id": f"test-v{index:03}",
                                 "pkh_idx": 0, "fs_idx": 1, "t_pkh": 0, "t_fs": 0.1})

        self.train_validation = E1Data(
            records=(
                {"split": "train", "pitch_uid": "train-p1", "video_id": "train-v1", "game_pk": "train-game",
                 "zone_id": 0, "outside": 0},
                {"split": "validation", "pitch_uid": "valid-p1", "video_id": "valid-v1", "game_pk": "valid-game",
                 "zone_id": 0, "outside": 0},
            ),
            context_features=self.observed_context,
            missing_context_features=self.unavailable_context,
            event_rows_found=2, duration_rows=2, test_target_values_parsed=0,
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_test_feature_loader_uses_observed_e1_schema_and_never_indexes_target_cells(self):
        original_reader = csv.reader

        def guarded_reader(stream, *args, **kwargs):
            reader = original_reader(stream, *args, **kwargs)
            is_labels = Path(stream.name).name == "labels_context.csv"
            if not is_labels:
                return reader
            header = next(reader)
            forbidden = {header.index(name) for name in ("zone_source_raw", "zone_id", "outside", "field_status")}
            return _TargetCellGuardReader(reader, header, forbidden)

        with patch.object(e7_data.csv, "reader", guarded_reader):
            combined, audit = load_test_features_only(self.delivery, self.split, self.train_validation)

        test_records = [row for row in combined.records if row["split"] == "test"]
        self.assertEqual(len(test_records), 333)
        self.assertEqual(audit["test_games"], 13)
        self.assertEqual(audit["test_context_fields"], list(self.observed_context))
        self.assertEqual(audit["test_context_missing_fields"], list(self.unavailable_context))
        self.assertEqual(set(test_records[0]["context"]), set(self.observed_context))
        self.assertEqual(test_records[0]["numeric_context"], {
            "balls": "1", "strikes": "2", "outs_when_up": "1", "inning": "7",
        })
        self.assertEqual(combined.test_target_values_parsed, 0)
        self.assertEqual(audit["test_targets_parsed"], 0)
        self.assertFalse(audit["target_columns_accessed"])

    def test_missing_an_e1_observed_context_column_fails_before_data_rows(self):
        self.labels.write_text(
            "pitch_uid,video_id,game_pk,zone_source_raw,zone_id,field_status,balls,strikes,outs_when_up,inning,stand,p_throws\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "observed Train/Validation context fields"):
            load_test_features_only(self.delivery, self.split, self.train_validation)

if __name__ == "__main__":
    unittest.main()
