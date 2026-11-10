import unittest
import csv
import tempfile
from pathlib import Path

import numpy as np
import yaml

from e3_data import E3Data
from e6_pipeline import (
    _pair_winner, _qc_transform, fixed_candidate_fit_hash, load_validation_predictions, run_e6,
)
from prefix_data import ROLE_JOINTS


def _record(pitch, split, length, offset=0.0):
    times = np.arange(length, dtype=np.float64) * 0.033
    confidence = np.tile(np.linspace(0.55, 0.95, 12), (length, 1)).astype(np.float32)
    confidence[0, 1] = np.nan
    valid = np.ones((length, 12), dtype=bool)
    interpolated = np.zeros_like(valid)
    observed = valid.copy()
    observed[0, 1] = False
    confidence_observed = np.isfinite(confidence)
    return {
        "pitch_uid": pitch, "game_pk": f"g-{pitch}", "split": split,
        "geometry": np.full((length, 17), offset, dtype=np.float32),
        "keypoints_normalized_xy": np.full((length, 12, 2), offset, dtype=np.float32),
        "joint_names": ROLE_JOINTS,
        "joint_confidence": confidence, "joint_valid_mask": valid,
        "joint_interpolated_mask": interpolated, "joint_observed_mask": observed,
        "confidence_observed_mask": confidence_observed,
        "channel_names": tuple(f"g{index:02d}" for index in range(17)),
        "realtime_elapsed_seconds": times.copy(), "timestamps_sec": 500.0 + times,
        "delta_t_seconds": np.r_[0.0, np.diff(times)], "duration_sec": float(times[-1]),
        "zone_id": int(pitch[-1]) % 4, "outside": int(pitch[-1]) % 2,
    }


class E6PipelineTests(unittest.TestCase):
    def test_validation_loader_uses_fs_eligible_e1_cohort_and_keeps_e2(self):
        rows = [
            {"stage": "E1", "model_id": "B1", "input_code": "NONE", "cohort_id": "all_pitches",
             "target": "zone_id", "pitch_uid": "p1", "game_pk": "g1", "true_label": 1,
             "predicted_label": 0, "probabilities_available": "False"},
            {"stage": "E1", "model_id": "B1", "input_code": "NONE", "cohort_id": "fs_eligible",
             "target": "zone_id", "pitch_uid": "p1", "game_pk": "g1", "true_label": 1,
             "predicted_label": 1, "probabilities_available": "False"},
            {"stage": "E2", "model_id": "T01", "input_code": "C", "cohort_id": "fs_prefix_common",
             "target": "zone_id", "pitch_uid": "p1", "game_pk": "g1", "true_label": 1,
             "predicted_label": 1, "probabilities_available": "False"},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            reports = Path(temporary)
            path = reports / "predictions_validation.csv"
            fields = list(rows[0])
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            for filename in ("e3_predictions_validation.csv", "e4_predictions_validation.csv",
                             "e5_predictions_validation.csv"):
                (reports / filename).write_text("stage,model_id,input_code,target,pitch_uid,game_pk\n", encoding="utf-8")

            predictions = load_validation_predictions(reports)

        e1 = [row for row in predictions if row["stage"] == "E1"]
        e2 = [row for row in predictions if row["stage"] == "E2"]
        self.assertEqual(len(e1), 1)
        self.assertEqual(e1[0]["y_pred"], 1)
        self.assertEqual(len(e2), 1)

    def test_qc_and_padding_inputs_exclude_pose_time_and_preserve_masks(self):
        train = [_record("t1", "train", 3, 0.0), _record("t2", "train", 4, 9.0)]
        validation = [_record("v1", "validation", 2, 12345.0)]
        before = validation[0]["geometry"].copy()
        transformed, names, metadata = _qc_transform(train, validation, max_length=5)
        qc, qc_mask = transformed["QC_only"][1]
        padding, padding_mask = transformed["padding_only"][1]
        self.assertEqual(qc.shape, (1, 5, 61))
        self.assertEqual(padding.shape, (1, 5, 1))
        self.assertEqual(names["QC_only"][-1], "valid_frame_indicator")
        self.assertEqual(names["padding_only"], ["valid_frame_indicator"])
        np.testing.assert_array_equal(qc_mask[0], [True, True, False, False, False])
        np.testing.assert_array_equal(padding_mask, qc_mask)
        np.testing.assert_array_equal(qc[0, :2, -1], [1.0, 1.0])
        np.testing.assert_array_equal(qc[0, 2:], np.zeros((3, 61), dtype=np.float32))
        np.testing.assert_array_equal(padding[0, :, 0], [1, 1, 0, 0, 0])
        self.assertFalse(metadata["contains_pose_coordinates"])
        self.assertFalse(metadata["contains_geometry"])
        self.assertFalse(metadata["contains_time"])
        np.testing.assert_array_equal(validation[0]["geometry"], before)

    def test_pair_winner_freezes_both_members_of_same_model(self):
        candidate_rows = [
            {"stage": "E3", "model_id": "Q01", "input_code": "D", "target": "zone_id"},
            {"stage": "E3", "model_id": "Q01", "input_code": "D+", "target": "zone_id"},
            {"stage": "E3", "model_id": "Q02", "input_code": "D", "target": "zone_id"},
            {"stage": "E3", "model_id": "Q02", "input_code": "D+", "target": "zone_id"},
        ]
        metrics = {
            ("E3", "Q01", "D", "zone_id"): {"macro_f1": 0.1, "log_loss": 2.0},
            ("E3", "Q01", "D+", "zone_id"): {"macro_f1": 0.9, "log_loss": 1.0},
            ("E3", "Q02", "D", "zone_id"): {"macro_f1": 0.5, "log_loss": 1.5},
            ("E3", "Q02", "D+", "zone_id"): {"macro_f1": 0.7, "log_loss": 1.5},
        }
        left, right, winner = _pair_winner(
            candidate_rows, metrics, {}, target="zone_id", left_input="D", right_input="D+",
        )
        self.assertEqual(winner["model_id"], "Q02")
        self.assertEqual((left["model_id"], left["input_code"]), ("Q02", "D"))
        self.assertEqual((right["model_id"], right["input_code"]), ("Q02", "D+"))

    def test_synthetic_e6_end_to_end_writes_all_pairs_controls_seeds_and_freeze_candidates(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("PyTorch unavailable")
        torch.set_num_threads(1)
        records = []
        for index in range(6):
            records.append(_record(f"t{index}", "train", 5, index * 0.01))
        for index in range(4):
            records.append(_record(f"v{index}", "validation", 5, index * 0.02))
        data = E3Data(records=tuple(records), input_hashes=(), n_no_fs_excluded=0,
                      no_fs_excluded_by_split={"train": 0, "validation": 0}, test_target_values_parsed=0)
        target_labels = {"zone_id": 13, "outside": 2}

        def prediction_rows(stage, model, input_code, target, *, unavailable=False):
            rows = []
            n_classes = target_labels[target]
            for index, record in enumerate(records[6:]):
                truth = record[target]
                predicted = (truth + (index + len(model) + len(input_code)) % 2) % n_classes
                probabilities = np.full(n_classes, 0.2 / (n_classes - 1), dtype=float)
                probabilities[predicted] = 0.8
                row = {
                    "stage": stage, "model_id": model, "input_code": input_code, "target": target,
                    "cohort_id": "fs_eligible" if stage == "E1" else "fs_prefix_common",
                    "pitch_uid": record["pitch_uid"], "game_pk": record["game_pk"],
                    "y_true": truth, "y_pred": predicted,
                    "probabilities_available": "False" if unavailable else "True",
                }
                row.update({f"probability_{column}": float(probabilities[column]) if column < n_classes else ""
                            for column in range(13)})
                rows.append(row)
            return rows

        def dump(path, rows, include_probability_flag=True):
            fields = ["stage", "model_id", "input_code", "cohort_id", "target", "pitch_uid", "game_pk", "y_true", "y_pred"]
            if include_probability_flag:
                fields.append("probabilities_available")
            fields += [f"probability_{index}" for index in range(13)]
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)

        e1e2 = []
        for target in target_labels:
            e1e2 += prediction_rows("E1", "B1", "NONE", target)
            e1e2 += prediction_rows("E1", "B2", "C", target)
            for model, inputs in (("T01", ("C", "C+U", "S", "U", "U+T_geometry", "U+duration", "C+U+T_geometry")),
                                  *[(f"T{i:02d}", ("C+U+T_geometry",)) for i in range(2, 15)]):
                for input_code in inputs:
                    e1e2 += prediction_rows("E2", model, input_code, target)
        e3, e4, e5 = [], [], []
        for target in target_labels:
            for index in range(1, 11):
                model = f"Q{index:02d}"
                for input_code in ("D", "D+"):
                    e3 += prediction_rows("E3", model, input_code, target, unavailable=(model == "Q04"))
            for index in range(5, 9):
                model = f"Q{index:02d}"
                for input_code in ("D_matched", "R_time"):
                    e4 += prediction_rows("E4", model, input_code, target)
            for model in ("Q06", "Q07"):
                for input_code in ("R_no_time", "R_time", "K_no_time", "K_time"):
                    e5 += prediction_rows("E5", model, input_code, target)
            e5 += prediction_rows("E5", "Q11", "K_time", target)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reports = root / "reports"
            reports.mkdir()
            dump(reports / "predictions_validation.csv", e1e2)
            dump(reports / "e3_predictions_validation.csv", e3)
            dump(reports / "e4_predictions_validation.csv", e4, include_probability_flag=False)
            dump(reports / "e5_predictions_validation.csv", e5, include_probability_flag=False)
            for stage, prediction_rows_for_stage in (("e3", e3), ("e4", e4)):
                conditions = sorted({
                    (row["model_id"], row["input_code"], row["target"])
                    for row in prediction_rows_for_stage
                })
                rows = [{
                    "stage": stage.upper(), "model_id": model, "input_code": input_code,
                    "target": target, "split": "validation", "config_hash": "synthetic-run",
                    "fit_config_hash": "synthetic-fit",
                } for model, input_code, target in conditions]
                with (reports / f"{stage}_metrics.csv").open("w", newline="", encoding="utf-8") as output:
                    fields = ["stage", "model_id", "input_code", "target", "split", "config_hash", "fit_config_hash"]
                    writer = csv.DictWriter(output, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
            e5_metrics = []
            e5_losses = []
            for target in target_labels:
                for model in ("Q06", "Q07"):
                    for input_code in ("R_no_time", "R_time", "K_no_time", "K_time"):
                        e5_metrics.append({"stage": "E5", "model_id": model, "input_code": input_code,
                                           "target": target, "split": "validation", "config_hash": "synthetic-run",
                                           "fit_config_hash": "synthetic-fit"})
                        for epoch in range(1, 21):
                            e5_losses.append({"model_id": model, "input_code": input_code, "target": target,
                                              "seed": 42, "epoch": epoch, "train_loss": 1.0 / epoch})
                e5_metrics.append({"stage": "E5", "model_id": "Q11", "input_code": "K_time",
                                   "target": target, "split": "validation", "config_hash": "synthetic-run",
                                   "fit_config_hash": "synthetic-fit"})
            for filename, rows, fields in (
                ("e5_metrics.csv", e5_metrics, ["stage", "model_id", "input_code", "target", "split", "config_hash", "fit_config_hash"]),
                ("e5_training_loss.csv", e5_losses, ["model_id", "input_code", "target", "seed", "epoch", "train_loss"]),
            ):
                with (reports / filename).open("w", newline="", encoding="utf-8") as output:
                    writer = csv.DictWriter(output, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
            config = yaml.safe_load(Path("analysis/rq3_modeling/configs/default.yaml").read_text())["e6"]
            config["expected_common_validation_pitches"] = 4
            config["expected_common_validation_games"] = 4
            config["game_cluster_bootstrap"]["replicates"] = 100
            rules = yaml.safe_load(Path("analysis/rq3_modeling/configs/selection_rules.yaml").read_text())
            summary = run_e6(data, reports, selection_rules=rules, config=config, input_hashes={"synthetic": "yes"})
            self.assertEqual(summary["status"], "PASSED")
            self.assertEqual(summary["required_pair_groups"], 7)
            self.assertEqual(summary["paired_comparison_rows"], 40)
            self.assertEqual(summary["diagnostic_fit_count"], 4)
            self.assertEqual(summary["seed_stability_refits"], 4)
            self.assertEqual(summary["seed_stability_metric_rows"], 6)
            self.assertGreater(summary["e7_frozen_unique_conditions"], 0)
            self.assertEqual(summary["test_target_values_parsed"], 0)
            with (reports / "e6_e7_frozen_candidates.csv").open(encoding="utf-8", newline="") as stream:
                frozen = list(csv.DictReader(stream))
            for target in target_labels:
                target_rows = [row for row in frozen if row["target"] == target]
                roles = {role for row in target_rows for role in row["roles"].split(";")}
                self.assertIn("aligned_sequence_Dplus_track_winner", roles)
                self.assertIn("original_time_RK_track_winner", roles)
                target_frozen = {
                    (row["stage"], row["model_id"], row["input_code"], row["target"])
                    for row in target_rows
                }
                with (reports / "e6_candidate_rankings.csv").open(encoding="utf-8", newline="") as stream:
                    winners = [row for row in csv.DictReader(stream) if row["target"] == target and row["rank"] == "1"]
                self.assertTrue(all((row["stage"], row["model_id"], row["input_code"], target) in target_frozen
                                    for row in winners))
                with (reports / "e6_selected_matched_pairs.csv").open(encoding="utf-8", newline="") as stream:
                    pairs = [row for row in csv.DictReader(stream) if row["target"] == target]
                for pair in pairs:
                    codes = (pair["left_input"], pair["right_input"])
                    for code in codes:
                        self.assertIn((pair["stage"], pair["model_id"], code, target), target_frozen)
                for baseline in (("E1", "B1", "NONE", target), ("E1", "B2", "C", target)):
                    self.assertIn(baseline, target_frozen)
            self.assertTrue(all(row["fit_config_hash"] for row in frozen))
            for row in frozen:
                self.assertEqual(
                    row["fit_config_hash"],
                    fixed_candidate_fit_hash(row["stage"], row["model_id"], row["input_code"], row["target"]),
                )


if __name__ == "__main__":
    unittest.main()
