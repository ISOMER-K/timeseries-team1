import unittest
import tempfile
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from e7_pipeline import (
    e7_include_time_channel,
    resolve_frozen_matched_pairs,
    validate_e7_refit_scope,
    validate_frozen_prediction_conditions,
)
from e7_gate import (
    require_cm_branch, reserve_once, resolve_report_artifact, validate_code_hash_file_set,
    validate_b2_context_contract_amendment, validate_pre_target_abort_resume,
    validate_code_hash_refresh_b2_chain, validate_frozen_selection_coverage,
    validate_pre_target_fit_abort_resume, validate_pre_target_dependency_abort_resume,
    required_frozen_dependency_modules, probe_frozen_model_dependencies,
)
import e7_pipeline
from e6_pipeline import (
    fixed_validation_fit_contract,
    fixed_candidate_fit_hash,
    fixed_validation_fit_hash,
    validate_e1_e2_refit_settings,
    validate_frozen_candidate_refit_settings,
)
from prefix_data import ROLE_JOINTS
from e7_gate import reserve_once


class E7PipelineGateTests(unittest.TestCase):
    def test_synthetic_e7_full_pipeline_refits_exact_frozen_conditions_before_targets(self):
        def records(prefix, count, split, game_prefix, game_count):
            return [
                {"pitch_uid": f"{prefix}-{index:04d}", "game_pk": f"{game_prefix}-{index % game_count}",
                 "split": split}
                for index in range(count)
            ]

        tv_e1 = records("tv", 1289, "train", "tv-game", 53)
        test_e1 = records("test", 333, "test", "test-game", 13)
        e1_train_validation = SimpleNamespace(records=tuple(tv_e1))
        b2_contract = fixed_validation_fit_contract("E1", "B2", "C", "zone_id")
        e1_all = SimpleNamespace(records=tuple(tv_e1 + test_e1),
                                 context_features=tuple(b2_contract["available_context_features"]))
        tv_e2 = [dict(row, split="train" if index < 1040 else "validation")
                 for index, row in enumerate(tv_e1)]
        test_e2 = [dict(row) for row in test_e1[:321]]
        sequence_tv = [dict(row, split="validation") for row in tv_e1[:1223]]
        sequence_test = [dict(row) for row in test_e1[:321]]
        e2_data = SimpleNamespace(records=tuple(tv_e2 + test_e2))

        frozen = []
        for target in ("zone_id", "outside"):
            frozen.extend([
                {"stage": "E1", "model_id": "B1", "input_code": "NONE", "target": target,
                 "fit_config_hash": fixed_validation_fit_hash("E1", "B1", "NONE", target)},
                {"stage": "E1", "model_id": "B2", "input_code": "C", "target": target,
                 "fit_config_hash": fixed_validation_fit_hash("E1", "B2", "C", target)},
                {"stage": "E2", "model_id": "T05", "input_code": "C+U+T_geometry", "target": target,
                 "fit_config_hash": fixed_validation_fit_hash("E2", "T05", "C+U+T_geometry", target)},
                *[
                    {"stage": stage, "model_id": model, "input_code": input_code, "target": target,
                     "fit_config_hash": fixed_candidate_fit_hash(stage, model, input_code, target)}
                    for stage, models, inputs in (
                        ("E3", tuple(f"Q{i:02d}" for i in range(1, 11)), ("D", "D+")),
                        ("E4", tuple(f"Q{i:02d}" for i in range(5, 9)), ("D_matched", "R_time")),
                        ("E5", ("Q06", "Q07"), ("R_time", "K_time")),
                        ("E5", ("Q11",), ("K_time",)),
                    )
                    for model in models for input_code in inputs
                ],
            ])
        matched_pair_winners = [
            {"comparison_id": "P05", "stage": "E3", "model_id": "Q06", "target": "zone_id",
             "left_input": "D", "right_input": "D+"},
            {"comparison_id": "P06", "stage": "E4", "model_id": "Q06", "target": "zone_id",
             "left_input": "D_matched", "right_input": "R_time"},
            {"comparison_id": "P07", "stage": "E5", "model_id": "Q07", "target": "zone_id",
             "left_input": "R_time", "right_input": "K_time"},
            {"comparison_id": "P05", "stage": "E3", "model_id": "Q08", "target": "outside",
             "left_input": "D", "right_input": "D+"},
            {"comparison_id": "P06", "stage": "E4", "model_id": "Q08", "target": "outside",
             "left_input": "D_matched", "right_input": "R_time"},
            {"comparison_id": "P07", "stage": "E5", "model_id": "Q06", "target": "outside",
             "left_input": "R_time", "right_input": "K_time"},
        ]

        def predictions(test_rows, target, labels):
            n_classes = len(labels)
            predicted = np.asarray([index % n_classes for index in range(len(test_rows))], dtype=np.int64)
            probabilities = np.full((len(test_rows), n_classes), 1.0 / n_classes, dtype=np.float64)
            return predicted, probabilities

        def baseline(candidate, train, test, target, labels, _context):
            pred, probs = predictions(test, target, labels)
            if candidate["model_id"] == "B1":
                settings = {"model_id": "B1", "input_code": "NONE", "algorithm": "empirical_class_frequency_prior",
                            "class_labels": list(labels), "prior_fit_scope": "combined Train+Validation labels",
                            "training_count": len(train)}
            else:
                from e1_pipeline import LOGISTIC_CONFIG
                contract = fixed_validation_fit_contract("E1", "B2", "C", target)
                settings = {"model_id": "B2", "input_code": "C", "algorithm": "numpy_batch_multinomial_logistic",
                            "class_labels": list(labels), **LOGISTIC_CONFIG,
                            "encoder_fit_scope": "combined Train+Validation only", "training_count": len(train),
                            "numeric_features": contract["numeric_features"],
                            "categorical_features": contract["categorical_features"],
                            "encoder_contract": "Train-only category levels and numeric median/IQR scaling"}
            return (pred, probs), settings

        def tabular(candidate, train, _test, target, labels, _context):
            from e2_pipeline import _model_spec
            _estimator, _available, model_config = _model_spec(candidate["model_id"], len(labels))
            pred, probs = predictions(test_e2, target, labels)
            settings = {"model_id": candidate["model_id"], "input_code": candidate["input_code"],
                        "seed": 42, "estimator": model_config, "fit_scope": "combined Train+Validation only",
                        "class_labels": list(labels),
                        "preprocessing": {"fit_scope": "Train split only",
                                          "context_encoder_fit_scope": "Train split only",
                                          "input_code": candidate["input_code"]},
                        "train_count": len(train), "test_count": len(test_e2)}
            return (pred, probs), settings

        def sequence_fit(candidate, _train, test, target, labels, _cache):
            pred, probs = predictions(test, target, labels)
            stage, model, input_code = candidate["stage"], candidate["model_id"], candidate["input_code"]
            contract = e7_pipeline.fixed_candidate_fit_contract(stage, model, input_code, target)
            settings = {"stage": stage, "model_id": model, "input_code": input_code, "target": target, "seed": 42}
            if stage == "E3":
                settings.update({
                    "input_channels": contract["input_channels"],
                    "template_fit_scope": {
                        "split": "train", "template_length": 32, "dba_iterations": 2,
                        "medoid_candidate_count": 64, "window_fraction": 0.2,
                        "evaluation_values_used": False,
                    },
                    "template_contract": {
                        "length": 32, "medoid_candidate_count": 64, "dba_iterations": 2,
                        "geometry_path_window_fraction": 0.2,
                    },
                    "preprocessor_fit_scope": {"split": "train", "representation": input_code,
                                               "evaluation_values_used": False},
                    "internal_validation_split": False, "num_threads": 1, "device": "cpu",
                })
                if model == "Q01":
                    settings.update({
                        "k": contract["model_config"]["k"], "distance_backend": contract["distance_backend"],
                        "distance_matrix_shape": [1223, 321], "distance_matrix_fit_scope": "Train rows by Test columns",
                        "training_count": 1223, "evaluation_count": 321,
                    })
                elif model == "Q02":
                    config = contract["model_config"]
                    settings.update({
                        "pca_components": config["pca_components"], "pca_fit_scope": "Train only",
                        "logistic_C": config["logistic_C"], "logistic_solver": config["logistic_solver"],
                        "logistic_max_iter": config["logistic_max_iter"],
                        "logistic_class_weight": config["logistic_class_weight"],
                        "random_state": 42, "validation_used_for_fit": False,
                    })
                elif model == "Q03":
                    settings.update({
                        "estimator": "fixed probability-capable RandomForest; no internal CV",
                        "shapelet_config": contract["model_config"],
                    })
                elif model == "Q04":
                    settings.update({
                        "estimator": "fixed RidgeClassifier(alpha=1.0); probability/log loss unavailable",
                        "minirocket_config": contract["model_config"],
                    })
                    probs = None
                else:
                    torch_config = contract["model_config"]
                    settings.update({
                        "epochs": torch_config["fixed_epochs"], "batch_size": torch_config["batch_size"],
                        "hidden_channels": torch_config["hidden_channels"],
                        "optimizer": f"Adam(lr={torch_config['learning_rate']})",
                        "class_weights": "inverse-frequency from Train labels only",
                        "early_stopping": False, "validation_used_for_fit": False,
                        "frame_masked_forward": True, "model_parameter_count": 123,
                        "architecture_id": model, "architecture_contract": torch_config["architecture"],
                    })
                return (pred, probs), settings, test
            joint_names = ROLE_JOINTS
            if stage == "E4":
                geometry_names = tuple(f"g{i:02d}" for i in range(17))
                time_names = ("elapsed_seconds", "delta_t_seconds") if input_code == "R_time" else ()
                feature_names = (
                    *geometry_names, *time_names,
                    *(f"valid:{joint}" for joint in joint_names),
                    *(f"interpolated:{joint}" for joint in joint_names),
                    *(f"geometry_observed:{name}" for name in geometry_names), "padding_mask",
                )
                representation = "D" if input_code == "D_matched" else "R"
                time_features = input_code == "R_time"
                scope = {"split": "train", "evaluation_values_used": False}
                template_scope = settings["template_fit_scope"] = {
                    "split": "train", "template_length": 32, "dba_iterations": 2,
                    "medoid_candidate_count": 64, "window_fraction": 0.2,
                    "evaluation_values_used": False,
                } if input_code == "D_matched" else None
                settings.update({
                    "input_channels": contract["input_channels"], "input_feature_names": list(feature_names),
                    "geometry_channel_names": list(geometry_names), "joint_names": list(joint_names),
                    "preprocessor_fit_scope": scope, "template_fit_scope": template_scope,
                    "template_contract": ({
                        "length": 32, "medoid_candidate_count": 64, "dba_iterations": 2,
                        "geometry_path_window_fraction": 0.2,
                    } if input_code == "D_matched" else None),
                    "representation": representation, "time_features_included": time_features,
                    "max_sequence_length": 32, "internal_validation_split": False,
                    "device": "cpu", "num_threads": 1,
                    "architecture_id": model, "architecture_contract": contract["architecture"],
                    "model_fit": {
                        "seed": 42, "epochs": 20, "batch_size": 64, "learning_rate": 0.001,
                        "hidden_channels": 16, "optimizer": "Adam(lr=0.001)",
                        "class_weights": "inverse-frequency from Train labels only",
                        "validation_used_for_fit": False, "early_stopping": False,
                        "model_parameter_count": 456,
                    },
                })
            else:
                representation = "R" if input_code.startswith("R_") else "K"
                include_time = input_code in {"R_time", "K_time"}
                pose_names = (
                    tuple(f"{joint}:{axis}" for joint in joint_names for axis in ("x", "y"))
                    if representation == "K" else tuple(f"g{i:02d}" for i in range(17))
                )
                time_names = ("elapsed_seconds", "delta_t_seconds") if include_time else ()
                feature_names = (
                    *pose_names, *time_names,
                    *(f"confidence:{joint}" for joint in joint_names),
                    *(f"valid:{joint}" for joint in joint_names),
                    *(f"interpolated:{joint}" for joint in joint_names),
                    *(f"observed:{joint}" for joint in joint_names),
                    *(f"confidence_observed:{joint}" for joint in joint_names), "padding_mask",
                )
                settings.update({
                    "input_channels": contract["input_channels"], "input_feature_names": list(feature_names),
                    "geometry_channel_names": list(f"g{i:02d}" for i in range(17)),
                    "joint_names": list(joint_names),
                    "preprocessor_fit_scope": {"split": "train", "evaluation_values_used": False},
                    "representation": representation, "time_features_included": include_time,
                    "max_sequence_length": 32, "internal_validation_split": False,
                    "device": "cpu", "num_threads": 1,
                    "architecture_id": model, "architecture_contract": contract["architecture"],
                })
            if model == "Q11":
                settings["model_fit"] = {
                    "seed": 42, "epochs": 20, "batch_size": 64, "learning_rate": 0.001,
                    "hidden_channels": 16, "optimizer": "Adam",
                    "class_weights": "inverse-frequency from Train labels only",
                    "validation_used_for_fit": False, "early_stopping": False,
                    "model_parameter_count": 999,
                    "graph_node_order": contract["graph_contract"]["node_order"],
                    "graph_edges": contract["graph_contract"]["edges"],
                    "self_loops": True, "symmetric_adjacency": True,
                    "masked_invalid_nodes_and_padded_frames": True,
                }
            else:
                budget = contract.get("fixed_fit_budget", contract)
                settings["model_fit"] = {
                    "seed": 42, "epochs": budget.get("epochs", contract.get("epochs")),
                    "batch_size": budget.get("batch_size", contract.get("batch_size")),
                    "learning_rate": budget.get("learning_rate", contract.get("learning_rate")),
                    "hidden_channels": budget.get("hidden_channels", contract.get("hidden_channels")),
                    "optimizer": f"Adam(lr={budget.get('learning_rate', contract.get('learning_rate'))})",
                    "class_weights": "inverse-frequency from Train labels only",
                    "validation_used_for_fit": False, "early_stopping": False,
                    "model_parameter_count": 789,
                }
            return (pred, probs), settings

        def open_synthetic_targets(_delivery, test_records, predictions_path, prediction_hash, marker):
            self.assertTrue(predictions_path.is_file())
            self.assertEqual(hashlib.sha256(predictions_path.read_bytes()).hexdigest(), prediction_hash)
            with predictions_path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
                self.assertNotIn("y_true", reader.fieldnames)
            self.assertEqual(len(rows), sum(333 if row["stage"] == "E1" else 321 for row in frozen))
            reserve_once(marker, {"synthetic_test_targets": True})
            targets = {
                row["pitch_uid"]: {"zone_id": index % 13, "outside": index % 2}
                for index, row in enumerate(test_records)
            }
            return targets, {"test_target_values_parsed": len(targets)}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reports, outputs = root / "reports", root / "outputs"
            reports.mkdir()
            result = None
            with patch.object(e7_pipeline, "load_e2_records", return_value=e2_data), \
                 patch.object(e7_pipeline, "build_e7_sequence_records", return_value=(sequence_tv + sequence_test, [])), \
                 patch.object(e7_pipeline, "_fit_baseline", side_effect=baseline), \
                 patch.object(e7_pipeline, "_fit_tabular", side_effect=tabular), \
                 patch.object(e7_pipeline, "_fit_dtw", side_effect=sequence_fit), \
                 patch.object(e7_pipeline, "_fit_realtime", side_effect=sequence_fit), \
                 patch.object(e7_pipeline, "read_test_targets_after_predictions", side_effect=open_synthetic_targets):
                result = e7_pipeline.run_e7_once(
                    delivery_root=root, split_directory=root, reports=reports, output_directory=outputs,
                    e1_train_validation=e1_train_validation, e1_all=e1_all,
                    e7_input_audit={"synthetic": True}, frozen_candidates=frozen,
                    matched_pair_winners=matched_pair_winners,
                    test_access_marker=outputs / "e7_test_access.lock",
                    bootstrap_replicates=100, bootstrap_seed=42,
                )

        self.assertEqual(result["status"], "PASSED")
        self.assertTrue(result["frozen_prediction_conditions_match"])
        self.assertEqual(result["prediction_condition_count"], len(frozen))
        self.assertEqual(result["paired_test_comparisons"], 6)
        self.assertEqual(result["test_predictions"], sum(333 if row["stage"] == "E1" else 321 for row in frozen))
        self.assertTrue(result["fixed_fit_hashes_match_all_stages"])

    def test_e7_pair_assembler_uses_frozen_winner_when_other_dplus_precedes_it(self):
        frozen = [
            {"stage": "E3", "model_id": "Q04", "input_code": "D+", "target": "zone_id"},
            {"stage": "E3", "model_id": "Q06", "input_code": "D", "target": "zone_id"},
            {"stage": "E3", "model_id": "Q06", "input_code": "D+", "target": "zone_id"},
            {"stage": "E3", "model_id": "Q08", "input_code": "D", "target": "outside"},
            {"stage": "E3", "model_id": "Q08", "input_code": "D+", "target": "outside"},
            {"stage": "E4", "model_id": "Q06", "input_code": "D_matched", "target": "zone_id"},
            {"stage": "E4", "model_id": "Q06", "input_code": "R_time", "target": "zone_id"},
            {"stage": "E4", "model_id": "Q08", "input_code": "D_matched", "target": "outside"},
            {"stage": "E4", "model_id": "Q08", "input_code": "R_time", "target": "outside"},
            {"stage": "E5", "model_id": "Q07", "input_code": "R_time", "target": "zone_id"},
            {"stage": "E5", "model_id": "Q07", "input_code": "K_time", "target": "zone_id"},
            {"stage": "E5", "model_id": "Q06", "input_code": "R_time", "target": "outside"},
            {"stage": "E5", "model_id": "Q06", "input_code": "K_time", "target": "outside"},
        ]
        winners = [
            {"comparison_id": "P05", "stage": "E3", "model_id": "Q06", "target": "zone_id",
             "left_input": "D", "right_input": "D+"},
            {"comparison_id": "P06", "stage": "E4", "model_id": "Q06", "target": "zone_id",
             "left_input": "D_matched", "right_input": "R_time"},
            {"comparison_id": "P07", "stage": "E5", "model_id": "Q07", "target": "zone_id",
             "left_input": "R_time", "right_input": "K_time"},
            {"comparison_id": "P05", "stage": "E3", "model_id": "Q08", "target": "outside",
             "left_input": "D", "right_input": "D+"},
            {"comparison_id": "P06", "stage": "E4", "model_id": "Q08", "target": "outside",
             "left_input": "D_matched", "right_input": "R_time"},
            {"comparison_id": "P07", "stage": "E5", "model_id": "Q06", "target": "outside",
             "left_input": "R_time", "right_input": "K_time"},
        ]
        pairs = resolve_frozen_matched_pairs(frozen, winners)
        p05_zone = next(row for row in pairs if row["comparison_id"] == "P05" and row["target"] == "zone_id")
        self.assertEqual(p05_zone["model_id"], "Q06")
        self.assertEqual(p05_zone["left_candidate"]["input_code"], "D")
        self.assertEqual(p05_zone["left_candidate"]["model_id"], "Q06")
        self.assertEqual(p05_zone["right_candidate"]["model_id"], "Q06")

    def test_time_ablation_does_not_treat_no_time_codes_as_timed(self):
        self.assertFalse(e7_include_time_channel("R_no_time"))
        self.assertFalse(e7_include_time_channel("K_no_time"))
        self.assertTrue(e7_include_time_channel("R_time"))
        self.assertTrue(e7_include_time_channel("K_time"))
        with self.assertRaisesRegex(ValueError, "unsupported"):
            e7_include_time_channel("unknown")

    def test_refit_scope_rejects_pitch_and_game_overlap(self):
        train = [{"pitch_uid": "p1", "game_pk": "g1", "split": "train"}]
        valid_test = [{"pitch_uid": "p2", "game_pk": "g2", "split": "test"}]
        validate_e7_refit_scope(train, valid_test)
        with self.assertRaisesRegex(ValueError, "pitch IDs overlap"):
            validate_e7_refit_scope(train, [{"pitch_uid": "p1", "game_pk": "g2", "split": "test"}])
        with self.assertRaisesRegex(ValueError, "game IDs overlap"):
            validate_e7_refit_scope(train, [{"pitch_uid": "p2", "game_pk": "g1", "split": "test"}])
        with self.assertRaisesRegex(ValueError, "must remain Test"):
            validate_e7_refit_scope(train, [{"pitch_uid": "p2", "game_pk": "g2", "split": "validation"}])

    def test_e7_prediction_conditions_must_equal_frozen_table(self):
        frozen = [
            {"stage": "E3", "model_id": "Q01", "input_code": "D", "target": "outside"},
            {"stage": "E4", "model_id": "Q06", "input_code": "R_time", "target": "zone_id"},
        ]
        exact = {("E3", "Q01", "D", "outside"), ("E4", "Q06", "R_time", "zone_id")}
        validate_frozen_prediction_conditions(frozen, exact)
        with self.assertRaisesRegex(ValueError, "exactly"):
            validate_frozen_prediction_conditions(frozen, exact | {("E3", "Q01", "D+", "outside")})
        with self.assertRaisesRegex(ValueError, "exactly"):
            validate_frozen_prediction_conditions(frozen, exact - {("E3", "Q01", "D", "outside")})

    def test_selection_lock_requires_exact_code_hash_set_and_current_cm_branch(self):
        required = {"src/e6_pipeline.py", "scripts/run_e6_validation.py", "src/e7_pipeline.py"}
        validate_code_hash_file_set(required, required)
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_code_hash_file_set({"src/e7_pipeline.py"}, required)
        with self.assertRaisesRegex(ValueError, "extra"):
            validate_code_hash_file_set(required | {"unknown.py"}, required)
        require_cm_branch("cm")
        with self.assertRaisesRegex(ValueError, "cm branch"):
            require_cm_branch("main")

    def test_report_artifact_paths_accept_repo_relative_reports_prefix_safely(self):
        reports = Path("/tmp/rq3/reports")
        expected = reports / "frozen.csv"
        self.assertEqual(resolve_report_artifact(reports, "frozen.csv"), expected)
        self.assertEqual(resolve_report_artifact(reports, "reports/frozen.csv"), expected)
        with self.assertRaisesRegex(ValueError, "relative"):
            resolve_report_artifact(reports, "../outside.csv")

    def test_pre_target_abort_resume_requires_exact_amendment_lock_and_zero_outputs(self):
        source_lock = {
            "lock_sha256": "source-lock", "frozen_candidates_sha256": "frozen",
            "frozen_conditions": [{"fit_config_hash": "fixed"}],
            "candidate_track_winners": [], "matched_pair_winners": [],
            "validation_input_sha256": {"predictions.csv": "input"},
            "selection_rules_sha256": "rules", "default_config_sha256": "config",
        }
        amendment = {
            "amendment_kind": "E7_PRETARGET_SCHEMA_ABORT", "attempt": 1,
            "failure_stage": "load_test_features_only.header_validation",
            "test_labels_data_rows_iterated": 0, "labels_header_checked": True,
            "target_columns_accessed": False, "target_access_marker_created": False,
            "test_access_marker_exists": False, "test_prediction_file_exists": False,
            "metrics_file_exists": False, "authorization_file_exists": False, "summary_file_exists": False,
            "source_reviewed_lock_sha256": "source-lock",
            "counts": {"attempts": 1, "test_labels_data_rows_iterated": 0,
                       "test_context_rows_loaded": 0, "test_context_cells_parsed": 0,
                       "test_target_cells_parsed": 0, "test_target_values_parsed": 0,
                       "test_event_rows_loaded": 0, "pose_arrays_opened": 0,
                       "candidate_fits": 0, "candidate_predictions": 0,
                       "pair_predictions": 0, "candidate_metrics": 0, "pair_metrics": 0},
        }
        original_reservation = {
            "reservation_status": "RESERVED_FAIL_CLOSED",
            "reviewed_selection_lock_sha256": "source-lock", "test_features_or_targets_opened": False,
        }
        current_lock = dict(source_lock, e7_pre_target_abort_source_lock_sha256="source-lock")
        arguments = {
            "amendment_sha256": "amendment", "locked_amendment_sha256": "amendment",
            "reservation_sha256": "reservation", "recorded_reservation_sha256": "reservation",
            "forbidden_artifacts": (),
        }
        validate_pre_target_abort_resume(amendment, original_reservation, source_lock, current_lock, **arguments)
        with self.assertRaisesRegex(ValueError, "amendment does not match"):
            validate_pre_target_abort_resume(amendment, original_reservation, source_lock, current_lock,
                                             **(arguments | {"amendment_sha256": "tampered"}))
        with self.assertRaisesRegex(ValueError, "reservation hash"):
            validate_pre_target_abort_resume(amendment, original_reservation, source_lock, current_lock,
                                             **(arguments | {"reservation_sha256": "tampered"}))
        with self.assertRaisesRegex(ValueError, "output/access artifacts"):
            validate_pre_target_abort_resume(amendment, original_reservation, source_lock, current_lock,
                                             **(arguments | {"forbidden_artifacts": ("e7_test_predictions.csv",)}))

    def test_pre_target_fit_abort_resume_requires_exact_two_abort_evidence_and_no_outputs(self):
        cohorts = [
            {"input": "E1 allowlisted context", "source_files": ["data/labels/labels_context.csv"],
             "pitch_count": 333, "game_count": 13,
             "feature_fields": ["balls", "strikes", "outs_when_up", "inning", "stand", "p_throws", "inning_topbot"],
             "targets_read": False},
            {"input": "E2 detected-FS scalar representation rebuilt from prefix data",
             "source_files": ["data/runs/gerrit_cole_v2/s4_events.csv",
                              "data/runs/gerrit_cole_v2/clean/<video_id>.npz"],
             "pitch_count": 321, "game_count": 13, "targets_read": False},
            {"input": "E3/E4/E5 detected-FS geometry and realtime prefix representations",
             "source_files": ["data/runs/gerrit_cole_v2/s4_events.csv",
                              "data/runs/gerrit_cole_v2/clean/<video_id>.npz"],
             "pitch_count": 321, "game_count": 13, "targets_read": False},
        ]
        conditions = [
            {"stage": "E1", "model_id": "B1", "input_code": "NONE", "target": "zone_id"},
            {"stage": "E1", "model_id": "B2", "input_code": "C", "target": "zone_id"},
            {"stage": "E2", "model_id": "T05", "input_code": "C+U+T_geometry", "target": "zone_id"},
            {"stage": "E3", "model_id": "Q04", "input_code": "D+", "target": "zone_id"},
            {"stage": "E4", "model_id": "Q08", "input_code": "R_time", "target": "zone_id"},
        ]
        counts = {
            "test_target_rows_iterated": 0, "test_target_cells_parsed": 0, "test_target_values_read": 0,
            "persisted_test_predictions": 0, "persisted_test_refit_log_rows": 0,
            "persisted_test_metric_rows": 0, "persisted_test_paired_metric_rows": 0,
            "target_access_markers": 0, "persisted_test_input_audit_rows": 0,
            "persisted_test_summaries": 0, "in_memory_targetless_conditions": 5,
        }
        stable = {
            "frozen_candidates_sha256": "frozen-csv", "frozen_conditions": conditions,
            "candidate_track_winners": [{"model_id": "winner"}], "matched_pair_winners": [{"model_id": "paired"}],
            "validation_input_sha256": {"predictions.csv": "input"},
            "selection_rules_sha256": "rules", "default_config_sha256": "config",
            "e7_pre_target_abort_amendment_sha256": "header-abort",
        }
        attempt_lock = dict(stable, lock_sha256="attempt-lock", e7_authorized=False)
        current_lock = dict(
            stable, lock_sha256="current-lock", e7_authorized=False,
            lock_status="FROZEN_PENDING_INDEPENDENT_REVIEW",
            e7_pre_target_fit_abort_amendment_sha256="fit-abort",
            e7_pre_target_fit_abort_source_lock_sha256="attempt-lock",
            e7_pre_target_fit_abort_source_lock_file_sha256="attempt-lock-file",
            e7_pre_target_fit_abort_source_lock_path="reports/attempt-lock.json",
        )
        original_reservation = {
            "reservation_status": "RESERVED_FAIL_CLOSED",
            "reviewed_selection_lock_sha256": "initial-lock",
            "test_features_or_targets_opened": False,
        }
        retry_reservation = {
            "reservation_status": "RESERVED_SINGLE_AMENDED_RETRY", "attempt": 2,
            "reviewed_selection_lock_sha256": "attempt-lock", "test_features_or_targets_opened": False,
            "original_reservation_sha256": "original-reservation", "pre_target_abort_amendment_sha256": "header-abort",
            "reviewer_note": "review-note",
        }
        authorization = {"reviewed_lock_sha256": "attempt-lock", "test_targets_read": False,
                         "reviewer_note": "review-note", "stage": "E7",
                         "test_predictions_before_target_access": 0}
        amendment = {
            "amendment_kind": "E7_PRETARGET_FIT_CONTRACT_ABORT", "attempt": 2,
            "attempt_lock_sha256": "attempt-lock",
            "source_selection_lock_sha256": "attempt-lock", "source_selection_lock_file_sha256": "attempt-lock-file",
            "source_selection_lock_path": "reports/attempt-lock.json",
            "initial_reviewed_lock_sha256": "initial-lock", "pre_target_abort_amendment_sha256": "header-abort",
            "original_reservation_sha256": "original-reservation", "retry1_reservation_sha256": "retry-reservation",
            "authorization_sha256": "authorization-file", "preflight_report_sha256": "preflight",
            "reviewer_note": "review-note",
            "failure_stage": "validate_frozen_candidate_refit_settings.E4",
            "exception_type": "ValueError",
            "failure_message": "E7 E4 estimator/seed/budget differs from the frozen fit contract: settings={'learning_rate': {'actual': None, 'expected': 0.001}}, contract={}, model_parameter_count=5277",
            "failure_condition": conditions[-1], "opened_test_feature_cohorts": cohorts,
            "test_features_opened": True,
            "in_memory_targetless_conditions": conditions, "counts": counts,
            "test_targets_read": False, "test_target_access_marker_created": False,
            "retry_reservation_was_pre_feature_snapshot": True,
            "persisted_test_predictions": False, "persisted_test_refit_log": False,
            "persisted_test_metrics": False, "persisted_test_paired_metrics": False,
            "test_numbers_or_scores_viewed": False,
        }
        arguments = {
            "amendment_sha256": "fit-abort", "locked_amendment_sha256": "fit-abort",
            "source_lock_file_sha256": "attempt-lock-file", "recorded_source_lock_file_sha256": "attempt-lock-file",
            "original_reservation_sha256": "original-reservation", "recorded_original_reservation_sha256": "original-reservation",
            "retry1_reservation_sha256": "retry-reservation", "recorded_retry1_reservation_sha256": "retry-reservation",
            "authorization_sha256": "authorization-file", "recorded_authorization_sha256": "authorization-file",
            "preflight_report_sha256": "preflight", "recorded_preflight_report_sha256": "preflight",
            "preflight_report": {"passed": True, "return_code": 0, "test_targets_opened": False},
            "forbidden_artifacts": (),
        }
        validate_pre_target_fit_abort_resume(
            amendment, current_lock, attempt_lock, original_reservation, retry_reservation,
            authorization, **arguments,
        )
        with self.assertRaisesRegex(ValueError, "output/access artifacts"):
            validate_pre_target_fit_abort_resume(
                amendment, current_lock, attempt_lock, original_reservation, retry_reservation,
                authorization, **(arguments | {"forbidden_artifacts": ("e7_test_access.lock",)}),
            )
        with self.assertRaisesRegex(ValueError, "output/access artifacts"):
            validate_pre_target_fit_abort_resume(
                amendment, current_lock, attempt_lock, original_reservation, retry_reservation,
                authorization, **(arguments | {"forbidden_artifacts": ("e7_metrics.csv",)}),
            )
        bad_counts = json.loads(json.dumps(amendment))
        bad_counts["counts"]["test_target_cells_parsed"] = 1
        with self.assertRaisesRegex(ValueError, "zero outputs"):
            validate_pre_target_fit_abort_resume(
                bad_counts, current_lock, attempt_lock, original_reservation, retry_reservation,
                authorization, **arguments,
            )
        bad_auth = dict(authorization, test_targets_read=True)
        with self.assertRaisesRegex(ValueError, "authorization"):
            validate_pre_target_fit_abort_resume(
                amendment, current_lock, attempt_lock, original_reservation, retry_reservation,
                bad_auth, **arguments,
            )
        with self.assertRaisesRegex(ValueError, "authorization"):
            validate_pre_target_fit_abort_resume(
                amendment, current_lock, attempt_lock, original_reservation, retry_reservation,
                authorization, **(arguments | {"authorization_sha256": "tampered"}),
            )
        with self.assertRaisesRegex(ValueError, "still-gated"):
            validate_pre_target_fit_abort_resume(
                amendment, dict(current_lock, e7_authorized=True), attempt_lock, original_reservation,
                retry_reservation, authorization, **arguments,
            )
        bad_conditions = json.loads(json.dumps(amendment))
        bad_conditions["in_memory_targetless_conditions"].pop()
        with self.assertRaisesRegex(ValueError, "conditions"):
            validate_pre_target_fit_abort_resume(
                bad_conditions, current_lock, attempt_lock, original_reservation, retry_reservation,
                authorization, **arguments,
            )

    def test_pre_target_dependency_abort_recovery_is_bound_to_retry2_and_zero_outputs(self):
        first13 = [
            ("E1", "B1", "NONE", "zone_id"), ("E1", "B2", "C", "zone_id"),
            ("E2", "T05", "C+U+T_geometry", "zone_id"), ("E3", "Q04", "D+", "zone_id"),
            ("E4", "Q08", "R_time", "zone_id"), ("E3", "Q06", "D", "zone_id"),
            ("E3", "Q06", "D+", "zone_id"), ("E4", "Q06", "D_matched", "zone_id"),
            ("E4", "Q06", "R_time", "zone_id"), ("E5", "Q07", "R_time", "zone_id"),
            ("E5", "Q07", "K_time", "zone_id"), ("E1", "B1", "NONE", "outside"),
            ("E1", "B2", "C", "outside"),
        ]
        first13_rows = [dict(zip(("stage", "model_id", "input_code", "target"), condition), fit_config_hash=f"h{i}")
                        for i, condition in enumerate(first13)]
        failed_row = {"stage": "E2", "model_id": "T13", "input_code": "C+U+T_geometry",
                      "target": "outside", "fit_config_hash": "h13"}
        stable = {
            "frozen_candidates_sha256": "candidates", "frozen_conditions": [*first13_rows, failed_row],
            "candidate_track_winners": [{"model_id": "winner"}], "matched_pair_winners": [{"model_id": "pair"}],
            "validation_input_sha256": {"validation.csv": "input"}, "selection_rules_sha256": "rules",
            "default_config_sha256": "config", "e7_pre_target_abort_amendment_sha256": "header-amend",
            "e7_pre_target_fit_abort_amendment_sha256": "fit-amend",
        }
        attempt_lock = dict(stable, lock_sha256="attempt3-lock", e7_authorized=False)
        current_lock = dict(
            stable, lock_sha256="current-lock", lock_status="FROZEN_PENDING_INDEPENDENT_REVIEW", e7_authorized=False,
            e7_pre_target_dependency_abort_amendment_sha256="dependency-amend",
            e7_pre_target_dependency_abort_source_lock_sha256="attempt3-lock",
            e7_pre_target_dependency_abort_source_lock_file_sha256="attempt3-lock-file",
            e7_pre_target_dependency_abort_source_lock_path="reports/attempt3-lock.json",
        )
        original = {"reservation_status": "RESERVED_FAIL_CLOSED", "reviewed_selection_lock_sha256": "initial-lock",
                    "test_features_or_targets_opened": False}
        retry1 = {"reservation_status": "RESERVED_SINGLE_AMENDED_RETRY", "attempt": 2,
                  "reviewed_selection_lock_sha256": "attempt2-lock", "test_features_or_targets_opened": False}
        retry2 = {"reservation_status": "RESERVED_SINGLE_FIT_ABORT_FOLLOWUP", "attempt": 3,
                  "reviewed_selection_lock_sha256": "attempt3-lock", "fit_abort_amendment_sha256": "fit-amend",
                  "test_features_or_targets_opened": False}
        auth1 = {"stage": "E7", "reviewed_lock_sha256": "attempt2-lock", "test_targets_read": False,
                 "test_predictions_before_target_access": 0, "reviewer_note": "review-note"}
        auth2 = {"stage": "E7", "reviewed_lock_sha256": "attempt3-lock", "test_targets_read": False,
                 "test_predictions_before_target_access": 0, "reviewer_note": "review-note"}
        cohorts = [
            {"input": "E1 allowlisted context", "source_files": ["data/labels/labels_context.csv"],
             "pitch_count": 333, "game_count": 13,
             "feature_fields": ["balls", "strikes", "outs_when_up", "inning", "stand", "p_throws", "inning_topbot"],
             "targets_read": False},
            {"input": "E2 detected-FS scalar representation rebuilt from prefix data",
             "source_files": ["data/runs/gerrit_cole_v2/s4_events.csv", "data/runs/gerrit_cole_v2/clean/<video_id>.npz"],
             "pitch_count": 321, "game_count": 13, "targets_read": False},
            {"input": "E3/E4/E5 detected-FS geometry and realtime prefix representations",
             "source_files": ["data/runs/gerrit_cole_v2/s4_events.csv", "data/runs/gerrit_cole_v2/clean/<video_id>.npz"],
             "pitch_count": 321, "game_count": 13, "targets_read": False},
        ]
        conditions = [{key: str(row[key]) for key in ("stage", "model_id", "input_code", "target")} for row in first13_rows]
        counts = {"in_memory_targetless_conditions": 13, "test_target_rows_iterated": 0,
                  "test_target_cells_parsed": 0, "test_target_values_read": 0,
                  "persisted_test_predictions": 0, "persisted_test_refit_log_rows": 0,
                  "persisted_test_metric_rows": 0, "persisted_test_paired_metric_rows": 0,
                  "target_access_markers": 0, "persisted_test_input_audit_rows": 0,
                  "persisted_test_summaries": 0}
        amendment = {
            "amendment_kind": "E7_PRETARGET_DEPENDENCY_ABORT", "attempt": 3,
            "attempt_lock_sha256": "attempt3-lock", "source_selection_lock_sha256": "attempt3-lock",
            "source_selection_lock_file_sha256": "attempt3-lock-file",
            "source_selection_lock_path": "reports/attempt3-lock.json",
            "initial_reviewed_lock_sha256": "initial-lock", "initial_attempt_lock_sha256": "attempt2-lock",
            "header_abort_amendment_sha256": "header-amend", "fit_abort_amendment_sha256": "fit-amend",
            "original_reservation_sha256": "original-reservation", "retry1_reservation_sha256": "retry1-reservation",
            "retry2_reservation_sha256": "retry2-reservation", "authorization1_sha256": "auth1",
            "authorization2_sha256": "auth2", "preflight_report_sha256": "preflight",
            "reviewer_note": "review-note", "opened_test_feature_cohorts": cohorts,
            "in_memory_targetless_conditions": conditions, "failure_condition": failed_row | {},
            "failure_stage": "E2._model_spec.T13", "failure_module": "catboost",
            "exception_type": "ModuleNotFoundError", "failure_message": "No module named 'catboost'",
            "test_features_opened": True, "test_targets_read": False, "test_target_access_marker_created": False,
            "persisted_test_predictions": False, "persisted_test_refit_log": False,
            "persisted_test_metrics": False, "persisted_test_paired_metrics": False,
            "test_labels_or_performance_scores_viewed": False, "counts": counts,
        }
        amendment["failure_condition"] = {key: failed_row[key] for key in ("stage", "model_id", "input_code", "target")}
        arguments = {
            "amendment_sha256": "dependency-amend", "locked_amendment_sha256": "dependency-amend",
            "source_lock_file_sha256": "attempt3-lock-file", "recorded_source_lock_file_sha256": "attempt3-lock-file",
            "original_reservation_sha256": "original-reservation", "recorded_original_reservation_sha256": "original-reservation",
            "retry1_reservation_sha256": "retry1-reservation", "recorded_retry1_reservation_sha256": "retry1-reservation",
            "retry2_reservation_sha256": "retry2-reservation", "recorded_retry2_reservation_sha256": "retry2-reservation",
            "authorization1_sha256": "auth1", "recorded_authorization1_sha256": "auth1",
            "authorization2_sha256": "auth2", "recorded_authorization2_sha256": "auth2",
            "preflight_report_sha256": "preflight", "recorded_preflight_report_sha256": "preflight",
            "preflight_report": {"passed": True, "return_code": 0, "test_targets_opened": False},
            "forbidden_artifacts": (),
        }
        validate_pre_target_dependency_abort_resume(
            amendment, current_lock, attempt_lock, original, retry1, retry2, auth1, auth2, **arguments,
        )
        with self.assertRaisesRegex(ValueError, "output/access artifacts"):
            validate_pre_target_dependency_abort_resume(
                amendment, current_lock, attempt_lock, original, retry1, retry2, auth1, auth2,
                **(arguments | {"forbidden_artifacts": ("e7_test_access.lock",)}),
            )
        with self.assertRaisesRegex(ValueError, "preserved hashes"):
            validate_pre_target_dependency_abort_resume(
                amendment, current_lock, attempt_lock, original, retry1, retry2, auth1, auth2,
                **(arguments | {"retry2_reservation_sha256": "changed"}),
            )

    def test_pre_reservation_dependency_probe_covers_frozen_model_families(self):
        candidates = [
            {"stage": "E2", "model_id": "T05"}, {"stage": "E2", "model_id": "T13"},
            {"stage": "E3", "model_id": "Q01"}, {"stage": "E3", "model_id": "Q04"},
            {"stage": "E3", "model_id": "Q06"}, {"stage": "E4", "model_id": "Q08"},
            {"stage": "E5", "model_id": "Q11"},
        ]
        required = ("aeon", "catboost", "numba", "sklearn", "torch")
        self.assertEqual(required_frozen_dependency_modules(candidates), required)
        imported = []
        def importer(name):
            imported.append(name)
            return SimpleNamespace(__version__="1.0")
        result = probe_frozen_model_dependencies(candidates, module_importer=importer)
        self.assertEqual(tuple(item["module"] for item in result["modules"]), required)
        self.assertEqual(tuple(imported), required)
        self.assertEqual(result["status"], "PASSED")
        def missing_catboost(name):
            if name == "catboost":
                raise ModuleNotFoundError("No module named 'catboost'")
            return SimpleNamespace(__version__="1.0")
        with self.assertRaisesRegex(RuntimeError, "before E7 reservation.*catboost"):
            probe_frozen_model_dependencies(candidates, module_importer=missing_catboost)

    def test_frozen_coverage_requires_track_winners_pairs_baselines_and_hashes(self):
        frozen = [
            {"stage": "E1", "model_id": "B1", "input_code": "NONE", "target": "zone_id", "fit_config_hash": "b1"},
            {"stage": "E1", "model_id": "B2", "input_code": "C", "target": "zone_id", "fit_config_hash": "b2"},
            {"stage": "E3", "model_id": "Q04", "input_code": "D", "target": "zone_id", "fit_config_hash": "d"},
            {"stage": "E3", "model_id": "Q04", "input_code": "D+", "target": "zone_id", "fit_config_hash": "dp"},
        ]
        winners = [{"stage": "E3", "model_id": "Q04", "input_code": "D+", "target": "zone_id", "fit_config_hash": "dp"}]
        pairs = [{"stage": "E3", "model_id": "Q04", "target": "zone_id", "left_input": "D", "right_input": "D+"}]
        validate_frozen_selection_coverage(frozen, winners, pairs, targets=("zone_id",))
        with self.assertRaisesRegex(ValueError, "omits required"):
            validate_frozen_selection_coverage(frozen[:-1], winners, pairs, targets=("zone_id",))
        with self.assertRaisesRegex(ValueError, "track winner fit hash"):
            validate_frozen_selection_coverage(frozen, [{**winners[0], "fit_config_hash": "changed"}], pairs,
                                               targets=("zone_id",))
        with self.assertRaisesRegex(ValueError, "fit_config_hash"):
            validate_frozen_selection_coverage([*frozen[:-1], {**frozen[-1], "fit_config_hash": ""}],
                                               winners, pairs, targets=("zone_id",))

    def test_e3_e4_e5_frozen_hashes_are_deterministic_and_reject_refit_setting_changes(self):
        cases = [
            ("E3", "Q06", "D", 17, {
                "model_id": "Q06", "input_code": "D", "seed": 42, "input_channels": 17,
                "template_fit_scope": {
                    "split": "train", "template_length": 32, "dba_iterations": 2,
                    "medoid_candidate_count": 64, "window_fraction": 0.2,
                    "evaluation_values_used": False,
                },
                "template_contract": {
                    "length": 32, "medoid_candidate_count": 64, "dba_iterations": 2,
                    "geometry_path_window_fraction": 0.2,
                },
                "preprocessor_fit_scope": {"split": "train", "representation": "D", "evaluation_values_used": False},
                "epochs": 20, "batch_size": 64, "hidden_channels": 16,
                "optimizer": "Adam(lr=0.001)",
                "class_weights": "inverse-frequency from Train labels only",
                "early_stopping": False, "validation_used_for_fit": False,
                "frame_masked_forward": True, "model_parameter_count": 123,
                "internal_validation_split": False, "num_threads": 1, "device": "cpu",
                "architecture_id": "Q06",
                "architecture_contract": e7_pipeline.fixed_candidate_fit_contract("E3", "Q06", "D", "outside")["model_config"]["architecture"],
            }),
            ("E4", "Q06", "R_time", 61, {
                "stage": "E4", "model_id": "Q06", "input_code": "R_time", "target": "outside",
                "seed": 42, "input_channels": 61,
                "preprocessor_fit_scope": {"split": "train", "evaluation_values_used": False},
                "geometry_channel_names": [f"g{i:02d}" for i in range(17)], "joint_names": list(ROLE_JOINTS),
                "input_feature_names": [
                    *[f"g{i:02d}" for i in range(17)], "elapsed_seconds", "delta_t_seconds",
                    *[f"valid:{joint}" for joint in ROLE_JOINTS],
                    *[f"interpolated:{joint}" for joint in ROLE_JOINTS],
                    *[f"geometry_observed:g{i:02d}" for i in range(17)], "padding_mask",
                ],
                "representation": "R", "time_features_included": True, "max_sequence_length": 32,
                "internal_validation_split": False, "device": "cpu", "num_threads": 1, "architecture_id": "Q06",
                "architecture_contract": e7_pipeline.fixed_candidate_fit_contract("E4", "Q06", "R_time", "outside")["architecture"],
                "model_fit": {
                    "seed": 42, "epochs": 20, "batch_size": 64, "learning_rate": 0.001,
                    "hidden_channels": 16, "optimizer": "Adam(lr=0.001)",
                    "class_weights": "inverse-frequency from Train labels only",
                    "validation_used_for_fit": False, "internal_validation_split": False,
                    "early_stopping": False, "model_parameter_count": 456,
                },
            }),
            ("E5", "Q06", "K_time", 87, {
                "stage": "E5", "model_id": "Q06", "input_code": "K_time", "target": "outside",
                "seed": 42, "input_channels": 87,
                "preprocessor_fit_scope": {"split": "train", "evaluation_values_used": False},
                "geometry_channel_names": [f"g{i:02d}" for i in range(17)], "joint_names": list(ROLE_JOINTS),
                "input_feature_names": [
                    *[f"{joint}:{axis}" for joint in ROLE_JOINTS for axis in ("x", "y")],
                    "elapsed_seconds", "delta_t_seconds",
                    *[f"confidence:{joint}" for joint in ROLE_JOINTS],
                    *[f"valid:{joint}" for joint in ROLE_JOINTS],
                    *[f"interpolated:{joint}" for joint in ROLE_JOINTS],
                    *[f"observed:{joint}" for joint in ROLE_JOINTS],
                    *[f"confidence_observed:{joint}" for joint in ROLE_JOINTS], "padding_mask",
                ],
                "representation": "K", "time_features_included": True, "max_sequence_length": 32,
                "internal_validation_split": False, "device": "cpu", "num_threads": 1, "architecture_id": "Q06",
                "architecture_contract": e7_pipeline.fixed_candidate_fit_contract("E5", "Q06", "K_time", "outside")["architecture"],
                "model_fit": {
                    "seed": 42, "epochs": 20, "batch_size": 64, "learning_rate": 0.001,
                    "hidden_channels": 16, "optimizer": "Adam(lr=0.001)",
                    "class_weights": "inverse-frequency from Train labels only",
                    "validation_used_for_fit": False, "internal_validation_split": False,
                    "early_stopping": False, "model_parameter_count": 789,
                },
            }),
        ]
        for stage, model, input_code, _channels, settings in cases:
            expected = fixed_candidate_fit_hash(stage, model, input_code, "outside")
            self.assertEqual(expected, fixed_candidate_fit_hash(stage, model, input_code, "outside"))
            self.assertEqual(
                validate_frozen_candidate_refit_settings(
                    stage, model, input_code, "outside", settings, expected,
                ),
                expected,
            )
            changed = json.loads(json.dumps(settings))
            if stage == "E3":
                changed["epochs"] += 1
            else:
                changed["model_fit"]["epochs"] += 1
            with self.assertRaisesRegex(ValueError, "differs from the frozen|differs from the frozen representation"):
                validate_frozen_candidate_refit_settings(
                    stage, model, input_code, "outside", changed, expected,
                )
            if stage in {"E4", "E5"}:
                for field, value in (("learning_rate", 0.002), ("optimizer", "SGD")):
                    changed_optimizer = json.loads(json.dumps(settings))
                    changed_optimizer["model_fit"][field] = value
                    with self.assertRaisesRegex(ValueError, "estimator/seed/budget differs"):
                        validate_frozen_candidate_refit_settings(
                            stage, model, input_code, "outside", changed_optimizer, expected,
                        )
            with self.assertRaisesRegex(ValueError, "frozen fit hash"):
                validate_frozen_candidate_refit_settings(
                    stage, model, input_code, "outside", settings, "0" * 64,
                )

    def test_b2_contract_uses_locked_e1_available_schema_and_rejects_different_fields(self):
        contract = fixed_validation_fit_contract("E1", "B2", "C", "outside")
        self.assertEqual(contract["numeric_features"], ["balls", "strikes", "outs_when_up", "inning"])
        self.assertEqual(contract["categorical_features"], ["stand", "p_throws", "inning_topbot"])
        self.assertEqual(contract["unavailable_context_features"], [
            "on_1b", "on_2b", "on_3b", "home_score", "away_score", "bat_score", "fld_score",
        ])
        settings = {
            "model_id": "B2", "input_code": "C", "algorithm": contract["algorithm"],
            "class_labels": contract["class_labels"], **contract["solver"],
            "numeric_features": contract["numeric_features"],
            "categorical_features": contract["categorical_features"],
            "encoder_contract": contract["encoder_contract"],
            "encoder_fit_scope": "combined Train+Validation only",
        }
        self.assertEqual(
            validate_e1_e2_refit_settings("E1", "B2", "C", "outside", settings),
            fixed_validation_fit_hash("E1", "B2", "C", "outside"),
        )
        wrong = dict(settings, categorical_features=[*contract["categorical_features"], "on_1b"])
        with self.assertRaisesRegex(ValueError, "context inputs/encoder"):
            validate_e1_e2_refit_settings("E1", "B2", "C", "outside", wrong)

    def test_b2_contract_amendment_allows_only_the_two_documented_fit_hash_changes(self):
        prior_rows = [
            {"stage": "E1", "model_id": "B1", "input_code": "NONE", "target": "outside", "fit_config_hash": "b1"},
            {"stage": "E1", "model_id": "B2", "input_code": "C", "target": "zone_id", "fit_config_hash": "old-zone"},
            {"stage": "E1", "model_id": "B2", "input_code": "C", "target": "outside", "fit_config_hash": "old-outside"},
        ]
        current_rows = [
            dict(row, fit_config_hash={"zone_id": "new-zone", "outside": "new-outside"}[row["target"]])
            if row["model_id"] == "B2" else dict(row)
            for row in prior_rows
        ]
        stable = {"validation_input_sha256": {"e1_summary.json": "input"},
                  "selection_rules_sha256": "rules", "default_config_sha256": "config",
                  "candidate_track_winners": [], "matched_pair_winners": []}
        original = dict(stable, lock_sha256="original", frozen_conditions=prior_rows,
                        frozen_candidates_sha256="prior-csv")
        contract_source = dict(stable, lock_sha256="before-b2-fix", frozen_conditions=prior_rows,
                               frozen_candidates_sha256="prior-csv")
        current = dict(stable, lock_sha256="current", frozen_conditions=current_rows,
                       frozen_candidates_sha256="new-csv")
        amendment = {
            "amendment_kind": "E6_B2_CONTEXT_SCHEMA_CONTRACT_CORRECTION",
            "original_reviewed_lock_sha256": "original", "source_lock_sha256": "before-b2-fix",
            "prior_frozen_candidates_sha256": "prior-csv", "corrected_frozen_candidates_sha256": "new-csv",
            "prior_b2_fit_hashes": [
                {"stage": "E1", "model_id": "B2", "input_code": "C", "target": "zone_id", "fit_config_hash": "old-zone"},
                {"stage": "E1", "model_id": "B2", "input_code": "C", "target": "outside", "fit_config_hash": "old-outside"},
            ],
            "corrected_b2_fit_hashes": [
                {"stage": "E1", "model_id": "B2", "input_code": "C", "target": "zone_id", "fit_config_hash": "new-zone"},
                {"stage": "E1", "model_id": "B2", "input_code": "C", "target": "outside", "fit_config_hash": "new-outside"},
            ],
            "validation_predictions_or_metrics_changed": False, "fit_attempts_incremented": False,
            "test_rows_or_targets_accessed": False,
        }
        validate_b2_context_contract_amendment(original, contract_source, current, prior_rows, current_rows, amendment)
        old_refresh = {
            "frozen_candidates_sha256": "prior-csv", "frozen_candidate_count": len(prior_rows),
            "candidate_rows_or_fit_config_hashes_changed": False,
            "validation_scores_or_metrics_changed": False,
            "test_labels_predictions_metrics_accessed": False,
        }
        validate_code_hash_refresh_b2_chain(
            old_refresh, current, original, contract_source, prior_rows, current_rows, amendment,
        )
        with self.assertRaisesRegex(ValueError, "pre-correction candidate hash"):
            validate_code_hash_refresh_b2_chain(
                dict(old_refresh, frozen_candidates_sha256="wrong-prior"), current,
                original, contract_source, prior_rows, current_rows, amendment,
            )
        with self.assertRaisesRegex(ValueError, "corrected candidate hash"):
            validate_code_hash_refresh_b2_chain(
                old_refresh, dict(current, frozen_candidates_sha256="wrong-current"),
                original, contract_source, prior_rows, current_rows, amendment,
            )
        changed_non_b2 = [dict(row) for row in current_rows]
        changed_non_b2[0]["fit_config_hash"] = "altered-b1"
        changed_current_lock = dict(current, frozen_conditions=changed_non_b2)
        with self.assertRaisesRegex(ValueError, "non-B2 frozen candidate"):
            validate_b2_context_contract_amendment(original, contract_source, changed_current_lock, prior_rows,
                                                   changed_non_b2, amendment)

    def test_one_time_test_reservation_is_atomic_and_existing_marker_blocks(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "outputs" / "e7_reserved.lock"

            def reserve():
                try:
                    reserve_once(marker, {"stage": "E7"})
                    return "reserved"
                except FileExistsError:
                    return "blocked"

            with ThreadPoolExecutor(max_workers=8) as pool:
                outcomes = list(pool.map(lambda _: reserve(), range(8)))
            self.assertEqual(outcomes.count("reserved"), 1)
            self.assertEqual(outcomes.count("blocked"), 7)
            self.assertTrue(marker.is_file())
            with self.assertRaises(FileExistsError):
                reserve_once(marker, {"stage": "E7"})

    def test_d_matched_refit_prepares_template_without_hidden_q01_prediction(self):
        train = [{"pitch_uid": "p-train", "game_pk": "g-train", "split": "train", "outside": 0,
                  "joint_names": list(ROLE_JOINTS)}]
        test = [{"pitch_uid": "p-test", "game_pk": "g-test", "split": "test"}]
        cache = {"dtw": {
            "train": train, "test": test, "aligned_train": [{"sequence": "train"}],
            "aligned_test": [{"sequence": "test"}],
            "template": SimpleNamespace(
                channel_names=tuple(f"g{i:02d}" for i in range(17)), template_length=32,
                medoid_candidate_ids=tuple(f"t{i}" for i in range(64)), dba_iterations=2,
                window_fraction=0.2, fit_scope={"split": "train", "evaluation_values_used": False},
            ),
        }}
        scaler = SimpleNamespace(center=np.zeros(1), fit_scope={"split": "train"})

        def matched(_scaler, _aligned, _source):
            return {"features": np.ones((32, 2), dtype=np.float32), "frame_mask": np.ones(32, dtype=bool)}

        with patch.object(e7_pipeline, "_fit_dtw", side_effect=AssertionError("unfrozen Q01 prediction")), \
             patch.object(e7_pipeline, "fit_train_sequence_preprocessor", return_value=scaler), \
             patch.object(e7_pipeline, "build_matched_d_sequence", side_effect=matched), \
             patch.object(e7_pipeline, "_fit_torch_model", return_value=(np.asarray([0]), np.asarray([[0.7, 0.3]]), {"model_parameter_count": 2})):
            result, _ = e7_pipeline._fit_realtime(
                {"stage": "E4", "model_id": "Q05", "input_code": "D_matched"},
                train, test, "outside", (0, 1), cache,
            )
        np.testing.assert_array_equal(result[0], [0])
        np.testing.assert_allclose(result[1], [[0.7, 0.3]])


if __name__ == "__main__":
    unittest.main()
