"""Matched D, R-no-time and R-time neural comparisons for E4."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from baselines import classification_metrics
from config_fingerprint import fit_configuration_hash
from dtw_prefix import fit_train_dtw_template, fit_train_sequence_preprocessor, transform_prefix_sequence
from e3_pipeline import TARGET_LABELS, _fit_torch_model, _per_game_metrics
from e4_realtime import (
    build_matched_d_sequence,
    fit_train_realtime_preprocessor,
    transform_realtime_records,
)


E4_MODEL_IDS = ("Q05", "Q06", "Q07", "Q08")
E4_INPUTS = ("D_matched", "R_no_time", "R_time")


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _prepare_d_inputs(train_records, validation_records):
    template = fit_train_dtw_template(
        train_records,
        evaluation_records=validation_records,
        template_length=32,
        medoid_candidate_count=64,
        dba_iterations=2,
        window_fraction=0.2,
    )
    aligned_train = [transform_prefix_sequence(template, row) for row in train_records]
    aligned_validation = [transform_prefix_sequence(template, row) for row in validation_records]
    scaler = fit_train_sequence_preprocessor(aligned_train, representation="D")
    train_rows = [
        build_matched_d_sequence(scaler, aligned, source)
        for aligned, source in zip(aligned_train, train_records)
    ]
    validation_rows = [
        build_matched_d_sequence(scaler, aligned, source)
        for aligned, source in zip(aligned_validation, validation_records)
    ]
    return template, scaler, train_rows, validation_rows


def _save_artifacts(reports: Path, metrics, predictions, per_class, confusions, fit_log, curves, paired, game_metrics):
    _write_csv(reports / "e4_metrics.csv", [
        "stage", "model_id", "input_code", "target", "split", "cohort_id", "n_train", "n_validation",
        "n_test", "support", "accuracy", "macro_f1", "balanced_accuracy", "log_loss",
        "probabilities_available", "metric_status", "config_hash", "fit_config_hash",
    ], metrics)
    prediction_fields = ["stage", "model_id", "input_code", "target", "pitch_uid", "game_pk", "y_true", "y_pred"]
    prediction_fields += [f"probability_{index}" for index in range(13)]
    _write_csv(reports / "e4_predictions_validation.csv", prediction_fields, predictions)
    _write_csv(reports / "e4_per_class_metrics.csv", [
        "stage", "model_id", "input_code", "target", "class_id", "support", "precision", "recall", "f1",
    ], per_class)
    _write_csv(reports / "e4_confusion_matrices.csv", [
        "stage", "model_id", "input_code", "target", "true_class_id", "predicted_class_id", "count",
    ], confusions)
    _write_csv(reports / "e4_fit_log.csv", [
        "stage", "model_id", "input_code", "target", "status", "attempt_count", "fit_seconds",
        "config_json", "exception_type", "error", "fit_config_hash",
    ], fit_log)
    _write_csv(reports / "e4_training_loss.csv", [
        "stage", "model_id", "input_code", "target", "epoch", "train_loss", "seed", "config_hash", "fit_config_hash",
    ], curves)
    _write_csv(reports / "e4_paired_comparisons.csv", [
        "stage", "model_id", "target", "left_input", "right_input", "n_validation_games",
        "left_macro_f1", "right_macro_f1", "macro_f1_delta", "mean_game_macro_f1_delta",
        "min_game_macro_f1_delta", "max_game_macro_f1_delta", "inference_claim",
    ], paired)
    _write_csv(reports / "e4_game_metrics.csv", [
        "stage", "model_id", "input_code", "target", "game_pk", "support", "macro_f1_fixed_labels",
    ], game_metrics)


def run_e4(data, reports_dir: Path, *, model_ids=E4_MODEL_IDS) -> dict:
    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    selected_models = tuple(model_ids)
    if not selected_models or len(selected_models) != len(set(selected_models)) or any(model not in E4_MODEL_IDS for model in selected_models):
        raise ValueError("E4 selected model IDs must be a unique non-empty subset of Q05-Q08")
    if data.test_target_values_parsed != 0:
        raise ValueError("E4 refuses to run after any Test target values were parsed")
    if any(row.get("split") not in {"train", "validation"} for row in data.records):
        raise ValueError("E4 accepts only Train/Validation records")
    train_records = sorted((row for row in data.records if row["split"] == "train"), key=lambda row: row["pitch_uid"])
    validation_records = sorted((row for row in data.records if row["split"] == "validation"), key=lambda row: row["pitch_uid"])
    train_games = {str(row["game_pk"]) for row in train_records}
    validation_games = {str(row["game_pk"]) for row in validation_records}
    if train_games & validation_games:
        raise ValueError("E4 Train and Validation game_pk values overlap")
    if not train_records or not validation_records:
        raise ValueError("E4 requires non-empty Train and Validation prefix sets")
    prefix_lengths = np.asarray([len(row["geometry"]) for row in train_records + validation_records], dtype=np.int64)
    if np.any(prefix_lengths > 32):
        raise ValueError(
            f"E4 observed prefix length {int(prefix_lengths.max())} above the predeclared 32-frame cap; "
            "no rows were truncated or excluded"
        )

    template_start = time.perf_counter()
    template, d_scaler, d_train_rows, d_validation_rows = _prepare_d_inputs(train_records, validation_records)
    template_seconds = time.perf_counter() - template_start
    r_preprocessors = {
        "R_no_time": fit_train_realtime_preprocessor(train_records, max_length=32, include_time_features=False),
        "R_time": fit_train_realtime_preprocessor(train_records, max_length=32, include_time_features=True),
    }
    arrays = {
        "D_matched": (
            np.stack([row["features"] for row in d_train_rows]),
            np.stack([row["frame_mask"] for row in d_train_rows]),
            np.stack([row["features"] for row in d_validation_rows]),
            np.stack([row["frame_mask"] for row in d_validation_rows]),
        )
    }
    for code, preprocessor in r_preprocessors.items():
        train_x, train_mask, _ = transform_realtime_records(preprocessor, train_records)
        validation_x, validation_mask, _ = transform_realtime_records(preprocessor, validation_records)
        arrays[code] = (train_x, train_mask, validation_x, validation_mask)

    d_channel_names = (*template.channel_names,
        *(f"valid:{name}" for name in r_preprocessors["R_no_time"].joint_names),
        *(f"interpolated:{name}" for name in r_preprocessors["R_no_time"].joint_names),
        *(f"geometry_observed:{name}" for name in template.channel_names),
        "padding_mask")
    if d_channel_names != r_preprocessors["R_no_time"].feature_names:
        raise ValueError("D matched and R_no_time feature channel schemas differ")
    if arrays["D_matched"][0].shape[2] != arrays["R_no_time"][0].shape[2]:
        raise ValueError("D matched and R_no_time model channel counts differ")

    labels = {
        "zone_id": (np.asarray([row["zone_id"] for row in train_records], dtype=np.int64),
                    np.asarray([row["zone_id"] for row in validation_records], dtype=np.int64)),
        "outside": (np.asarray([row["outside"] for row in train_records], dtype=np.int64),
                    np.asarray([row["outside"] for row in validation_records], dtype=np.int64)),
    }
    metrics = []
    predictions = []
    per_class = []
    confusions = []
    fit_log = []
    curves = []
    game_metrics = []
    completed_predictions = {}
    fit_start_all = time.perf_counter()
    for model_id in selected_models:
        for input_code in E4_INPUTS:
            train_x, train_mask, validation_x, validation_mask = arrays[input_code]
            for target, target_labels in TARGET_LABELS.items():
                y_train, y_validation = labels[target]
                start = time.perf_counter()
                fit_status, exception_type, error = "DONE", "", ""
                config = {
                    "seed": 42,
                    "epochs": 20,
                    "batch_size": 64,
                    "learning_rate": 0.001,
                    "device": "cpu",
                    "threads": 1,
                    "internal_validation_split": False,
                    "validation_used_for_fit": False,
                    "train_only_class_weights": True,
                    "architecture_id": model_id,
                    "input_code": input_code,
                    "input_channels": int(train_x.shape[2]),
                    "input_feature_names": list(d_channel_names if input_code == "D_matched" else r_preprocessors[input_code].feature_names),
                    "frame_mask_contract": "CNN/TCN mask input and every convolution-activation intermediate before the next convolution and masked pooling; GRU/LSTM use packed sequence lengths",
                }
                try:
                    prediction, probability, fitted = _fit_torch_model(
                        model_id, train_x, y_train, validation_x, len(target_labels),
                        train_frame_mask=train_mask,
                        validation_frame_mask=validation_mask,
                    )
                    config.update(fitted)
                    if len(config["epoch_train_losses"]) != config["epochs"]:
                        raise RuntimeError("E4 did not record one Train loss for every fixed epoch")
                    if prediction.shape != y_validation.shape:
                        raise ValueError("E4 prediction length differs from the fixed Validation cohort")
                    metric = classification_metrics(
                        y_validation, prediction, probability,
                        labels=target_labels, probabilities_available=True,
                    )
                    config_json = json.dumps(config, ensure_ascii=False, sort_keys=True)
                    config_hash = hashlib.sha256(config_json.encode()).hexdigest()
                    fit_hash = fit_configuration_hash(config)
                    metric_row = {
                        "stage": "E4", "model_id": model_id, "input_code": input_code, "target": target,
                        "split": "validation", "cohort_id": "fs_prefix_common", "n_train": len(train_records),
                        "n_validation": len(validation_records), "n_test": 0, "support": metric["support"],
                        "accuracy": metric["accuracy"], "macro_f1": metric["macro_f1"],
                        "balanced_accuracy": metric["balanced_accuracy"],
                        "log_loss": metric["log_loss"] if metric["log_loss"] is not None else "",
                        "probabilities_available": True, "metric_status": "DONE", "config_hash": config_hash,
                        "fit_config_hash": fit_hash,
                    }
                    metrics.append(metric_row)
                    result_rows = []
                    for index, row in enumerate(validation_records):
                        output = {
                            "stage": "E4", "model_id": model_id, "input_code": input_code,
                            "target": target, "pitch_uid": row["pitch_uid"], "game_pk": row["game_pk"],
                            "y_true": int(y_validation[index]), "y_pred": int(prediction[index]),
                        }
                        output.update({f"probability_{position}": float(probability[index, position])
                                       for position in range(len(target_labels))})
                        result_rows.append(output)
                        predictions.append(output)
                    completed_predictions[(model_id, input_code, target)] = result_rows
                    per_class.extend({"stage": "E4", "model_id": model_id, "input_code": input_code,
                                      "target": target, **row} for row in metric["per_class"])
                    for true_index, true_label in enumerate(target_labels):
                        for pred_index, pred_label in enumerate(target_labels):
                            confusions.append({
                                "stage": "E4", "model_id": model_id, "input_code": input_code,
                                "target": target, "true_class_id": true_label,
                                "predicted_class_id": pred_label,
                                "count": int(metric["confusion"][true_index, pred_index]),
                            })
                    per_game = _per_game_metrics(result_rows, target_labels)
                    for game_pk, value in per_game.items():
                        game_metrics.append({
                            "stage": "E4", "model_id": model_id, "input_code": input_code,
                            "target": target, "game_pk": game_pk, "support": value["support"],
                            "macro_f1_fixed_labels": value["macro_f1"],
                        })
                    for epoch, loss in enumerate(config["epoch_train_losses"], start=1):
                        curves.append({
                            "stage": "E4", "model_id": model_id, "input_code": input_code,
                            "target": target, "epoch": epoch, "train_loss": loss,
                            "seed": config["seed"], "config_hash": config_hash,
                            "fit_config_hash": fit_hash,
                        })
                    config_json = json.dumps(config, ensure_ascii=False, sort_keys=True)
                except Exception as exc:
                    fit_status, exception_type, error = "FAILED", type(exc).__name__, str(exc)
                    config_json = json.dumps(config, ensure_ascii=False, sort_keys=True)
                fit_log.append({
                    "stage": "E4", "model_id": model_id, "input_code": input_code,
                    "target": target, "status": fit_status, "attempt_count": 1,
                    "fit_seconds": time.perf_counter() - start, "config_json": config_json,
                    "fit_config_hash": fit_configuration_hash(json.loads(config_json)),
                    "exception_type": exception_type, "error": error,
                })

    paired = []
    for model_id in selected_models:
        for target in TARGET_LABELS:
            condition_metrics = {
                code: next((row for row in metrics if row["model_id"] == model_id and row["target"] == target and row["input_code"] == code), None)
                for code in E4_INPUTS
            }
            for left_code, right_code in (("D_matched", "R_no_time"), ("D_matched", "R_time"), ("R_no_time", "R_time")):
                left_rows = completed_predictions.get((model_id, left_code, target))
                right_rows = completed_predictions.get((model_id, right_code, target))
                if not left_rows or not right_rows:
                    continue
                left_game = _per_game_metrics(left_rows, TARGET_LABELS[target])
                right_game = _per_game_metrics(right_rows, TARGET_LABELS[target])
                common_games = sorted(set(left_game) & set(right_game))
                deltas = [right_game[game]["macro_f1"] - left_game[game]["macro_f1"] for game in common_games]
                left_metric, right_metric = condition_metrics[left_code], condition_metrics[right_code]
                paired.append({
                    "stage": "E4", "model_id": model_id, "target": target,
                    "left_input": left_code, "right_input": right_code,
                    "n_validation_games": len(common_games),
                    "left_macro_f1": left_metric["macro_f1"], "right_macro_f1": right_metric["macro_f1"],
                    "macro_f1_delta": right_metric["macro_f1"] - left_metric["macro_f1"],
                    "mean_game_macro_f1_delta": float(np.mean(deltas)) if deltas else "",
                    "min_game_macro_f1_delta": float(np.min(deltas)) if deltas else "",
                    "max_game_macro_f1_delta": float(np.max(deltas)) if deltas else "",
                    "inference_claim": "descriptive only; no inferential test",
                })

    _save_artifacts(reports, metrics, predictions, per_class, confusions, fit_log, curves, paired, game_metrics)
    required_metric_count = len(selected_models) * len(E4_INPUTS) * len(TARGET_LABELS)
    completed_count = sum(row["status"] == "DONE" for row in fit_log)
    failed_count = sum(row["status"] == "FAILED" for row in fit_log)
    parameter_counts = {}
    for model_id in selected_models:
        parameter_counts[model_id] = {}
        for input_code in E4_INPUTS:
            log = next((row for row in fit_log if row["model_id"] == model_id and row["input_code"] == input_code and row["status"] == "DONE"), None)
            parameter_counts[model_id][input_code] = (
                json.loads(log["config_json"]).get("model_parameter_count") if log is not None else None
            )
    expected_parameter_delta = {"Q05": 96, "Q06": 96, "Q07": 96, "Q08": 128}
    parameter_match = all(
        all(isinstance(parameter_counts[model_id][code], int) for code in E4_INPUTS)
        and parameter_counts[model_id]["D_matched"] == parameter_counts[model_id]["R_no_time"]
        and parameter_counts[model_id]["R_time"] - parameter_counts[model_id]["R_no_time"] == expected_parameter_delta[model_id]
        for model_id in selected_models
    )
    stage_passed = (
        completed_count == required_metric_count and failed_count == 0
        and len(metrics) == required_metric_count
        and len(paired) == len(selected_models) * len(TARGET_LABELS) * 3
        and all(row["support"] == len(validation_records) and row["n_test"] == 0 for row in metrics)
        and data.test_target_values_parsed == 0 and parameter_match
    )
    versions = {}
    for package in ("torch", "numpy", "scikit-learn", "numba", "aeon", "pandas", "matplotlib", "PyYAML", "jupyter_client", "ipykernel", "ipython"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    summary = {
        "stage": "E4", "status": "PASSED" if stage_passed else "FAILED",
        "train_pitches": len(train_records), "train_games": len(train_games),
        "validation_pitches": len(validation_records), "validation_games": len(validation_games),
        "no_fs_excluded": data.n_no_fs_excluded, "test_target_values_parsed": data.test_target_values_parsed,
        "test_predictions": 0, "test_metrics": 0,
        "model_ids": list(selected_models), "input_codes": list(E4_INPUTS),
        "planned_fit_count": required_metric_count, "completed_fit_count": completed_count,
        "failed_fit_count": failed_count, "validation_metric_rows": len(metrics),
        "paired_comparison_rows": len(paired), "training_loss_rows": len(curves),
        "training_loss_epochs_per_fit": 20, "fit_seconds": time.perf_counter() - fit_start_all,
        "template_fit_seconds": template_seconds, "template_fit_scope": dict(template.fit_scope),
        "geometry_channel_names": list(template.channel_names),
        "max_observed_prefix_length": int(prefix_lengths.max()),
        "prefixes_over_predeclared_max": int((prefix_lengths > 32).sum()),
        "matched_D_R_no_time_channel_names": list(d_channel_names),
        "R_time_channel_names": list(r_preprocessors["R_time"].feature_names),
        "D_matched_channel_count": int(arrays["D_matched"][0].shape[2]),
        "R_no_time_channel_count": int(arrays["R_no_time"][0].shape[2]),
        "R_time_channel_count": int(arrays["R_time"][0].shape[2]),
        "model_parameter_counts": {
            "D_matched_equals_R_no_time": all(parameter_counts[m]["D_matched"] == parameter_counts[m]["R_no_time"] for m in selected_models),
            "R_time_adds_expected_input_layer_weights": all(parameter_counts[m]["R_time"] - parameter_counts[m]["R_no_time"] == expected_parameter_delta[m] for m in selected_models),
            "expected_R_time_minus_R_no_time": {model: expected_parameter_delta[model] for model in selected_models},
            "by_model_input": parameter_counts,
        },
        "same_geometry_mask_schema_D_R_no_time": d_channel_names == r_preprocessors["R_no_time"].feature_names,
        "same_seed_epoch_optimizer_budget": True,
        "preprocessing_scope": {
            "D_matched": dict(d_scaler.fit_scope),
            "R_no_time": dict(r_preprocessors["R_no_time"].fit_scope),
            "R_time": dict(r_preprocessors["R_time"].fit_scope),
        },
        "mask_handling": {
            "CNN_TCN_pooling": "mean only over non-padding frames; padded values zeroed before convolution",
            "GRU_LSTM": "packed sequence lengths derived from boolean frame mask; padding ignored",
            "D_matched": "all 32 aligned template frames marked present",
            "R": "valid/interpolated/geometry-observed/padding masks retained per prefix frame",
        },
        "time_feature_ablation": "R_time adds Train-standardized original PKH-relative elapsed seconds and delta_t_seconds; R_no_time excludes both; R_time-vs-R_no_time is descriptive and not a pure causal timing effect because input channel capacity differs",
        "training_loss_scope": "per-epoch Train loss only; Validation is not used for early stopping or fitting",
        "config_hash_semantics": "config_hash is the serialized fitted-run fingerprint including observed epoch losses; fit_config_hash is the stable canonical settings/input-contract hash excluding measured loss fields.",
        "failures": [row for row in fit_log if row["status"] == "FAILED"],
        "runtime_environment": {"python_version": sys.version.split()[0], "platform": platform.system() + " " + platform.machine(), "versions": versions},
        "artifacts": {
            "metrics": "reports/e4_metrics.csv", "fit_log": "reports/e4_fit_log.csv",
            "training_loss": "reports/e4_training_loss.csv", "validation_predictions": "reports/e4_predictions_validation.csv",
            "paired_comparisons": "reports/e4_paired_comparisons.csv",
        },
    }
    (reports / "e4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
