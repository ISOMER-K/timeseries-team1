"""Fixed-budget E5 original-time geometry R versus normalized keypoint K experiments."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from baselines import classification_metrics
from config_fingerprint import fit_configuration_hash
from e3_pipeline import TARGET_LABELS, _fit_torch_model, _per_game_metrics
from e5_graph import ROLE_SKELETON_EDGES, build_role_adjacency, build_small_stgcn
from e5_realtime import fit_train_e5_preprocessor, transform_e5_records
from prefix_data import ROLE_JOINTS


E5_MODEL_IDS = ("Q06", "Q07")
E5_INPUTS = ("R_no_time", "R_time", "K_no_time", "K_time")
E5_TARGETS = ("zone_id", "outside")
Q11_MODEL_ID = "Q11"
Q11_INPUT = "K_time"


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _k_stgcn_tensor(features: np.ndarray, feature_names: tuple[str, ...], frame_mask: np.ndarray):
    """Map flattened K channels back to nodes while retaining source masks/time."""
    x = np.asarray(features, dtype=np.float32)
    frames = np.asarray(frame_mask, dtype=bool)
    if x.ndim != 3 or frames.shape != x.shape[:2]:
        raise ValueError("Q11 K tensor and frame mask shapes differ")
    columns = {name: index for index, name in enumerate(feature_names)}
    required = []
    for joint in ROLE_JOINTS:
        required.extend((f"{joint}:x", f"{joint}:y", f"confidence:{joint}", f"valid:{joint}",
                         f"interpolated:{joint}", f"observed:{joint}", f"confidence_observed:{joint}"))
    required.extend(("elapsed_seconds", "delta_t_seconds"))
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError(f"Q11 K_time input lacks graph channels: {missing}")
    rows = []
    valid_rows = []
    for joint in ROLE_JOINTS:
        rows.append(np.stack([
            x[:, :, columns[f"{joint}:x"]], x[:, :, columns[f"{joint}:y"]],
            x[:, :, columns[f"confidence:{joint}"]], x[:, :, columns[f"valid:{joint}"]],
            x[:, :, columns[f"interpolated:{joint}"]], x[:, :, columns[f"observed:{joint}"]],
            x[:, :, columns[f"confidence_observed:{joint}"]],
            x[:, :, columns["elapsed_seconds"]], x[:, :, columns["delta_t_seconds"]],
        ], axis=-1))
        valid_rows.append(x[:, :, columns[f"valid:{joint}"]] > 0.5)
    node_values = np.stack(rows, axis=2).astype(np.float32)
    node_mask = np.stack(valid_rows, axis=2) & frames[:, :, None]
    node_values *= node_mask[:, :, :, None]
    if not np.isfinite(node_values).all():
        raise FloatingPointError("Q11 node tensor contains non-finite values")
    return node_values, node_mask


def _fit_stgcn(x_train, y_train, x_validation, frame_train, frame_validation, feature_names, n_classes):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    seed, epochs, batch_size, learning_rate = 42, 20, 64, 0.001
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    node_train, node_mask_train = _k_stgcn_tensor(x_train, feature_names, frame_train)
    node_validation, node_mask_validation = _k_stgcn_tensor(x_validation, feature_names, frame_validation)
    adjacency = build_role_adjacency()
    model = build_small_stgcn(node_train.shape[-1], n_classes, adjacency=adjacency)
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    weights = np.zeros(n_classes, dtype=np.float32)
    present = counts > 0
    weights[present] = len(y_train) / (int(present.sum()) * counts[present])
    loss_function = nn.CrossEntropyLoss(weight=torch.tensor(weights))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(
        torch.tensor(node_train, dtype=torch.float32),
        torch.tensor(node_mask_train, dtype=torch.bool),
        torch.tensor(frame_train, dtype=torch.bool),
        torch.tensor(y_train, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0)
    curves = []
    model.train()
    for _ in range(epochs):
        epoch_loss, seen = 0.0, 0
        for batch_x, batch_node_mask, batch_frame_mask, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x, batch_node_mask, batch_frame_mask)
            loss = loss_function(logits, batch_y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Q11 produced a non-finite Train loss")
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(batch_y)
            seen += len(batch_y)
        curves.append(float(epoch_loss / seen))
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.tensor(node_validation, dtype=torch.float32),
            torch.tensor(node_mask_validation, dtype=torch.bool),
            torch.tensor(frame_validation, dtype=torch.bool),
        )
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        predictions = probabilities.argmax(axis=1)
    config = {
        "seed": seed, "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
        "optimizer": "Adam", "device": "cpu", "num_threads": 1, "hidden_channels": 16,
        "class_weights": "inverse-frequency from Train labels only", "validation_used_for_fit": False,
        "internal_validation_split": False, "early_stopping": False,
        "graph_node_order": list(ROLE_JOINTS), "graph_edges": [list(edge) for edge in ROLE_SKELETON_EDGES],
        "self_loops": True, "symmetric_adjacency": True,
        "masked_invalid_nodes_and_padded_frames": True,
        "epoch_train_losses": curves, "final_train_loss": curves[-1],
        "model_parameter_count": parameter_count,
    }
    return predictions, probabilities, config


def _write_outputs(reports: Path, metrics, predictions, per_class, confusions, fit_log, curves, pairs, games):
    _write_csv(reports / "e5_metrics.csv", [
        "stage", "model_id", "input_code", "target", "split", "cohort_id", "n_train", "n_validation", "n_test",
        "support", "accuracy", "macro_f1", "balanced_accuracy", "log_loss", "probabilities_available",
        "metric_status", "feature_count", "parameter_count", "config_hash", "fit_config_hash",
    ], metrics)
    prediction_fields = ["stage", "model_id", "input_code", "target", "pitch_uid", "game_pk", "y_true", "y_pred"]
    prediction_fields += [f"probability_{index}" for index in range(13)]
    _write_csv(reports / "e5_predictions_validation.csv", prediction_fields, predictions)
    _write_csv(reports / "e5_per_class_metrics.csv", [
        "stage", "model_id", "input_code", "target", "class_id", "support", "precision", "recall", "f1",
    ], per_class)
    _write_csv(reports / "e5_confusion_matrices.csv", [
        "stage", "model_id", "input_code", "target", "true_class_id", "predicted_class_id", "count",
    ], confusions)
    _write_csv(reports / "e5_fit_log.csv", [
        "stage", "model_id", "input_code", "target", "status", "attempt_count", "fit_seconds",
        "config_json", "exception_type", "error", "fit_config_hash",
    ], fit_log)
    _write_csv(reports / "e5_training_loss.csv", [
        "stage", "model_id", "input_code", "target", "epoch", "train_loss", "seed", "config_hash", "fit_config_hash",
    ], curves)
    _write_csv(reports / "e5_paired_comparisons.csv", [
        "stage", "model_id", "target", "left_input", "right_input", "n_common_pitches",
        "n_validation_games", "left_macro_f1", "right_macro_f1", "delta_macro_f1",
        "left_balanced_accuracy", "right_balanced_accuracy", "delta_balanced_accuracy",
        "left_log_loss", "right_log_loss", "delta_log_loss",
        "mean_game_macro_f1_delta", "min_game_macro_f1_delta", "max_game_macro_f1_delta", "inference_claim",
    ], pairs)
    _write_csv(reports / "e5_game_metrics.csv", [
        "stage", "model_id", "input_code", "target", "game_pk", "support", "macro_f1_fixed_labels",
    ], games)


def _prepare_inputs(train_records, validation_records, max_length):
    prepared = {}
    preprocessors = {}
    for representation in ("R", "K"):
        for include_time in (False, True):
            code = f"{representation}_{'time' if include_time else 'no_time'}"
            preprocessor = fit_train_e5_preprocessor(
                train_records, representation=representation, include_time_features=include_time,
                max_length=max_length,
            )
            train_x, train_mask, train_lengths = transform_e5_records(preprocessor, train_records)
            validation_x, validation_mask, validation_lengths = transform_e5_records(preprocessor, validation_records)
            prepared[code] = (train_x, train_mask, train_lengths, validation_x, validation_mask, validation_lengths)
            preprocessors[code] = preprocessor

    # The mask/confidence suffix is identical by construction; time channel changes are isolated.
    for suffix in ("no_time", "time"):
        r_code, k_code = f"R_{suffix}", f"K_{suffix}"
        if prepared[r_code][0].shape[:2] != prepared[k_code][0].shape[:2]:
            raise ValueError("E5 R/K Train time axes differ")
        if prepared[r_code][3].shape[:2] != prepared[k_code][3].shape[:2]:
            raise ValueError("E5 R/K Validation time axes differ")
        r_prep, k_prep = preprocessors[r_code], preprocessors[k_code]
        r_conf = [r_prep.feature_names.index(f"confidence:{joint}") for joint in ROLE_JOINTS]
        k_conf = [k_prep.feature_names.index(f"confidence:{joint}") for joint in ROLE_JOINTS]
        for left, right in ((prepared[r_code][0], prepared[k_code][0]), (prepared[r_code][3], prepared[k_code][3])):
            for mask_name in ("valid", "interpolated", "observed", "confidence_observed"):
                li = [r_prep.feature_names.index(f"{mask_name}:{joint}") for joint in ROLE_JOINTS]
                ri = [k_prep.feature_names.index(f"{mask_name}:{joint}") for joint in ROLE_JOINTS]
                np.testing.assert_array_equal(left[:, :, li], right[:, :, ri])
            np.testing.assert_array_equal(left[:, :, r_conf], right[:, :, k_conf])
        if suffix == "time":
            rt = [r_prep.feature_names.index(name) for name in ("elapsed_seconds", "delta_t_seconds")]
            kt = [k_prep.feature_names.index(name) for name in ("elapsed_seconds", "delta_t_seconds")]
            for left, right in ((prepared[r_code][0], prepared[k_code][0]), (prepared[r_code][3], prepared[k_code][3])):
                np.testing.assert_array_equal(left[:, :, rt], right[:, :, kt])
    return prepared, preprocessors


def run_e5(data, reports_dir: Path, *, config: dict | None = None) -> dict:
    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    if data.test_target_values_parsed != 0:
        raise ValueError("E5 refuses to run after any Test target values were parsed")
    if any(record.get("split") not in {"train", "validation"} for record in data.records):
        raise ValueError("E5 input must contain Train/Validation records only")
    train_records = sorted((row for row in data.records if row["split"] == "train"), key=lambda row: row["pitch_uid"])
    validation_records = sorted((row for row in data.records if row["split"] == "validation"), key=lambda row: row["pitch_uid"])
    if not train_records or not validation_records:
        raise ValueError("E5 requires non-empty Train and Validation prefix sets")
    if len({str(row["pitch_uid"]) for row in train_records}) != len(train_records):
        raise ValueError("E5 Train has duplicate pitch IDs")
    if len({str(row["pitch_uid"]) for row in validation_records}) != len(validation_records):
        raise ValueError("E5 Validation has duplicate pitch IDs")
    train_games = {str(row["game_pk"]) for row in train_records}
    validation_games = {str(row["game_pk"]) for row in validation_records}
    if train_games & validation_games:
        raise ValueError("E5 Train and Validation game_pk values overlap")
    train_ids = {str(row["pitch_uid"]) for row in train_records}
    validation_ids = {str(row["pitch_uid"]) for row in validation_records}
    if train_ids & validation_ids:
        raise ValueError("E5 Train and Validation pitch IDs overlap")
    lengths = [len(row["geometry"]) for row in train_records + validation_records]
    maximum = (config or {}).get("max_sequence_length", 32)
    if any(length > maximum for length in lengths):
        raise ValueError("E5 observed a prefix above the fixed padded maximum; no truncation is permitted")
    for row in train_records + validation_records:
        if len(row["geometry"]) != len(row["keypoints_normalized_xy"]):
            raise ValueError("E5 R and K do not share the same observed FS prefix length")
        if row["joint_names"] != ROLE_JOINTS:
            raise ValueError("E5 role-joint order differs from the verified source mapping")
    prepared, preprocessors = _prepare_inputs(train_records, validation_records, maximum)

    labels = {
        target: (
            np.asarray([row[target] for row in train_records], dtype=np.int64),
            np.asarray([row[target] for row in validation_records], dtype=np.int64),
        )
        for target in E5_TARGETS
    }
    metrics, predictions, per_class, confusions, fit_log, curves, games = [], [], [], [], [], [], []
    predictions_by_condition = {}
    parameter_counts = {}
    failures = []
    fit_number = 0
    for model_id in E5_MODEL_IDS:
        parameter_counts[model_id] = {}
        for input_code in E5_INPUTS:
            x_train, train_mask, _, x_val, val_mask, _ = prepared[input_code]
            preprocessor = preprocessors[input_code]
            for target in E5_TARGETS:
                fit_number += 1
                print(f"E5 fit {fit_number}/18: {model_id} {input_code} {target}", flush=True)
                y_train, y_val = labels[target]
                start = time.perf_counter()
                status, exception_type, error = "DONE", "", ""
                config_row = {
                    "seed": 42, "epochs": 20, "batch_size": 64, "learning_rate": 0.001,
                    "device": "cpu", "threads": 1, "internal_validation_split": False,
                    "validation_used_for_fit": False, "train_only_class_weights": True,
                    "architecture_id": model_id, "input_code": input_code, "target": target,
                    "input_channels": int(x_train.shape[2]), "input_feature_names": list(preprocessor.feature_names),
                    "frame_mask_contract": "input/padded frames masked; GRU uses packed sequence lengths",
                    "preprocessing_fit_scope": dict(preprocessor.fit_scope),
                }
                try:
                    pred, probability, fitted = _fit_torch_model(
                        model_id, x_train, y_train, x_val, len(TARGET_LABELS[target]),
                        train_frame_mask=train_mask, validation_frame_mask=val_mask,
                    )
                    config_row.update(fitted)
                    metric = classification_metrics(y_val, pred, probability, labels=TARGET_LABELS[target], probabilities_available=True)
                    config_json = json.dumps(config_row, ensure_ascii=False, sort_keys=True)
                    config_hash = hashlib.sha256(config_json.encode()).hexdigest()
                    fit_hash = fit_configuration_hash(config_row)
                    metrics.append({
                        "stage": "E5", "model_id": model_id, "input_code": input_code, "target": target,
                        "split": "validation", "cohort_id": "fs_prefix_common", "n_train": len(train_records),
                        "n_validation": len(validation_records), "n_test": 0, "support": metric["support"],
                        "accuracy": metric["accuracy"], "macro_f1": metric["macro_f1"],
                        "balanced_accuracy": metric["balanced_accuracy"], "log_loss": metric["log_loss"],
                        "probabilities_available": True, "metric_status": "DONE", "feature_count": int(x_train.shape[2]),
                        "parameter_count": fitted["model_parameter_count"], "config_hash": config_hash,
                        "fit_config_hash": fit_hash,
                    })
                    result_rows = []
                    for index, row in enumerate(validation_records):
                        result = {
                            "stage": "E5", "model_id": model_id, "input_code": input_code, "target": target,
                            "pitch_uid": str(row["pitch_uid"]), "game_pk": str(row["game_pk"]),
                            "y_true": int(y_val[index]), "y_pred": int(pred[index]),
                        }
                        result.update({f"probability_{column}": float(probability[index, column]) for column in range(probability.shape[1])})
                        result_rows.append(result)
                        predictions.append(result)
                    predictions_by_condition[(model_id, input_code, target)] = result_rows
                    per_class.extend({"stage": "E5", "model_id": model_id, "input_code": input_code, "target": target, **row} for row in metric["per_class"])
                    for true_index, true_label in enumerate(TARGET_LABELS[target]):
                        for pred_index, pred_label in enumerate(TARGET_LABELS[target]):
                            confusions.append({
                                "stage": "E5", "model_id": model_id, "input_code": input_code, "target": target,
                                "true_class_id": true_label, "predicted_class_id": pred_label,
                                "count": int(metric["confusion"][true_index, pred_index]),
                            })
                    per_game = _per_game_metrics(result_rows, TARGET_LABELS[target])
                    for game_pk, value in per_game.items():
                        games.append({"stage": "E5", "model_id": model_id, "input_code": input_code,
                                      "target": target, "game_pk": game_pk, "support": value["support"],
                                      "macro_f1_fixed_labels": value["macro_f1"]})
                    for epoch, loss in enumerate(fitted["epoch_train_losses"], start=1):
                        curves.append({"stage": "E5", "model_id": model_id, "input_code": input_code,
                                       "target": target, "epoch": epoch, "train_loss": loss,
                                       "seed": 42, "config_hash": config_hash, "fit_config_hash": fit_hash})
                    parameter_counts[model_id].setdefault(input_code, fitted["model_parameter_count"])
                except Exception as exc:
                    status, exception_type, error = "FAILED", type(exc).__name__, str(exc)
                    failures.append({"model_id": model_id, "input_code": input_code, "target": target,
                                     "exception_type": exception_type, "error": error})
                    config_json = json.dumps(config_row, ensure_ascii=False, sort_keys=True)
                fit_log.append({
                    "stage": "E5", "model_id": model_id, "input_code": input_code, "target": target,
                    "status": status, "attempt_count": 1, "fit_seconds": time.perf_counter() - start,
                    "config_json": config_json, "exception_type": exception_type, "error": error,
                    "fit_config_hash": fit_configuration_hash(json.loads(config_json)),
                })

    # Q11 is K-only because its graph operates on anatomically indexed nodes.
    q11_preprocessor = preprocessors[Q11_INPUT]
    q11_train, q11_train_mask, _, q11_val, q11_val_mask, _ = prepared[Q11_INPUT]
    q11_names = q11_preprocessor.feature_names
    q11_parameter_counts = {}
    for target in E5_TARGETS:
        fit_number += 1
        print(f"E5 fit {fit_number}/18: {Q11_MODEL_ID} {Q11_INPUT} {target}", flush=True)
        y_train, y_val = labels[target]
        start = time.perf_counter()
        status, exception_type, error = "DONE", "", ""
        config_row = {
            "seed": 42, "epochs": 20, "batch_size": 64, "learning_rate": 0.001,
            "device": "cpu", "threads": 1, "internal_validation_split": False,
            "validation_used_for_fit": False, "train_only_class_weights": True,
            "architecture_id": Q11_MODEL_ID, "input_code": Q11_INPUT, "target": target,
            "input_channels": int(q11_train.shape[2]), "input_feature_names": list(q11_names),
            "graph_node_order": list(ROLE_JOINTS), "graph_edges": [list(edge) for edge in ROLE_SKELETON_EDGES],
            "adjacency_self_loops": True, "adjacency_symmetric": True,
            "adjacency_source": "verified role names/groups in candidate preprocessing/skeletons.py, preprocessing/ts_common.py and docs/mapping_tables.md; fixed anatomical chain graph",
            "preprocessing_fit_scope": dict(q11_preprocessor.fit_scope),
        }
        try:
            pred, probability, fitted = _fit_stgcn(
                q11_train, y_train, q11_val, q11_train_mask, q11_val_mask, q11_names,
                len(TARGET_LABELS[target]),
            )
            config_row.update(fitted)
            metric = classification_metrics(y_val, pred, probability, labels=TARGET_LABELS[target], probabilities_available=True)
            config_json = json.dumps(config_row, ensure_ascii=False, sort_keys=True)
            config_hash = hashlib.sha256(config_json.encode()).hexdigest()
            fit_hash = fit_configuration_hash(config_row)
            metrics.append({
                "stage": "E5", "model_id": Q11_MODEL_ID, "input_code": Q11_INPUT, "target": target,
                "split": "validation", "cohort_id": "fs_prefix_common", "n_train": len(train_records),
                "n_validation": len(validation_records), "n_test": 0, "support": metric["support"],
                "accuracy": metric["accuracy"], "macro_f1": metric["macro_f1"],
                "balanced_accuracy": metric["balanced_accuracy"], "log_loss": metric["log_loss"],
                "probabilities_available": True, "metric_status": "DONE", "feature_count": 9,
                "parameter_count": fitted["model_parameter_count"], "config_hash": config_hash,
                "fit_config_hash": fit_hash,
            })
            result_rows = []
            for index, row in enumerate(validation_records):
                result = {
                    "stage": "E5", "model_id": Q11_MODEL_ID, "input_code": Q11_INPUT, "target": target,
                    "pitch_uid": str(row["pitch_uid"]), "game_pk": str(row["game_pk"]),
                    "y_true": int(y_val[index]), "y_pred": int(pred[index]),
                }
                result.update({f"probability_{column}": float(probability[index, column]) for column in range(probability.shape[1])})
                result_rows.append(result)
                predictions.append(result)
            predictions_by_condition[(Q11_MODEL_ID, Q11_INPUT, target)] = result_rows
            per_class.extend({"stage": "E5", "model_id": Q11_MODEL_ID, "input_code": Q11_INPUT, "target": target, **row} for row in metric["per_class"])
            for true_index, true_label in enumerate(TARGET_LABELS[target]):
                for pred_index, pred_label in enumerate(TARGET_LABELS[target]):
                    confusions.append({"stage": "E5", "model_id": Q11_MODEL_ID, "input_code": Q11_INPUT,
                                      "target": target, "true_class_id": true_label,
                                      "predicted_class_id": pred_label,
                                      "count": int(metric["confusion"][true_index, pred_index])})
            per_game = _per_game_metrics(result_rows, TARGET_LABELS[target])
            for game_pk, value in per_game.items():
                games.append({"stage": "E5", "model_id": Q11_MODEL_ID, "input_code": Q11_INPUT,
                              "target": target, "game_pk": game_pk, "support": value["support"],
                              "macro_f1_fixed_labels": value["macro_f1"]})
            for epoch, loss in enumerate(fitted["epoch_train_losses"], start=1):
                curves.append({"stage": "E5", "model_id": Q11_MODEL_ID, "input_code": Q11_INPUT,
                               "target": target, "epoch": epoch, "train_loss": loss,
                               "seed": 42, "config_hash": config_hash, "fit_config_hash": fit_hash})
            q11_parameter_counts[target] = fitted["model_parameter_count"]
        except Exception as exc:
            status, exception_type, error = "FAILED", type(exc).__name__, str(exc)
            failures.append({"model_id": Q11_MODEL_ID, "input_code": Q11_INPUT, "target": target,
                             "exception_type": exception_type, "error": error})
            config_json = json.dumps(config_row, ensure_ascii=False, sort_keys=True)
        fit_log.append({
            "stage": "E5", "model_id": Q11_MODEL_ID, "input_code": Q11_INPUT, "target": target,
            "status": status, "attempt_count": 1, "fit_seconds": time.perf_counter() - start,
            "config_json": config_json, "exception_type": exception_type, "error": error,
            "fit_config_hash": fit_configuration_hash(json.loads(config_json)),
        })

    pairs = []
    pair_specs = (
        ("R_no_time", "K_no_time", "same-input/no-time"),
        ("R_time", "K_time", "same-input/time-enabled"),
        ("R_no_time", "R_time", "R time ablation"),
        ("K_no_time", "K_time", "K time ablation"),
    )
    for model_id in E5_MODEL_IDS:
        for target in E5_TARGETS:
            metrics_for_target = {
                row["input_code"]: row for row in metrics
                if row["model_id"] == model_id and row["target"] == target
            }
            for left, right, condition in pair_specs:
                left_rows = predictions_by_condition[(model_id, left, target)]
                right_rows = predictions_by_condition[(model_id, right, target)]
                left_map = {row["pitch_uid"]: row for row in left_rows}
                right_map = {row["pitch_uid"]: row for row in right_rows}
                common = sorted(set(left_map) & set(right_map))
                if len(common) != len(validation_records) or any(left_map[key]["y_true"] != right_map[key]["y_true"] for key in common):
                    raise RuntimeError("E5 paired predictions do not share the same Validation pitches and targets")
                left_game = _per_game_metrics(left_rows, TARGET_LABELS[target])
                right_game = _per_game_metrics(right_rows, TARGET_LABELS[target])
                common_games = sorted(set(left_game) & set(right_game))
                deltas = [right_game[game]["macro_f1"] - left_game[game]["macro_f1"] for game in common_games]
                left_metric, right_metric = metrics_for_target[left], metrics_for_target[right]
                pairs.append({
                    "stage": "E5", "model_id": model_id, "target": target,
                    "left_input": left, "right_input": right,
                    "n_common_pitches": len(common), "n_validation_games": len(common_games),
                    "left_macro_f1": left_metric["macro_f1"], "right_macro_f1": right_metric["macro_f1"],
                    "delta_macro_f1": right_metric["macro_f1"] - left_metric["macro_f1"],
                    "left_balanced_accuracy": left_metric["balanced_accuracy"],
                    "right_balanced_accuracy": right_metric["balanced_accuracy"],
                    "delta_balanced_accuracy": right_metric["balanced_accuracy"] - left_metric["balanced_accuracy"],
                    "left_log_loss": left_metric["log_loss"], "right_log_loss": right_metric["log_loss"],
                    "delta_log_loss": right_metric["log_loss"] - left_metric["log_loss"],
                    "mean_game_macro_f1_delta": float(np.mean(deltas)),
                    "min_game_macro_f1_delta": float(np.min(deltas)),
                    "max_game_macro_f1_delta": float(np.max(deltas)),
                    "inference_claim": f"descriptive only ({condition}); no inferential test",
                })

    _write_outputs(reports, metrics, predictions, per_class, confusions, fit_log, curves, pairs, games)
    planned = 18
    completed = sum(row["status"] == "DONE" for row in fit_log)
    failed = sum(row["status"] == "FAILED" for row in fit_log)
    time_deltas = {model: {} for model in E5_MODEL_IDS}
    for model in E5_MODEL_IDS:
        for target in E5_TARGETS:
            logs = {(row["input_code"], row["target"]): json.loads(row["config_json"]) for row in fit_log if row["model_id"] == model}
            time_deltas[model][target] = {
                "R_time_minus_R_no_time": logs[("R_time", target)]["model_parameter_count"] - logs[("R_no_time", target)]["model_parameter_count"],
                "K_time_minus_K_no_time": logs[("K_time", target)]["model_parameter_count"] - logs[("K_no_time", target)]["model_parameter_count"],
                "K_minus_R_same_time": logs[("K_time", target)]["model_parameter_count"] - logs[("R_time", target)]["model_parameter_count"],
            }
    status = "PASSED" if completed == planned and failed == 0 and len(metrics) == planned and len(pairs) == 16 and data.test_target_values_parsed == 0 else "FAILED"
    max_len = int(max(lengths))
    q11_statuses = [row["status"] for row in fit_log if row["model_id"] == Q11_MODEL_ID]
    summary = {
        "stage": "E5", "status": status,
        "train_pitches": len(train_records), "train_games": len(train_games),
        "validation_pitches": len(validation_records), "validation_games": len(validation_games),
        "model_ids": [*E5_MODEL_IDS, Q11_MODEL_ID], "inputs": [*E5_INPUTS, Q11_INPUT],
        "planned_fit_count": planned, "completed_fit_count": completed, "failed_fit_count": failed,
        "validation_metric_rows": len(metrics), "paired_comparison_rows": len(pairs),
        "training_loss_rows": len(curves), "training_loss_epochs_per_fit": 20,
        "fit_seconds": sum(float(row["fit_seconds"]) for row in fit_log),
        "max_observed_prefix_length": max_len, "prefixes_over_predeclared_max": int(sum(length > maximum for length in lengths)),
        "shared_validation_cohort": len(validation_ids), "shared_validation_games": len(validation_games),
        "shared_confidence_and_mask_schema": True,
        "shared_time_axis": "identical original elapsed_seconds/delta_t for R and K; no warping",
        "K_normalization": "rebuild A-style xy from xy_raw cropped at detected FS; PKH pelvis origin, y-up, per-pitch prefix torso scale (stance frames before source onset when available, otherwise PKH neighborhood); no full-clip pose.A or affine correction",
        "shared_confidence_and_masks": "raw source confidence is Train-standardized identically; preserve post-QC valid, interpolated, source-observed, confidence-observed and explicit padding masks in R and K",
        "train_only_preprocessing": {key: dict(value.fit_scope) for key, value in preprocessors.items()},
        "channel_counts": {key: len(value.feature_names) for key, value in preprocessors.items()},
        "feature_names": {key: list(value.feature_names) for key, value in preprocessors.items()},
        "model_parameter_counts": {model: parameter_counts[model] for model in E5_MODEL_IDS},
        "fixed_input_parameter_deltas": time_deltas,
        "q11": {
            "status": "DONE" if len(q11_statuses) == 2 and all(value == "DONE" for value in q11_statuses) else "FAILED",
            "fit_count": 2, "input": Q11_INPUT, "parameter_counts_by_target": q11_parameter_counts,
            "node_order": list(ROLE_JOINTS), "edges": [list(edge) for edge in ROLE_SKELETON_EDGES],
            "adjacency_symmetric": bool(np.array_equal(build_role_adjacency(), build_role_adjacency().T)),
            "self_loops": bool(np.all(np.diag(build_role_adjacency()) == 1.0)),
            "mask_contract": "invalid nodes excluded from graph neighborhoods and masked after each spatial/temporal block; padded frames masked before and after temporal convolution",
        },
        "interpretation_limit": "R/K compare different input representations and channel counts; any difference cannot be attributed to time preservation alone. Time/no-time results are matched within each representation.",
        "config_hash_semantics": "config_hash is the serialized fitted-run fingerprint and includes observed epoch losses; fit_config_hash is the stable canonical settings/input-contract hash excluding measured loss fields.",
        "test_target_values_parsed": data.test_target_values_parsed,
        "test_predictions": 0, "test_metrics": 0,
        "failures": failures,
        "artifacts": {"metrics": "reports/e5_metrics.csv", "predictions": "reports/e5_predictions_validation.csv",
                      "fit_log": "reports/e5_fit_log.csv", "paired_comparisons": "reports/e5_paired_comparisons.csv",
                      "training_loss": "reports/e5_training_loss.csv"},
    }
    (reports / "e5_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
