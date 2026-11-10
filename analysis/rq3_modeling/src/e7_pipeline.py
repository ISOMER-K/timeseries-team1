"""Frozen Train+Validation refits and one-time Test scoring for E7."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from baselines import (
    classification_metrics,
    fit_multinomial_logistic,
    frequency_prior,
    validate_context_allowlist,
)
from e1_data import CONTEXT_CATEGORICAL, CONTEXT_NUMERIC, E1Data
from e1_pipeline import LOGISTIC_CONFIG
from e2_data import load_e2_records
from e2_pipeline import (
    _align_probabilities,
    _build_input_matrices,
    _iteration_limit_reached,
    _model_spec,
    _predict_labels,
)
from e3_pipeline import (
    TARGET_LABELS,
    _class_aligned_probabilities,
    _fit_q02,
    _fit_torch_model,
    _knn_predictions,
    build_minirocket_classifier,
    build_shapelet_classifier,
)
from e4_realtime import build_matched_d_sequence, fit_train_realtime_preprocessor, transform_realtime_records
from e5_pipeline import _fit_stgcn
from e5_realtime import fit_train_e5_preprocessor, transform_e5_records
from e6_pipeline import fixed_candidate_fit_contract, validate_frozen_candidate_refit_settings
from dtw_prefix import (
    fit_train_dtw_template,
    fit_train_sequence_preprocessor,
    pairwise_dtw_distance_matrices,
    transform_prefix_sequence,
    transform_sequence_preprocessor,
)
from e4_realtime import transform_realtime_sequence
from e7_data import build_e7_sequence_records, read_test_targets_after_predictions, sha256_file


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _class_array(probabilities, prediction, labels):
    pred = np.asarray(prediction, dtype=np.int64)
    if probabilities is None:
        return pred, None
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.shape != (len(pred), len(labels)) or not np.isfinite(probs).all() or np.any(probs < 0):
        raise ValueError("E7 model produced invalid fixed-label probabilities")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("E7 probability rows do not sum to one")
    return pred, probs


def e7_include_time_channel(input_code: str) -> bool:
    if input_code in {"R_no_time", "K_no_time"}:
        return False
    if input_code in {"R_time", "K_time"}:
        return True
    raise ValueError(f"unsupported E7 time-ablation input: {input_code}")


def validate_e7_refit_scope(train_records, test_records) -> None:
    """Fail closed on any Train+Validation/Test pitch or game overlap."""
    train = tuple(train_records)
    test = tuple(test_records)
    if not train or not test:
        raise ValueError("E7 refit requires non-empty Train+Validation and Test cohorts")
    if any(row.get("split") != "train" for row in train):
        raise ValueError("E7 refit training records must be relabeled Train+Validation as train")
    if any(row.get("split") != "test" for row in test):
        raise ValueError("E7 evaluation records must remain Test")
    train_ids = [str(row.get("pitch_uid", "")) for row in train]
    test_ids = [str(row.get("pitch_uid", "")) for row in test]
    train_games = {str(row.get("game_pk", "")) for row in train}
    test_games = {str(row.get("game_pk", "")) for row in test}
    if not all(train_ids + test_ids) or len(train_ids) != len(set(train_ids)) or len(test_ids) != len(set(test_ids)):
        raise ValueError("E7 refit cohorts require unique non-empty pitch IDs")
    if set(train_ids) & set(test_ids):
        raise ValueError("E7 Train+Validation and Test pitch IDs overlap")
    if "" in train_games or "" in test_games or train_games & test_games:
        raise ValueError("E7 Train+Validation and Test game IDs overlap")


def validate_frozen_prediction_conditions(frozen_candidates, predicted_conditions) -> None:
    expected = {
        (str(row["stage"]), str(row["model_id"]), str(row["input_code"]), str(row["target"]))
        for row in frozen_candidates
    }
    if len(expected) != len(frozen_candidates):
        raise ValueError("E7 frozen selection contains duplicate model conditions")
    actual = {tuple(str(value) for value in condition) for condition in predicted_conditions}
    if actual != expected:
        raise ValueError("E7 prediction conditions must match the frozen candidate table exactly")


def _prediction_rows(condition, records, prediction, probabilities, labels):
    model_stage, model_id, input_code, target = condition
    output = []
    for index, record in enumerate(records):
        row = {
            "stage": model_stage, "model_id": model_id, "input_code": input_code,
            "target": target, "pitch_uid": str(record["pitch_uid"]),
            "game_pk": str(record["game_pk"]), "predicted_label": int(prediction[index]),
            "probabilities_available": probabilities is not None,
        }
        for position, label in enumerate(labels):
            row[f"probability_{label}"] = "" if probabilities is None else float(probabilities[index, position])
        output.append(row)
    return output


def _fit_baseline(candidate, train_records, test_records, target, labels, context_columns):
    model_id, input_code = candidate["model_id"], candidate["input_code"]
    y_train = np.asarray([row[target] for row in train_records], dtype=np.int64)
    if model_id == "B1":
        probability_row = frequency_prior(y_train, len(labels))
        probability = np.broadcast_to(probability_row, (len(test_records), len(labels))).copy()
        prediction = np.full(len(test_records), int(probability_row.argmax()), dtype=np.int64)
        fit_config = {
            "model_id": "B1", "input_code": "NONE", "algorithm": "empirical_class_frequency_prior",
            "class_labels": list(labels), "prior_fit_scope": "combined Train+Validation labels",
            "training_count": len(train_records),
        }
    elif model_id == "B2":
        from baselines import MixedFeatureEncoder
        validate_context_allowlist(context_columns)
        numeric = tuple(name for name in context_columns if name in CONTEXT_NUMERIC)
        categorical = tuple(name for name in context_columns if name in CONTEXT_CATEGORICAL)
        train_rows = [row["numeric_context"] | row["categorical_context"] for row in train_records]
        test_rows = [row["numeric_context"] | row["categorical_context"] for row in test_records]
        encoder = MixedFeatureEncoder.fit(train_rows, numeric_features=numeric, categorical_features=categorical)
        x_train, x_test = encoder.transform(train_rows), encoder.transform(test_rows)
        model = fit_multinomial_logistic(x_train, y_train, n_classes=len(labels), **LOGISTIC_CONFIG)
        if not model.converged:
            raise RuntimeError(f"E7 B2 did not converge after {model.n_iter} iterations")
        probability = model.predict_proba(x_test)
        prediction = probability.argmax(axis=1)
        fit_config = {
            "model_id": "B2", "input_code": "C", "algorithm": "numpy_batch_multinomial_logistic",
            "class_labels": list(labels), **LOGISTIC_CONFIG,
            "encoder_fit_scope": "combined Train+Validation only", "training_count": len(train_records),
            "numeric_features": list(numeric), "categorical_features": list(categorical),
            "encoder_contract": "Train-only category levels and numeric median/IQR scaling",
            "feature_names": list(encoder.feature_names_out), "iterations": model.n_iter,
            "final_gradient_norm": model.final_gradient_norm,
        }
    else:
        raise ValueError(f"unsupported frozen baseline: {model_id}/{input_code}")
    return _class_array(probability, prediction, labels), fit_config


def _fit_tabular(candidate, train_records, test_records, target, labels, context_columns):
    from warnings import catch_warnings, simplefilter
    model_id, input_code = candidate["model_id"], candidate["input_code"]
    train_as_train = [dict(row, split="train") for row in train_records]
    test_as_validation = [dict(row, split="validation") for row in test_records]
    matrices = _build_input_matrices(train_as_train + test_as_validation, input_code, context_columns)
    x_train, x_test, preprocessing, _ = matrices
    y_train = np.asarray([row[target] for row in train_records], dtype=np.int64)
    model, probabilities_available, model_config = _model_spec(model_id, len(labels))
    with catch_warnings(record=True) as caught:
        simplefilter("always")
        model.fit(x_train, y_train)
    if any("ConvergenceWarning" in item.category.__name__ for item in caught) or _iteration_limit_reached(model):
        raise RuntimeError(f"E7 {model_id} fit did not converge")
    prediction = _predict_labels(model.predict(x_test))
    probabilities = _align_probabilities(model, x_test, labels) if probabilities_available else None
    return _class_array(probabilities, prediction, labels), {
        "model_id": model_id, "input_code": input_code, "seed": 42, "class_labels": list(labels),
        "estimator": model_config,
        "preprocessing": preprocessing, "fit_scope": "combined Train+Validation only",
        "train_count": len(train_records), "test_count": len(test_records),
    }


def _prepare_dtw(train_records, test_records, cache):
    if "dtw" not in cache:
        train = sorted(train_records, key=lambda row: row["pitch_uid"])
        test = sorted(test_records, key=lambda row: row["pitch_uid"])
        template = fit_train_dtw_template(
            train, evaluation_records=test, template_length=32,
            medoid_candidate_count=64, dba_iterations=2, window_fraction=0.2,
        )
        aligned_train = [transform_prefix_sequence(template, row) for row in train]
        aligned_test = [transform_prefix_sequence(template, row) for row in test]
        distances = pairwise_dtw_distance_matrices(aligned_train, aligned_test, window_fraction=0.2)
        cache["dtw"] = {"train": train, "test": test, "template": template,
                         "aligned_train": aligned_train, "aligned_test": aligned_test,
                         "distances": distances, "preprocessors": {}, "matrices": {}}
    return cache["dtw"]


def _prepare_dtw_representation(state, representation):
    if representation not in state["preprocessors"]:
        preprocessor = fit_train_sequence_preprocessor(state["aligned_train"], representation=representation)
        state["preprocessors"][representation] = preprocessor
        state["matrices"][representation] = (
            np.stack([transform_sequence_preprocessor(preprocessor, row) for row in state["aligned_train"]]),
            np.stack([transform_sequence_preprocessor(preprocessor, row) for row in state["aligned_test"]]),
        )
    return state["matrices"][representation]


def _fit_dtw(candidate, train_records, test_records, target, labels, cache):
    model_id, representation = candidate["model_id"], candidate["input_code"]
    state = _prepare_dtw(train_records, test_records, cache)
    x_train, x_test = _prepare_dtw_representation(state, representation)
    y_train = np.asarray([row[target] for row in state["train"]], dtype=np.int64)
    test = state["test"]
    fit_config = {"model_id": model_id, "input_code": representation, "seed": 42,
                  "target": target, "input_channels": int(x_train.shape[2]),
                      "device": "cpu", "num_threads": 1,
                  "template_fit_scope": dict(state["template"].fit_scope),
                  "preprocessor_fit_scope": dict(state["preprocessors"][representation].fit_scope),
                  "training_count": len(state["train"]),
                  "template_contract": {
                      "length": state["template"].template_length,
                      "medoid_candidate_count": len(state["template"].medoid_candidate_ids),
                      "dba_iterations": state["template"].dba_iterations,
                      "geometry_path_window_fraction": state["template"].window_fraction,
                  },
                  "architecture_id": model_id,
                  "evaluation_count": len(state["test"]),
                  "internal_validation_split": False}
    if model_id == "Q01":
        distance_matrix = state["distances"][representation]
        prediction, probabilities = _knn_predictions(distance_matrix, y_train, labels, k=5)
        fit_config.update({
            "k": 5, "distance_matrix_shape": list(distance_matrix.shape),
            "distance_matrix_fit_scope": "Train rows by Test columns",
            "distance_backend": state["distances"]["fit_scope"]["distance_backend"],
        })
    elif model_id == "Q02":
        prediction, probabilities, fitted = _fit_q02(x_train.reshape(len(x_train), -1), y_train, x_test.reshape(len(x_test), -1), labels)
        fit_config.update(fitted)
    elif model_id == "Q03":
        model = build_shapelet_classifier()
        train_channels_first, test_channels_first = np.transpose(x_train, (0, 2, 1)), np.transpose(x_test, (0, 2, 1))
        model.fit(train_channels_first, y_train)
        prediction = np.asarray(model.predict(test_channels_first), dtype=np.int64)
        probabilities = _class_aligned_probabilities(model, test_channels_first, labels)
        fit_config["estimator"] = "fixed probability-capable RandomForest; no internal CV"
        estimator = model.estimator
        fit_config["shapelet_config"] = {
            "n_shapelet_samples": model.n_shapelet_samples,
            "max_shapelets": model.max_shapelets,
            "max_shapelet_length": model.max_shapelet_length,
            "transform_limit_minutes_per_fit": model.transform_limit_in_minutes,
            "time_limit_minutes_per_fit": model.time_limit_in_minutes,
            "estimator": (
                f"RandomForestClassifier(n_estimators={estimator.n_estimators},max_features={estimator.max_features},"
                f"min_samples_leaf={estimator.min_samples_leaf},class_weight={estimator.class_weight},n_jobs={estimator.n_jobs})"
            ),
            "estimator_random_state": estimator.random_state,
        }
    elif model_id == "Q04":
        model = build_minirocket_classifier()
        model.fit(np.transpose(x_train, (0, 2, 1)), y_train)
        prediction = np.asarray(model.predict(np.transpose(x_test, (0, 2, 1))), dtype=np.int64)
        probabilities = None
        fit_config["estimator"] = "fixed RidgeClassifier(alpha=1.0); probability/log loss unavailable"
        fit_config["minirocket_config"] = {
            "n_kernels": model.n_kernels,
            "max_dilations_per_kernel": model.max_dilations_per_kernel,
            "estimator": f"RidgeClassifier(alpha={model.estimator.alpha})",
            "n_jobs": model.n_jobs,
            "random_state": model.random_state,
            "probabilities": hasattr(model.estimator, "predict_proba"),
        }
    else:
        prediction, probabilities, fitted = _fit_torch_model(model_id, x_train, y_train, x_test, len(labels))
        fit_config.update({key: value for key, value in fitted.items() if key != "epoch_train_losses"})
        fit_config.update({
            "architecture_contract": fixed_candidate_fit_contract("E3", model_id, representation, target)["model_config"]["architecture"],
            "num_threads": 1, "internal_validation_split": False,
        })
    return _class_array(probabilities, prediction, labels), fit_config, test


def _fit_realtime(candidate, train_records, test_records, target, labels, cache):
    stage, model_id, input_code = candidate["stage"], candidate["model_id"], candidate["input_code"]
    if stage == "E4":
        if input_code == "D_matched":
            dtw = _prepare_dtw(train_records, test_records, cache)
            if "matched_D" not in dtw:
                scaler = fit_train_sequence_preprocessor(dtw["aligned_train"], representation="D")
                dtw["matched_D"] = (
                    [build_matched_d_sequence(scaler, aligned, record) for aligned, record in zip(dtw["aligned_train"], dtw["train"])],
                    [build_matched_d_sequence(scaler, aligned, record) for aligned, record in zip(dtw["aligned_test"], dtw["test"])],
                    scaler,
                )
            train_rows, test_rows, scaler = dtw["matched_D"]
            x_train = np.stack([row["features"] for row in train_rows])
            x_test = np.stack([row["features"] for row in test_rows])
            train_mask = np.stack([row["frame_mask"] for row in train_rows])
            test_mask = np.stack([row["frame_mask"] for row in test_rows])
            preprocessor_scope = dict(scaler.fit_scope)
            names = (
                *dtw["template"].channel_names,
                *(f"valid:{name}" for name in train_records[0]["joint_names"]),
                *(f"interpolated:{name}" for name in train_records[0]["joint_names"]),
                *(f"geometry_observed:{name}" for name in dtw["template"].channel_names),
                "padding_mask",
            )
            template_scope = dict(dtw["template"].fit_scope)
            template_contract = {
                "length": dtw["template"].template_length,
                "medoid_candidate_count": len(dtw["template"].medoid_candidate_ids),
                "dba_iterations": dtw["template"].dba_iterations,
                "geometry_path_window_fraction": dtw["template"].window_fraction,
            }
            geometry_names = tuple(dtw["template"].channel_names)
            joint_names = tuple(train_records[0]["joint_names"])
            representation = "D"
            time_features_included = False
            max_sequence_length = dtw["template"].template_length
        elif input_code == "R_time":
            if "E4_R_time" not in cache:
                preprocessor = fit_train_realtime_preprocessor(train_records, max_length=32, include_time_features=True)
                x_train, train_mask, _ = transform_realtime_records(preprocessor, train_records)
                x_test_rows = [transform_realtime_sequence(preprocessor, row) for row in test_records]
                x_test = np.stack([row["features"] for row in x_test_rows])
                test_mask = np.stack([row["frame_mask"] for row in x_test_rows])
                cache["E4_R_time"] = (preprocessor, x_train, train_mask, x_test, test_mask)
            preprocessor, x_train, train_mask, x_test, test_mask = cache["E4_R_time"]
            preprocessor_scope = dict(preprocessor.fit_scope)
            names = tuple(preprocessor.feature_names)
            template_scope = None
            template_contract = None
            geometry_names = tuple(preprocessor.geometry_channel_names)
            joint_names = tuple(preprocessor.joint_names)
            representation = "R"
            time_features_included = True
            max_sequence_length = preprocessor.max_length
        else:
            raise ValueError(f"E7 E4 unsupported frozen input {input_code}")
    elif stage == "E5":
        representation = "R" if input_code.startswith("R_") else "K"
        include_time = e7_include_time_channel(input_code)
        key = f"E5_{input_code}"
        if key not in cache:
            preprocessor = fit_train_e5_preprocessor(
                train_records, representation=representation, include_time_features=include_time, max_length=32,
            )
            x_train, train_mask, _ = transform_e5_records(preprocessor, train_records)
            x_test, test_mask, _ = transform_e5_records(preprocessor, test_records)
            cache[key] = (preprocessor, x_train, train_mask, x_test, test_mask)
        preprocessor, x_train, train_mask, x_test, test_mask = cache[key]
        preprocessor_scope = dict(preprocessor.fit_scope)
        names = tuple(preprocessor.feature_names)
        template_scope = None
        template_contract = None
        geometry_names = tuple(preprocessor.geometry_channel_names)
        joint_names = tuple(preprocessor.joint_names)
        time_features_included = preprocessor.include_time_features
        max_sequence_length = preprocessor.max_length
    else:
        raise ValueError(f"unsupported final real-time stage {stage}")

    y_train = np.asarray([row[target] for row in train_records], dtype=np.int64)
    if model_id == "Q11":
        prediction, probabilities, fitted = _fit_stgcn(
            x_train, y_train, x_test, train_mask, test_mask,
            tuple(cache[f"E5_{input_code}"][0].feature_names), len(labels),
        )
    else:
        prediction, probabilities, fitted = _fit_torch_model(
            model_id, x_train, y_train, x_test, len(labels),
            train_frame_mask=train_mask, validation_frame_mask=test_mask,
        )
    fit_config = {
        "stage": stage, "model_id": model_id, "input_code": input_code, "target": target, "seed": 42,
        "preprocessor_fit_scope": preprocessor_scope,
        "template_fit_scope": template_scope,
        "template_contract": template_contract,
        "training_count": len(train_records), "input_channels": int(x_train.shape[2]),
        "input_feature_names": list(names), "architecture_id": model_id,
        "geometry_channel_names": list(geometry_names), "joint_names": list(joint_names),
        "architecture_contract": fixed_candidate_fit_contract(stage, model_id, input_code, target)["architecture"],
        "representation": representation, "time_features_included": time_features_included,
        "max_sequence_length": max_sequence_length, "internal_validation_split": False,
        "device": "cpu", "num_threads": 1,
        "model_fit": {key: value for key, value in fitted.items() if key != "epoch_train_losses"},
    }
    return _class_array(probabilities, prediction, labels), fit_config


def _game_bootstrap(rows, target, *, replicates=10000, seed=20261110):
    from e6_analysis import _confusion, _macro_f1_from_confusion, TARGET_LABELS as LABELS
    labels = LABELS[target]
    games = sorted({str(row["game_pk"]) for row in rows})
    if len(games) < 2:
        raise ValueError("E7 game-cluster uncertainty requires at least two Test games")
    matrices = np.asarray([
        _confusion([row for row in rows if str(row["game_pk"]) == game], labels)
        for game in games
    ], dtype=np.int64)
    rng = np.random.default_rng(seed)
    multiplicities = rng.multinomial(len(games), np.full(len(games), 1.0 / len(games)), size=replicates)
    boot = _macro_f1_from_confusion(
        (multiplicities @ matrices.reshape(len(games), -1)).reshape(replicates, len(labels), len(labels))
    )
    return float(np.quantile(boot, .025)), float(np.quantile(boot, .975))


def resolve_frozen_matched_pairs(
    frozen_candidates: Sequence[Mapping], matched_pair_winners: Sequence[Mapping],
) -> list[dict]:
    """Resolve paired inputs using the model ID frozen for each pair and target."""
    pair_specs = {
        "P05": ("E3", "D", "D+"),
        "P06": ("E4", "D_matched", "R_time"),
        "P07": ("E5", "R_time", "K_time"),
    }
    expected_keys = {(pair_id, target) for pair_id in pair_specs for target in TARGET_LABELS}
    winners_by_key = {}
    for winner in matched_pair_winners:
        key = (str(winner.get("comparison_id", "")), str(winner.get("target", "")))
        if key not in expected_keys or key in winners_by_key:
            raise ValueError(f"E7 matched-pair winner is unexpected or duplicated: {key}")
        winners_by_key[key] = winner
    if set(winners_by_key) != expected_keys:
        missing = sorted(expected_keys - set(winners_by_key))
        extra = sorted(set(winners_by_key) - expected_keys)
        raise ValueError(f"E7 matched-pair winners do not cover frozen pairs: missing={missing}, extra={extra}")

    resolved = []
    for pair_id, target in sorted(expected_keys):
        stage, left_code, right_code = pair_specs[pair_id]
        winner = winners_by_key[(pair_id, target)]
        if (winner.get("stage"), winner.get("left_input"), winner.get("right_input")) != (
            stage, left_code, right_code,
        ):
            raise ValueError(f"E7 matched-pair definition differs from {pair_id}/{target}")
        model_id = str(winner.get("model_id", ""))
        sides = {}
        for input_code in (left_code, right_code):
            candidates = [
                row for row in frozen_candidates
                if row.get("stage") == stage and row.get("model_id") == model_id
                and row.get("target") == target and row.get("input_code") == input_code
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"E7 frozen pair {pair_id}/{target} lacks one unique {model_id}/{input_code} candidate"
                )
            sides[input_code] = candidates[0]
        resolved.append({
            "comparison_id": pair_id, "stage": stage, "model_id": model_id, "target": target,
            "left_input": left_code, "right_input": right_code,
            "left_candidate": sides[left_code], "right_candidate": sides[right_code],
        })
    return resolved


def run_e7_once(
    *, delivery_root: Path, split_directory: Path, reports: Path, output_directory: Path,
    e1_train_validation: E1Data, e1_all: E1Data, e7_input_audit: Mapping,
    frozen_candidates: Sequence[Mapping], matched_pair_winners: Sequence[Mapping], test_access_marker: Path,
    bootstrap_replicates: int = 10_000, bootstrap_seed: int = 20261110,
) -> dict:
    """Fit every frozen condition on Train+Validation, predict Test, then open its labels once."""
    reports, output_directory = Path(reports), Path(output_directory)
    predictions_path = output_directory / "e7_test_predictions.csv"
    if test_access_marker.exists() or predictions_path.exists() or (reports / "e7_metrics.csv").exists():
        raise RuntimeError("E7 is a one-time Test evaluation; an access/result marker already exists")
    e2_data = load_e2_records(delivery_root, e1_all)
    train_e1 = [dict(row, split="train") for row in e1_train_validation.records]
    train_all = [row for row in train_e1]
    test_e1 = [dict(row) for row in e1_all.records if row["split"] == "test"]
    train_e2 = sorted((dict(row, split="train") for row in e2_data.records if row["split"] in {"train", "validation"}), key=lambda row: row["pitch_uid"])
    test_e2 = sorted((dict(row) for row in e2_data.records if row["split"] == "test"), key=lambda row: row["pitch_uid"])
    if len(test_e1) != 333 or len(test_e2) != 321:
        raise ValueError("E7 expects all 333 Test pitches and 321 detected-FS Test prefixes")
    sequence_records, sequence_audit = build_e7_sequence_records(delivery_root, e2_data.records)
    train_seq = sorted((dict(row, split="train") for row in sequence_records if row["split"] in {"train", "validation"}), key=lambda row: row["pitch_uid"])
    test_seq = sorted((dict(row) for row in sequence_records if row["split"] == "test"), key=lambda row: row["pitch_uid"])
    if len(train_seq) != 1223 or len(test_seq) != 321:
        raise ValueError("E7 FS-prefix cohort differs from audited 1,223/321 membership")
    validate_e7_refit_scope(train_seq, test_seq)

    cache = {}
    condition_predictions, fit_rows, rows_for_targets = {}, [], []
    # Resolve each target-specific frozen model from the already-reviewed CSV.
    for candidate in frozen_candidates:
        candidate = dict(candidate)
        stage, model_id, input_code, target = (candidate[k] for k in ("stage", "model_id", "input_code", "target"))
        labels = TARGET_LABELS[target]
        started = time.perf_counter()
        if stage == "E1":
            train = train_all
            test = test_e1
            (prediction, probabilities), settings = _fit_baseline(candidate, train, test, target, labels, e1_all.context_features)
        elif stage == "E2":
            train, test = train_e2, test_e2
            (prediction, probabilities), settings = _fit_tabular(candidate, train, test, target, labels, e1_all.context_features)
        elif stage == "E3":
            train, test = train_seq, test_seq
            (prediction, probabilities), settings, test = _fit_dtw(candidate, train, test, target, labels, cache)
        elif stage in {"E4", "E5"}:
            train, test = train_seq, test_seq
            (prediction, probabilities), settings = _fit_realtime(candidate, train, test, target, labels, cache)
        else:
            raise ValueError(f"unsupported frozen E7 stage: {stage}")
        prediction, probabilities = _class_array(probabilities, prediction, labels)
        if len(prediction) != len(test):
            raise ValueError("E7 candidate prediction length differs from its fixed Test cohort")
        key = (stage, model_id, input_code, target)
        condition_predictions[key] = {
            "rows": _prediction_rows(key, test, prediction, probabilities, labels),
            "fit_seconds": time.perf_counter() - started,
            "fit_config": settings,
            "source_validation_fit_config_hash": candidate.get("fit_config_hash", ""),
            "fit_config_hash": hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest(),
            "refit_fixed_config_hash": validate_frozen_candidate_refit_settings(
                stage, model_id, input_code, target, settings, candidate.get("fit_config_hash", ""),
            ),
            "test_pitch_count": len(test), "test_game_count": len({row["game_pk"] for row in test}),
        }
        if stage in {"E1", "E2", "E3", "E4", "E5"}:
            expected_fixed_hash = candidate.get("fit_config_hash", "")
            actual_fixed_hash = condition_predictions[key]["refit_fixed_config_hash"]
            if not expected_fixed_hash or actual_fixed_hash != expected_fixed_hash:
                raise ValueError(f"E7 {stage}/{model_id}/{input_code}/{target} fixed fit hash differs from E6 lock")
        rows_for_targets.extend(condition_predictions[key]["rows"])
        fit_rows.append({
            "stage": stage, "model_id": model_id, "input_code": input_code, "target": target,
            "train_pitch_count": len(train), "test_pitch_count": len(test),
            "source_validation_fit_config_hash": candidate.get("fit_config_hash", ""),
            "refit_fixed_config_hash": condition_predictions[key]["refit_fixed_config_hash"],
            "refit_config_sha256": condition_predictions[key]["fit_config_hash"],
            "fit_seconds": condition_predictions[key]["fit_seconds"],
            "preprocessing_fit_scope": "combined Train+Validation only",
        })

    validate_frozen_prediction_conditions(frozen_candidates, condition_predictions)
    expected_prediction_rows = sum(333 if row["stage"] == "E1" else 321 for row in frozen_candidates)
    if len(rows_for_targets) != expected_prediction_rows:
        raise ValueError("E7 Test prediction row count differs from the frozen conditions and their fixed cohorts")

    output_directory.mkdir(parents=True, exist_ok=True)
    prediction_fields = ["stage", "model_id", "input_code", "target", "pitch_uid", "game_pk", "predicted_label", "probabilities_available"]
    prediction_fields += [f"probability_{label}" for label in range(13)]
    _write_csv(predictions_path, prediction_fields, rows_for_targets)
    predictions_hash = sha256_file(predictions_path)
    test_targets, target_audit = read_test_targets_after_predictions(
        delivery_root, test_e1, predictions_path, predictions_hash, test_access_marker,
    )

    metrics_rows, per_class_rows, confusion_rows = [], [], []
    normalized_predictions = {}
    for key, artifact in condition_predictions.items():
        stage, model_id, input_code, target = key
        rows = artifact["rows"]
        records = [test_targets[row["pitch_uid"]] for row in rows]
        truth = np.asarray([row[target] for row in records], dtype=np.int64)
        prediction = np.asarray([row["predicted_label"] for row in rows], dtype=np.int64)
        probabilities_available = bool(rows) and all(row["probabilities_available"] for row in rows)
        labels = TARGET_LABELS[target]
        probabilities = np.asarray([[float(row[f"probability_{label}"]) for label in labels] for row in rows]) if probabilities_available else None
        metric = classification_metrics(truth, prediction, probabilities, labels=labels, probabilities_available=probabilities_available)
        ci_low, ci_high = _game_bootstrap([
            {"game_pk": row["game_pk"], "y_true": int(truth[i]), "y_pred": int(prediction[i])}
            for i, row in enumerate(rows)
        ], target, replicates=bootstrap_replicates, seed=bootstrap_seed)
        metrics_rows.append({
            "stage": stage, "model_id": model_id, "input_code": input_code, "target": target,
            "split": "test", "support": metric["support"], "n_games": artifact["test_game_count"],
            "n_train_plus_validation": artifact["fit_config"].get("training_count", artifact["fit_config"].get("train_count", 0)),
            "accuracy": metric["accuracy"], "macro_f1": metric["macro_f1"],
            "macro_f1_game_bootstrap_ci_low": ci_low, "macro_f1_game_bootstrap_ci_high": ci_high,
            "balanced_accuracy": metric["balanced_accuracy"], "log_loss": metric["log_loss"],
            "probabilities_available": probabilities_available,
            "source_validation_fit_config_hash": artifact["source_validation_fit_config_hash"],
            "refit_fixed_config_hash": artifact["refit_fixed_config_hash"],
            "refit_config_sha256": artifact["fit_config_hash"],
            "n_test": len(rows), "test_prediction_sha256": predictions_hash,
        })
        for class_row in metric["per_class"]:
            per_class_rows.append({"stage": stage, "model_id": model_id, "input_code": input_code, "target": target, **class_row})
        for true_index, true_label in enumerate(labels):
            for pred_index, pred_label in enumerate(labels):
                confusion_rows.append({
                    "stage": stage, "model_id": model_id, "input_code": input_code, "target": target,
                    "true_class_id": true_label, "predicted_class_id": pred_label,
                    "count": int(metric["confusion"][true_index, pred_index]),
                })
        normalized_predictions[key] = [
            {"stage": stage, "model_id": model_id, "input_code": input_code, "target": target,
             "split": "test", "pitch_uid": row["pitch_uid"], "game_pk": row["game_pk"],
             "y_true": int(truth[i]), "y_pred": int(prediction[i]),
             "probabilities": None if not probabilities_available else probabilities[i],
             "probabilities_available": probabilities_available}
            for i, row in enumerate(rows)
        ]

    pair_rows = []
    from e6_analysis import paired_game_bootstrap
    for pair in resolve_frozen_matched_pairs(frozen_candidates, matched_pair_winners):
        pair_id, stage, model_id, target = (pair[key] for key in ("comparison_id", "stage", "model_id", "target"))
        left_code, right_code = pair["left_input"], pair["right_input"]
        left_key = (stage, model_id, left_code, target)
        right_key = (stage, model_id, right_code, target)
        lrows, rrows = normalized_predictions[left_key], normalized_predictions[right_key]
        eligible_ids = {row["pitch_uid"] for row in lrows} & {row["pitch_uid"] for row in rrows}
        lrows = [row for row in lrows if row["pitch_uid"] in eligible_ids]
        rrows = [row for row in rrows if row["pitch_uid"] in eligible_ids]
        result = paired_game_bootstrap(
            lrows, rrows, target=target, replicates=bootstrap_replicates, seed=bootstrap_seed,
        )
        pair_rows.append({"comparison_id": pair_id, "stage": stage, "model_id": model_id,
                          "target": target, "left_input": left_code, "right_input": right_code, **result})

    _write_csv(reports / "e7_metrics.csv", [
        "stage", "model_id", "input_code", "target", "split", "support", "n_games",
        "n_train_plus_validation", "accuracy", "macro_f1", "macro_f1_game_bootstrap_ci_low",
        "macro_f1_game_bootstrap_ci_high", "balanced_accuracy", "log_loss", "probabilities_available",
        "source_validation_fit_config_hash", "refit_config_sha256", "n_test", "test_prediction_sha256",
        "refit_fixed_config_hash",
    ], metrics_rows)
    _write_csv(reports / "e7_per_class_metrics.csv", [
        "stage", "model_id", "input_code", "target", "class_id", "support", "precision", "recall", "f1",
    ], per_class_rows)
    _write_csv(reports / "e7_confusion_matrices.csv", [
        "stage", "model_id", "input_code", "target", "true_class_id", "predicted_class_id", "count",
    ], confusion_rows)
    _write_csv(reports / "e7_paired_comparisons.csv", [
        "comparison_id", "stage", "model_id", "target", "left_input", "right_input",
        "n_common_pitches", "n_validation_games", "left_macro_f1", "right_macro_f1",
        "delta_macro_f1_right_minus_left", "bootstrap_macro_f1_ci_low", "bootstrap_macro_f1_ci_high",
        "left_log_loss", "right_log_loss", "delta_log_loss_right_minus_left",
        "bootstrap_log_loss_ci_low", "bootstrap_log_loss_ci_high", "inference_claim",
    ], pair_rows)
    _write_csv(reports / "e7_refit_log.csv", [
        "stage", "model_id", "input_code", "target", "train_pitch_count", "test_pitch_count",
        "source_validation_fit_config_hash", "refit_config_sha256", "fit_seconds", "preprocessing_fit_scope",
        "refit_fixed_config_hash",
    ], fit_rows)
    _write_csv(reports / "e7_test_input_audit.csv", [
        "split", "pitch_uid", "game_pk", "clean_npz_sha256", "pkh_idx", "fs_idx", "pkh_frame", "fs_frame",
        "duration_sec", "prefix_length", "normalization_source",
    ], sequence_audit)
    summary = {
        "stage": "E7", "status": "PASSED" if len(metrics_rows) == len(frozen_candidates) and len(pair_rows) == 6 else "FAILED",
        "frozen_condition_count": len(frozen_candidates), "test_metric_rows": len(metrics_rows),
        "fixed_fit_hashes_match_all_stages": all(
            artifact["source_validation_fit_config_hash"] == artifact["refit_fixed_config_hash"]
            for artifact in condition_predictions.values()
        ),
        "prediction_condition_count": len(condition_predictions),
        "frozen_prediction_conditions_match": set(condition_predictions) == {
            (row["stage"], row["model_id"], row["input_code"], row["target"]) for row in frozen_candidates
        },
        "test_prediction_rows": len(rows_for_targets),
        "test_pitch_count_all": 333, "test_pitch_count_fs_prefix": 321, "test_game_count": 13,
        "test_target_values_parsed_after_predictions": target_audit["test_target_values_parsed"],
        "test_predictions": len(rows_for_targets), "test_prediction_sha256": predictions_hash,
        "test_inputs": dict(e7_input_audit), "test_target_audit": target_audit,
        "paired_test_comparisons": len(pair_rows), "paired_comparison_ids": [row["comparison_id"] for row in pair_rows],
        "game_cluster_bootstrap_replicates": bootstrap_replicates, "game_cluster_bootstrap_seed": bootstrap_seed,
        "train_plus_validation_fit_pitch_count": len(train_e1), "train_plus_validation_game_count": len({row["game_pk"] for row in train_e1}),
        "train_plus_validation_scaler_template_scope": "combined 53-game Train+Validation only",
        "test_metrics_generated_once": True,
        "test_targets_accessed_after_prediction_sha256": predictions_hash,
    }
    (reports / "e7_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
