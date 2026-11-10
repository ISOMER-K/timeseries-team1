"""E6 exploratory paired-game analysis, QC controls and frozen candidate set."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from baselines import classification_metrics
from config_fingerprint import fit_configuration_hash
from e3_pipeline import TARGET_LABELS, _fit_torch_model
from e5_realtime import fit_train_e5_preprocessor, transform_e5_records
from e6_analysis import (
    TARGET_LABELS as E6_TARGET_LABELS,
    align_pair,
    common_pitch_ids,
    normalize_prediction,
    paired_game_bootstrap,
    per_game_macro_f1_differences,
    select_condition_rows,
    validate_unique_conditions,
)
from prefix_data import ROLE_JOINTS


E6_SEED_CANDIDATE_MODELS = ("Q06", "Q07")
E6_SEED_CANDIDATE_INPUTS = ("R_no_time", "R_time", "K_no_time", "K_time")
E6_SEEDS = (42, 20261108, 20261109)
E6_MAX_LENGTH = 32


def _read_csv(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(fields), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_validation_predictions(reports: Path) -> list[dict]:
    """Read only named Validation prediction artifacts from E1–E5."""
    sources = (
        ("predictions_validation.csv", None),
        ("e3_predictions_validation.csv", "E3"),
        ("e4_predictions_validation.csv", "E4"),
        ("e5_predictions_validation.csv", "E5"),
    )
    output = []
    for filename, forced_stage in sources:
        path = Path(reports) / filename
        for raw in _read_csv(path):
            stage = forced_stage or raw.get("stage", "")
            if stage == "E1":
                cohort_id = raw.get("cohort_id", "")
                if cohort_id not in {"all_pitches", "fs_eligible"}:
                    raise ValueError(f"E6 E1 baseline row has unknown or missing cohort_id: {cohort_id!r}")
                if cohort_id != "fs_eligible":
                    continue
            output.append(normalize_prediction(raw, stage=stage, split="validation"))
    validate_unique_conditions(output)
    return output


def _metric(rows: Sequence[Mapping], target: str) -> dict:
    labels = E6_TARGET_LABELS[target]
    probabilities_available = bool(rows) and all(row.get("probabilities_available") for row in rows)
    probability = np.asarray([row["probabilities"] for row in rows], dtype=np.float64) if probabilities_available else None
    return classification_metrics(
        np.asarray([row["y_true"] for row in rows], dtype=np.int64),
        np.asarray([row["y_pred"] for row in rows], dtype=np.int64),
        probability,
        labels=labels,
        probabilities_available=probabilities_available,
    )


def _predictor_metrics(rows: Sequence[Mapping], *, target: str, allowed_ids: set[str]) -> dict:
    selected = [dict(row) for row in rows if row["pitch_uid"] in allowed_ids]
    if len(selected) != len(allowed_ids):
        raise ValueError("E6 candidate does not predict every pitch in the common Validation cohort")
    if len({row["pitch_uid"] for row in selected}) != len(selected):
        raise ValueError("E6 candidate has duplicate common-cohort pitches")
    metric = _metric(selected, target)
    games = {row["game_pk"] for row in selected}
    return {
        "n_common_pitches": len(selected), "n_validation_games": len(games),
        "accuracy": metric["accuracy"], "macro_f1": metric["macro_f1"],
        "balanced_accuracy": metric["balanced_accuracy"], "log_loss": metric["log_loss"],
        "probabilities_available": metric["log_loss"] is not None,
    }


def _all_candidate_metrics(rows: Sequence[Mapping], allowed_ids: Mapping[str, set[str]]) -> list[dict]:
    output = []
    for condition in sorted({(row["stage"], row["model_id"], row["input_code"], row["target"]) for row in rows}):
        stage, model_id, input_code, target = condition
        subset = select_condition_rows(rows, stage=stage, model_id=model_id, input_code=input_code, target=target)
        metrics = _predictor_metrics(subset, target=target, allowed_ids=allowed_ids[target])
        output.append({
            "stage": stage, "model_id": model_id, "input_code": input_code, "target": target,
            **metrics,
        })
    return output


def _lookup_runtime_and_params(reports: Path) -> dict[tuple, dict]:
    lookup: dict[tuple, dict] = {}
    for stage, filename in (("E3", "e3_fit_log.csv"), ("E4", "e4_fit_log.csv"), ("E5", "e5_fit_log.csv")):
        path = Path(reports) / filename
        if not path.is_file():
            continue
        for row in _read_csv(path):
            key = (stage, row.get("model_id", ""), row.get("input_code", ""), row.get("target", ""))
            info = {"fit_seconds": None, "parameter_count": None}
            try:
                info["fit_seconds"] = float(row.get("fit_seconds", ""))
            except (TypeError, ValueError):
                pass
            try:
                config = json.loads(row.get("config_json") or "{}")
                info["parameter_count"] = config.get("model_parameter_count")
            except (json.JSONDecodeError, TypeError):
                pass
            lookup[key] = info
    return lookup


def _lookup_source_metric_metadata(reports: Path) -> dict[tuple, dict]:
    lookup: dict[tuple, dict] = {}
    for filename in ("metrics.csv", "e3_metrics.csv", "e4_metrics.csv", "e5_metrics.csv"):
        path = Path(reports) / filename
        if not path.is_file():
            continue
        for row in _read_csv(path):
            if row.get("split") != "validation":
                continue
            if row.get("stage") == "E1" and row.get("cohort_id") != "fs_eligible":
                continue
            key = (row.get("stage", ""), row.get("model_id", ""), row.get("input_code", ""), row.get("target", ""))
            info = {
                "config_hash": row.get("config_hash", ""),
                "fit_config_hash": row.get("fit_config_hash", ""),
                "feature_count": row.get("feature_count", row.get("n_features", "")),
                "parameter_count": row.get("parameter_count", ""),
            }
            for field in ("feature_count", "parameter_count"):
                try:
                    info[field] = int(info[field]) if info[field] not in (None, "") else None
                except (TypeError, ValueError):
                    info[field] = None
            lookup[key] = info
    return lookup


def fixed_validation_fit_contract(stage: str, model_id: str, input_code: str, target: str) -> dict:
    """Return deterministic, outcome-free fit settings for E1/E2 frozen candidates."""
    if target not in E6_TARGET_LABELS:
        raise ValueError(f"unsupported fixed-fit target: {target}")
    labels = E6_TARGET_LABELS[target]
    if stage == "E1" and model_id == "B1" and input_code == "NONE":
        return {
            "stage": stage, "model_id": model_id, "input_code": input_code, "target": target,
            "algorithm": "empirical_class_frequency_prior", "class_labels": list(labels),
            "fit_scope": "Train labels only", "feature_scope": "none",
        }
    if stage == "E1" and model_id == "B2" and input_code == "C":
        from e1_data import CONTEXT_ALLOWLIST, CONTEXT_CATEGORICAL, CONTEXT_NUMERIC
        from e1_pipeline import LOGISTIC_CONFIG
        summary_path = Path(__file__).resolve().parents[1] / "reports/e1_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError("E1 B2 fixed-fit contract requires the audited reports/e1_summary.json")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "PASSED" or summary.get("synthetic") is not False:
            raise ValueError("E1 B2 fixed-fit contract requires the passed non-synthetic E1 schema audit")
        available = tuple(summary.get("available_context_features", ()))
        missing = tuple(summary.get("missing_context_features", ()))
        numeric = tuple(name for name in available if name in CONTEXT_NUMERIC)
        categorical = tuple(name for name in available if name in CONTEXT_CATEGORICAL)
        if (not available or len(numeric) + len(categorical) != len(available) or
            set(available) & set(missing) or set(available) | set(missing) != set(CONTEXT_ALLOWLIST) or
            available != numeric + categorical):
            raise ValueError("E1 summary context schema is incomplete or differs from the fixed allowlist")
        return {
            "stage": stage, "model_id": model_id, "input_code": input_code, "target": target,
            "algorithm": "numpy_batch_multinomial_logistic", "class_labels": list(labels),
            "solver": dict(LOGISTIC_CONFIG),
            "numeric_features": list(numeric),
            "categorical_features": list(categorical),
            "available_context_features": list(available),
            "unavailable_context_features": list(missing),
            "context_schema_source": "reports/e1_summary.json Train/Validation schema audit",
            "encoder_contract": "Train-only category levels and numeric median/IQR scaling",
            "fit_scope": "Train only",
        }
    if stage == "E2" and model_id.startswith("T") and input_code == "C+U+T_geometry":
        probabilities_available, model_config = _fixed_e2_estimator_contract(model_id, len(labels))
        return {
            "stage": stage, "model_id": model_id, "input_code": input_code, "target": target,
            "seed": 42, "class_labels": list(labels), "estimator": model_config,
            "probabilities_available": bool(probabilities_available),
            "preprocessing_contract": "E2 C/U/T_geometry builder; all learned imputation/scaling fit on Train only",
            "fit_scope": "Train only",
        }
    raise ValueError(f"no fixed validation fit contract for {stage}/{model_id}/{input_code}/{target}")


def _fixed_e2_estimator_contract(model_id: str, n_classes: int) -> tuple[bool, dict]:
    """Outcome-free E2 estimator metadata that does not import optional model packages."""
    configs = {
        "T01": (True, {"C": 1.0, "penalty": "l2", "solver": "lbfgs", "max_iter": 3000, "tol": 1e-5}),
        "T02": (True, {"C": 1.0, "l1_ratio": 0.5, "solver": "saga", "max_iter": 5000, "tol": 1e-4}),
        "T03": (False, {"alpha": 1.0}),
        "T04": (True, {"solver": "lsqr", "shrinkage": "auto"}),
        "T05": (True, {"var_smoothing": 1e-9}),
        "T06": (True, {"n_neighbors": 5, "weights": "distance"}),
        "T07": (False, {"C": 1.0, "max_iter": 20000, "tol": 1e-5}),
        "T08": (False, {"C": 1.0, "kernel": "rbf", "probability": False,
                        "reason": "avoid pitch-level internal calibration split"}),
        "T09": (True, {"n_estimators": 300, "min_samples_leaf": 3, "max_features": "sqrt",
                       "class_weight": "balanced_subsample", "n_jobs": 1}),
        "T10": (True, {"n_estimators": 300, "min_samples_leaf": 3, "max_features": "sqrt",
                       "class_weight": "balanced", "n_jobs": 1}),
        "T11": (True, {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 15,
                       "min_child_samples": 10, "n_jobs": 1}),
        "T13": (True, {"iterations": 250, "depth": 4, "learning_rate": 0.03,
                       "auto_class_weights": "Balanced", "thread_count": 1}),
        "T14": (True, {"hidden_layer_sizes": [32], "alpha": 1.0, "max_iter": 2000,
                       "early_stopping": False}),
    }
    if model_id == "T12":
        common = {"n_estimators": 250, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.8,
                  "colsample_bytree": 0.8, "reg_lambda": 1.0, "n_jobs": 1, "random_state": 42,
                  "verbosity": 0}
        objective = ({"objective": "multi:softprob", "num_class": n_classes, "eval_metric": "mlogloss"}
                     if n_classes > 2 else {"objective": "binary:logistic", "eval_metric": "logloss"})
        return True, common | objective
    if model_id not in configs:
        raise ValueError(f"unsupported E2 frozen estimator: {model_id}")
    available, config = configs[model_id]
    return available, dict(config)


def fixed_validation_fit_hash(stage: str, model_id: str, input_code: str, target: str) -> str:
    return fit_configuration_hash(fixed_validation_fit_contract(stage, model_id, input_code, target))


def fixed_candidate_fit_contract(stage: str, model_id: str, input_code: str, target: str) -> dict:
    """Canonical fixed settings for any E1–E5 condition, without fit outcomes or learned statistics."""
    if stage in {"E1", "E2"}:
        return fixed_validation_fit_contract(stage, model_id, input_code, target)
    if stage not in {"E3", "E4", "E5"} or target not in E6_TARGET_LABELS:
        raise ValueError(f"unsupported frozen fit condition: {stage}/{model_id}/{input_code}/{target}")
    import yaml
    config_path = Path(__file__).resolve().parents[1] / "configs/default.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    labels = list(E6_TARGET_LABELS[target])
    root = {"stage": stage, "model_id": model_id, "input_code": input_code, "target": target, "class_labels": labels}
    if stage == "E3":
        spec = config["e3"]
        if model_id not in {f"Q{index:02d}" for index in range(1, 11)} or input_code not in {"D", "D+"}:
            raise ValueError(f"unsupported E3 frozen fit condition: {model_id}/{input_code}")
        if model_id in {"Q01", "Q02", "Q03", "Q04"}:
            model_config = dict(spec[model_id])
        else:
            model_config = {
                **{key: value for key, value in spec["torch_models"].items() if not key.startswith("Q")},
                "architecture": spec["torch_models"][model_id],
            }
        input_contract = (
            "Train-template DTW-aligned geometry only; Train-only scaling and one shared geometry path"
            if input_code == "D" else
            "Same Train-template geometry path plus Train-standardized elapsed and duration channels"
        )
        return {
            **root, "seed": spec["fixed_seed"], "template": dict(spec["template"]),
            "model_config": model_config, "input_contract": input_contract,
            "input_channels": 17 if input_code == "D" else 19,
            "preprocessing_fit_scope": "Train only",
                **({"distance_backend": "numba_parallel"} if model_id == "Q01" else {}),
        }
    if stage == "E4":
        spec = config["e4"]
        if model_id not in set(spec["model_ids"]) or input_code not in {"D_matched", "R_no_time", "R_time"}:
            raise ValueError(f"unsupported E4 frozen fit condition: {model_id}/{input_code}")
        torch = config["e3"]["torch_models"]
        input_channels = 61 if input_code == "R_time" else 59
        return {
            **root, "seed": spec["fixed_seed"], "epochs": torch["fixed_epochs"],
            "batch_size": torch["batch_size"], "learning_rate": torch["learning_rate"],
            "hidden_channels": torch["hidden_channels"], "optimizer": torch["optimizer"],
            "class_weights": torch["class_weights"], "internal_validation_split": torch["internal_validation_split"],
            "validation_early_stopping": torch["validation_early_stopping"],
            "device": torch["device"], "num_threads": torch["num_threads"],
            "architecture": torch[model_id], "max_sequence_length": spec["max_sequence_length"],
            "representation": {"D_matched": "D", "R_no_time": "R", "R_time": "R"}[input_code],
            "time_features_included": input_code == "R_time",
            "template": dict(config["e3"]["template"]),
            "input_channels": input_channels,
            "geometry_contract": spec["matched_channels"]["geometry"],
            "mask_contract": spec["matched_channels"]["masks"],
            "time_channels": list(spec["R_time_channels"]) if input_code == "R_time" else [],
            "preprocessing_contract": dict(spec["preprocessor"]),
        }
    spec = config["e5"]
    supported = {"R_no_time", "R_time", "K_no_time", "K_time"}
    if model_id not in {*spec["model_ids"], "Q11"} or input_code not in supported:
        raise ValueError(f"unsupported E5 frozen fit condition: {model_id}/{input_code}")
    representation = "R" if input_code.startswith("R_") else "K"
    with_time = input_code.endswith("_time")
    input_channels = {"R_no_time": 78, "R_time": 80, "K_no_time": 85, "K_time": 87}[input_code]
    contract = {
        **root, "seed": config["e5"]["fixed_seed"], "representation": representation,
        "input_channels": input_channels, "time_channels": list(spec["time_ablation"]["channels"]) if with_time else [],
        "shared_masks": list(spec["representations"]["shared_masks"]),
        "architecture": config["e3"]["torch_models"][model_id] if model_id in {"Q06", "Q07"} else spec["Q11"]["architecture"],
        "max_sequence_length": spec["max_sequence_length"],
        "fixed_fit_budget": dict(spec["fixed_fit_budget"]),
        "preprocessing_contract": dict(spec["preprocessor"]),
    }
    if model_id == "Q11":
        if input_code != "K_time":
            raise ValueError("E5 Q11 is frozen only for its implemented K_time condition")
        contract["graph_contract"] = {
            "node_order": list(spec["Q11"]["node_order"]),
            "edges": [list(edge) for edge in spec["Q11"]["adjacency_edges"]],
            "policy": spec["Q11"]["adjacency_policy"],
        }
    return contract


def fixed_candidate_fit_hash(stage: str, model_id: str, input_code: str, target: str) -> str:
    return fit_configuration_hash(fixed_candidate_fit_contract(stage, model_id, input_code, target))


def validate_e1_e2_refit_settings(
    stage: str, model_id: str, input_code: str, target: str, settings: Mapping,
) -> str:
    """Validate returned E7 fit settings and return the comparable fixed-settings hash."""
    contract = fixed_validation_fit_contract(stage, model_id, input_code, target)
    if settings.get("model_id") != model_id or settings.get("input_code") != input_code:
        raise ValueError("E7 refit model/input settings differ from the frozen candidate")
    if stage == "E1" and model_id == "B1":
        if settings.get("algorithm") != contract["algorithm"] or settings.get("class_labels") != contract["class_labels"]:
            raise ValueError("E7 B1 prior implementation differs from the frozen fit contract")
        if settings.get("prior_fit_scope") != "combined Train+Validation labels":
            raise ValueError("E7 B1 prior must use the combined Train+Validation scope")
    elif stage == "E1" and model_id == "B2":
        if (settings.get("algorithm") != contract["algorithm"] or
            settings.get("class_labels") != contract["class_labels"] or
            settings.get("numeric_features") != contract["numeric_features"] or
            settings.get("categorical_features") != contract["categorical_features"] or
            settings.get("encoder_contract") != contract["encoder_contract"]):
            raise ValueError("E7 B2 context inputs/encoder differ from the frozen fit contract")
        if any(settings.get(key) != value for key, value in contract["solver"].items()):
            raise ValueError("E7 B2 solver settings differ from the frozen fit contract")
        if settings.get("encoder_fit_scope") != "combined Train+Validation only":
            raise ValueError("E7 B2 encoder must use combined Train+Validation only")
    elif stage == "E2":
        if (settings.get("estimator") != contract["estimator"] or settings.get("seed") != 42 or
            settings.get("class_labels") != contract["class_labels"]):
            raise ValueError("E7 E2 estimator settings differ from the frozen fit contract")
        if settings.get("fit_scope") != "combined Train+Validation only":
            raise ValueError("E7 E2 preprocessing/model must use combined Train+Validation only")
        preprocessing = settings.get("preprocessing")
        if (not isinstance(preprocessing, Mapping) or
            preprocessing.get("fit_scope") != "Train split only" or
            preprocessing.get("input_code") != input_code):
            raise ValueError("E7 E2 imputation/scaling must be refit on combined Train+Validation only")
        if input_code.startswith("C") and preprocessing.get("context_encoder_fit_scope") != "Train split only":
            raise ValueError("E7 E2 context encoding must be refit on combined Train+Validation only")
    return fit_configuration_hash(contract)


def validate_frozen_candidate_refit_settings(
    stage: str, model_id: str, input_code: str, target: str, settings: Mapping, expected_hash: str,
) -> str:
    """Compare actual E7 fixed settings to the E6 contract, including E3–E5 model families."""
    expected = fixed_candidate_fit_hash(stage, model_id, input_code, target)
    if not expected_hash or expected_hash != expected:
        raise ValueError(f"E7 {stage}/{model_id}/{input_code}/{target} frozen fit hash differs from its fixed contract")
    if stage in {"E1", "E2"}:
        actual = validate_e1_e2_refit_settings(stage, model_id, input_code, target, settings)
        if actual != expected:
            raise ValueError("E7 baseline/tabular fit hash differs from the E6 fixed contract")
        return actual

    if (settings.get("model_id") != model_id or settings.get("input_code") != input_code or
        settings.get("stage", stage) != stage or settings.get("target", target) != target):
        raise ValueError("E7 refit model/input settings differ from the frozen candidate")
    scope_values = [settings.get("template_fit_scope"), settings.get("preprocessor_fit_scope")]
    for scope in scope_values:
        if scope is None:
            continue
        if scope.get("split") != "train" or scope.get("evaluation_values_used") is True:
            raise ValueError("E7 feature/template statistics must be fit on combined Train+Validation only")

    model_fit = settings.get("model_fit") if isinstance(settings.get("model_fit"), Mapping) else {}
    actual = {**settings, **model_fit}
    if stage == "E3":
        contract = fixed_candidate_fit_contract(stage, model_id, input_code, target)
        if actual.get("seed") != contract["seed"]:
            raise ValueError("E7 E3 seed differs from the frozen fit contract")
        if actual.get("input_channels") != contract["input_channels"]:
            raise ValueError("E7 D/D+ feature channel count differs from the frozen representation")
        template = contract["template"]
        template_scope = settings.get("template_fit_scope", {})
        required_template_scope = {
            "split": "train", "template_length": template["length"],
            "dba_iterations": template["dba_iterations"],
            "medoid_candidate_count": template["medoid_candidate_count"],
            "window_fraction": template["geometry_path_window_fraction"],
            "evaluation_values_used": False,
        }
        if any(template_scope.get(key) != value for key, value in required_template_scope.items()):
            raise ValueError("E7 E3 Train template settings differ from the frozen contract")
        expected_template_settings = {
            "length": template["length"],
            "medoid_candidate_count": template["medoid_candidate_count"],
            "dba_iterations": template["dba_iterations"],
            "geometry_path_window_fraction": template["geometry_path_window_fraction"],
        }
        if settings.get("template_contract") != expected_template_settings:
            raise ValueError("E7 E3 template hyperparameters differ from the frozen contract")
        preprocessor_scope = settings.get("preprocessor_fit_scope", {})
        if (preprocessor_scope.get("split") != "train" or
            preprocessor_scope.get("representation") != input_code or
            preprocessor_scope.get("evaluation_values_used") is not False):
            raise ValueError("E7 E3 scaling/imputation scope differs from the frozen contract")
        if model_id == "Q01":
            model_config = contract["model_config"]
            matrix_shape = actual.get("distance_matrix_shape")
            if (actual.get("k") != model_config["k"] or
                actual.get("distance_backend") != contract["distance_backend"] or
                actual.get("distance_matrix_fit_scope") != "Train rows by Test columns" or
                not isinstance(matrix_shape, (list, tuple)) or len(matrix_shape) != 2 or
                matrix_shape[0] != settings.get("training_count") or
                matrix_shape[1] != settings.get("evaluation_count")):
                raise ValueError("E7 Q01 DTW-kNN settings differ from the frozen contract")
        elif model_id == "Q02":
            model_config = contract["model_config"]
            expected_values = {
                "pca_components": model_config["pca_components"],
                "pca_fit_scope": "Train only",
                "logistic_C": model_config["logistic_C"],
                "logistic_solver": model_config["logistic_solver"],
                "logistic_max_iter": model_config["logistic_max_iter"],
                "logistic_class_weight": model_config["logistic_class_weight"],
                "random_state": 42, "validation_used_for_fit": False,
            }
            if any(actual.get(key) != value for key, value in expected_values.items()):
                raise ValueError("E7 Q02 PCA/logistic settings differ from the frozen contract")
        elif model_id == "Q03":
            if actual.get("estimator") != "fixed probability-capable RandomForest; no internal CV":
                raise ValueError("E7 Q03 estimator differs from the frozen Shapelet contract")
            expected_shapelet = contract["model_config"]
            if actual.get("shapelet_config") != expected_shapelet:
                raise ValueError("E7 Q03 Shapelet/RandomForest parameters differ from the frozen contract")
        elif model_id == "Q04":
            if actual.get("estimator") != "fixed RidgeClassifier(alpha=1.0); probability/log loss unavailable":
                raise ValueError("E7 Q04 estimator differs from the frozen MiniRocket contract")
            expected_rocket = contract["model_config"]
            if actual.get("minirocket_config") != expected_rocket:
                raise ValueError("E7 Q04 MiniRocket/Ridge parameters differ from the frozen contract")
        else:
            torch_contract = contract["model_config"]
            required = {"seed": 42, "epochs": 20, "batch_size": 64, "hidden_channels": 16,
                        "optimizer": "Adam(lr=0.001)", "class_weights": "inverse-frequency from Train labels only",
                        "early_stopping": False, "validation_used_for_fit": False, "frame_masked_forward": True,
                        "internal_validation_split": False, "num_threads": 1, "device": "cpu"}
            required["epochs"] = torch_contract["fixed_epochs"]
            required["batch_size"] = torch_contract["batch_size"]
            required["hidden_channels"] = torch_contract["hidden_channels"]
            required["optimizer"] = f"Adam(lr={torch_contract['learning_rate']})"
            architecture = contract["model_config"]["architecture"]
            if (any(actual.get(key) != value for key, value in required.items()) or
                settings.get("architecture_id") != model_id or settings.get("architecture_contract") != architecture or
                not actual.get("model_parameter_count")):
                raise ValueError("E7 E3 neural fit differs from the frozen architecture/seed/budget contract")
    else:
        contract = fixed_candidate_fit_contract(stage, model_id, input_code, target)
        expected_channels = contract["input_channels"]
        if actual.get("input_channels") != expected_channels:
            raise ValueError(f"E7 {stage} channel count differs from the frozen representation")
        if not actual.get("input_feature_names") or len(actual["input_feature_names"]) != expected_channels:
            raise ValueError(f"E7 {stage} channel names differ from the frozen schema")
        if settings.get("seed") != contract["seed"]:
            raise ValueError(f"E7 {stage} seed differs from the frozen fit contract")
        fit_budget = contract.get("fixed_fit_budget", {})
        required = {"seed": contract["seed"], "epochs": fit_budget.get("epochs", contract.get("epochs")),
                    "batch_size": fit_budget.get("batch_size", contract.get("batch_size")),
                    "learning_rate": fit_budget.get("learning_rate", contract.get("learning_rate")),
                    "hidden_channels": fit_budget.get("hidden_channels", contract.get("hidden_channels")),
                    "class_weights": "inverse-frequency from Train labels only",
                    "validation_used_for_fit": False, "early_stopping": False}
        expected_optimizer = fit_budget.get("optimizer", contract.get("optimizer"))
        optimizer = (
            "Adam" if model_id == "Q11" else f"Adam(lr={required['learning_rate']})"
        ) if expected_optimizer == "Adam" else f"Adam(lr={required['learning_rate']})"
        required["optimizer"] = optimizer
        mismatches = {key: {"actual": actual.get(key), "expected": value}
                      for key, value in required.items() if actual.get(key) != value}
        other_mismatches = {
            "internal_validation_split": (settings.get("internal_validation_split"), False),
            "device": (settings.get("device"), fit_budget.get("device", "cpu")),
            "num_threads": (settings.get("num_threads"), fit_budget.get("num_threads", 1)),
            "architecture_id": (settings.get("architecture_id"), model_id),
            "architecture_contract": (settings.get("architecture_contract"), contract["architecture"]),
            "representation": (settings.get("representation"), contract.get("representation", "D")),
            "time_features_included": (settings.get("time_features_included"), bool(contract.get("time_channels"))),
            "max_sequence_length": (settings.get("max_sequence_length"), contract.get("max_sequence_length", 32)),
        }
        other_mismatches = {key: pair for key, pair in other_mismatches.items() if pair[0] != pair[1]}
        if mismatches or other_mismatches or not actual.get("model_parameter_count"):
            raise ValueError(
                f"E7 {stage} estimator/seed/budget differs from the frozen fit contract: "
                f"settings={mismatches}, contract={other_mismatches}, "
                f"model_parameter_count={actual.get('model_parameter_count')}"
            )
        if stage == "E4":
            names = tuple(settings["input_feature_names"])
            geometry_names = tuple(settings.get("geometry_channel_names", ()))
            joint_names = tuple(settings.get("joint_names", ()))
            expected_names = (
                *geometry_names,
                *(('elapsed_seconds', 'delta_t_seconds') if contract["time_features_included"] else ()),
                *(f"valid:{name}" for name in joint_names),
                *(f"interpolated:{name}" for name in joint_names),
                *(f"geometry_observed:{name}" for name in geometry_names),
                "padding_mask",
            )
            if (len(geometry_names) != 17 or joint_names != ROLE_JOINTS or names != expected_names):
                raise ValueError("E7 E4 input channel names differ from the matched geometry/mask schema")
            if input_code == "D_matched":
                template = contract["template"]
                expected_template = {
                    "length": template["length"],
                    "medoid_candidate_count": template["medoid_candidate_count"],
                    "dba_iterations": template["dba_iterations"],
                    "geometry_path_window_fraction": template["geometry_path_window_fraction"],
                }
                template_scope = settings.get("template_fit_scope", {})
                if (settings.get("template_contract") != expected_template or
                    template_scope.get("split") != "train" or
                    template_scope.get("template_length") != template["length"] or
                    template_scope.get("dba_iterations") != template["dba_iterations"] or
                    template_scope.get("medoid_candidate_count") != template["medoid_candidate_count"] or
                    template_scope.get("window_fraction") != template["geometry_path_window_fraction"] or
                    template_scope.get("evaluation_values_used") is not False):
                    raise ValueError("E7 E4 matched D template settings differ from the Train-only contract")
        else:
            names = tuple(settings["input_feature_names"])
            representation = contract["representation"]
            geometry_names = tuple(settings.get("geometry_channel_names", ()))
            joint_names = tuple(settings.get("joint_names", ()))
            pose_names = (
                tuple(f"{joint}:{axis}" for joint in ROLE_JOINTS for axis in ("x", "y"))
                if representation == "K" else geometry_names
            )
            expected_names = (
                *pose_names,
                *(('elapsed_seconds', 'delta_t_seconds') if contract["time_channels"] else ()),
                *(f"confidence:{joint}" for joint in ROLE_JOINTS),
                *(f"valid:{joint}" for joint in ROLE_JOINTS),
                *(f"interpolated:{joint}" for joint in ROLE_JOINTS),
                *(f"observed:{joint}" for joint in ROLE_JOINTS),
                *(f"confidence_observed:{joint}" for joint in ROLE_JOINTS),
                "padding_mask",
            )
            expected_geometry_count = 17 if representation == "R" else 24
            if (joint_names != ROLE_JOINTS or
                (representation == "R" and len(geometry_names) != expected_geometry_count) or
                names != expected_names):
                raise ValueError("E7 E5 input channel names differ from the frozen R/K mask/time schema")
        if model_id == "Q11":
            graph = fixed_candidate_fit_contract(stage, model_id, input_code, target)["graph_contract"]
            if (actual.get("graph_node_order") != graph["node_order"] or
                actual.get("graph_edges") != graph["edges"] or actual.get("self_loops") is not True or
                actual.get("symmetric_adjacency") is not True or
                actual.get("masked_invalid_nodes_and_padded_frames") is not True):
                raise ValueError("E7 Q11 graph contract differs from the frozen role-joint adjacency")
    return expected


def _rank_key(candidate: Mapping, runtime: Mapping) -> tuple:
    log_loss = candidate.get("log_loss")
    fit = runtime.get("fit_seconds")
    params = runtime.get("parameter_count")
    return (
        -float(candidate["macro_f1"]),
        float(log_loss) if log_loss is not None else float("inf"),
        float(fit) if fit is not None else float("inf"),
        int(params) if params is not None else 2**63 - 1,
        str(candidate["model_id"]), str(candidate["input_code"]),
    )


def _rank_rows(candidates: Sequence[dict], runtime_lookup: Mapping[tuple, dict]) -> list[dict]:
    output = []
    for target in E6_TARGET_LABELS:
        subset = [dict(row) for row in candidates if row["target"] == target]
        subset.sort(key=lambda row: _rank_key(
            row, runtime_lookup.get((row["stage"], row["model_id"], row["input_code"], target), {}),
        ))
        for rank, row in enumerate(subset, start=1):
            row["rank"] = rank
            info = runtime_lookup.get((row["stage"], row["model_id"], row["input_code"], target), {})
            row["fit_seconds"] = info.get("fit_seconds")
            row["parameter_count"] = info.get("parameter_count")
            output.append(row)
    return output


def _best(candidates: Sequence[dict], runtime_lookup: Mapping[tuple, dict]) -> dict:
    if not candidates:
        raise ValueError("E6 selection track has no completed candidate")
    return min(candidates, key=lambda row: _rank_key(
        row, runtime_lookup.get((row["stage"], row["model_id"], row["input_code"], row["target"]), {}),
    ))


def _pair_winner(
    candidates: Sequence[dict], metrics_lookup: Mapping[tuple, dict], runtime_lookup: Mapping[tuple, dict],
    *, target: str, left_input: str, right_input: str,
) -> tuple[dict, dict, dict]:
    choices = []
    for model_id in sorted({row["model_id"] for row in candidates}):
        by_input = {row["input_code"]: row for row in candidates if row["model_id"] == model_id}
        if left_input not in by_input or right_input not in by_input:
            continue
        left, right = by_input[left_input], by_input[right_input]
        left_key = (left["stage"], model_id, left_input, target)
        right_key = (right["stage"], model_id, right_input, target)
        lm, rm = metrics_lookup.get(left_key), metrics_lookup.get(right_key)
        if lm is None or rm is None:
            continue
        mean_f1 = (float(lm["macro_f1"]) + float(rm["macro_f1"])) / 2.0
        mean_loss = None if lm["log_loss"] is None or rm["log_loss"] is None else (lm["log_loss"] + rm["log_loss"]) / 2.0
        runtime_left = runtime_lookup.get(left_key, {}).get("fit_seconds")
        runtime_right = runtime_lookup.get(right_key, {}).get("fit_seconds")
        total_runtime = None if runtime_left is None or runtime_right is None else runtime_left + runtime_right
        param_left = runtime_lookup.get(left_key, {}).get("parameter_count")
        param_right = runtime_lookup.get(right_key, {}).get("parameter_count")
        total_params = None if param_left is None or param_right is None else param_left + param_right
        choices.append({
            "model_id": model_id, "stage": left["stage"], "left": left, "right": right,
            "mean_pair_macro_f1": mean_f1, "mean_pair_log_loss": mean_loss,
            "runtime": total_runtime, "parameters": total_params,
        })
    if not choices:
        raise ValueError(f"E6 has no complete companion pair for {left_input}/{right_input}/{target}")
    choices.sort(key=lambda row: (
        -row["mean_pair_macro_f1"],
        row["mean_pair_log_loss"] if row["mean_pair_log_loss"] is not None else float("inf"),
        row["runtime"] if row["runtime"] is not None else float("inf"),
        row["parameters"] if row["parameters"] is not None else 2**63 - 1,
        row["model_id"],
    ))
    return choices[0]["left"], choices[0]["right"], choices[0]


def _qc_transform(train_records: Sequence[Mapping], evaluation_records: Sequence[Mapping], *, max_length: int = E6_MAX_LENGTH):
    """Build QC-only and padding-only sequence inputs without pose or time channels."""
    def raw_features(record):
        confidence = np.asarray(record["joint_confidence"], dtype=np.float64)
        valid = np.asarray(record["joint_valid_mask"], dtype=bool)
        interpolated = np.asarray(record["joint_interpolated_mask"], dtype=bool)
        observed = np.asarray(record["joint_observed_mask"], dtype=bool)
        confidence_observed = np.asarray(record["confidence_observed_mask"], dtype=bool)
        length = len(record["geometry"])
        if tuple(record.get("joint_names", ())) != ROLE_JOINTS:
            raise ValueError("E6 QC baseline requires the verified role-joint order")
        if confidence.shape != (length, len(ROLE_JOINTS)) or any(mask.shape != (length, len(ROLE_JOINTS)) for mask in (valid, interpolated, observed, confidence_observed)):
            raise ValueError("E6 QC baseline requires 12 role-joint confidence/mask channels per prefix")
        if length > max_length:
            raise ValueError("E6 QC prefix exceeds the fixed padded maximum; truncation is forbidden")
        masks = np.column_stack((valid, interpolated, observed, confidence_observed)).astype(np.float32)
        return confidence, masks, length

    train_raw = [raw_features(row) for row in train_records]
    confidence = np.concatenate([np.where(np.isfinite(item[0]), item[0], np.nan) for item in train_raw], axis=0)
    center = np.nanmedian(confidence, axis=0)
    quantiles = np.nanquantile(confidence, (0.25, 0.75), axis=0)
    scale = quantiles[1] - quantiles[0]
    center[~np.isfinite(center)] = 0.0
    scale[~np.isfinite(scale) | (scale <= 1e-8)] = 1.0

    def build(records, input_code):
        feature_count = 61 if input_code == "QC_only" else 1
        matrix = np.zeros((len(records), max_length, feature_count), dtype=np.float32)
        frame_mask = np.zeros((len(records), max_length), dtype=bool)
        for index, record in enumerate(records):
            raw_confidence, masks, length = raw_features(record)
            frame_mask[index, :length] = True
            if input_code == "QC_only":
                filled = np.where(np.isfinite(raw_confidence), raw_confidence, center)
                scaled = ((filled - center) / scale).astype(np.float32)
                matrix[index, :length] = np.column_stack((scaled, masks, np.ones(length, dtype=np.float32)))
            else:
                matrix[index, :length, 0] = 1.0  # valid-frame/padding indicator only
        return matrix, frame_mask

    result = {}
    for input_code in ("QC_only", "padding_only"):
        result[input_code] = (build(train_records, input_code), build(evaluation_records, input_code))
    names = {
        "QC_only": [*[f"confidence:{joint}" for joint in ROLE_JOINTS],
                    *[f"valid:{joint}" for joint in ROLE_JOINTS],
                    *[f"interpolated:{joint}" for joint in ROLE_JOINTS],
                    *[f"source_observed:{joint}" for joint in ROLE_JOINTS],
                    *[f"confidence_observed:{joint}" for joint in ROLE_JOINTS], "valid_frame_indicator"],
        "padding_only": ["valid_frame_indicator"],
    }
    return result, names, {
        "confidence_center": center.tolist(), "confidence_iqr": scale.tolist(),
        "confidence_fit_scope": "Train frames only; median/IQR; NaN imputation uses Train median",
        "contains_pose_coordinates": False, "contains_geometry": False, "contains_time": False,
        "frame_mask_used_by_model": True, "max_sequence_length": max_length,
    }


def fit_qc_padding_diagnostics(data, reports: Path) -> dict:
    train = sorted((row for row in data.records if row["split"] == "train"), key=lambda row: row["pitch_uid"])
    validation = sorted((row for row in data.records if row["split"] == "validation"), key=lambda row: row["pitch_uid"])
    inputs, input_names, preprocessing = _qc_transform(train, validation)
    metrics, predictions, fits, losses = [], [], [], []
    for input_code in ("QC_only", "padding_only"):
        ((x_train, train_mask), (x_val, val_mask)) = inputs[input_code]
        for target in ("zone_id", "outside"):
            seed, start = 42, time.perf_counter()
            y_train = np.asarray([row[target] for row in train], dtype=np.int64)
            y_val = np.asarray([row[target] for row in validation], dtype=np.int64)
            prediction, probabilities, fitted = _fit_torch_model(
                "Q06", x_train, y_train, x_val, len(TARGET_LABELS[target]),
                train_frame_mask=train_mask, validation_frame_mask=val_mask, seed=seed,
            )
            metric = classification_metrics(y_val, prediction, probabilities, labels=TARGET_LABELS[target], probabilities_available=True)
            config = {
                **preprocessing, "stage": "E6", "model_id": "Q06", "input_code": input_code,
                "target": target, "seed": seed, "epochs": 20, "batch_size": 64,
                "learning_rate": 0.001, "optimizer": "Adam", "frame_mask_used": True,
                "input_feature_names": input_names[input_code], "input_channels": int(x_train.shape[2]),
                "validation_used_for_fit": False, "internal_validation_split": False,
                **fitted,
            }
            config_json = json.dumps(config, sort_keys=True, ensure_ascii=False)
            config_hash = hashlib.sha256(config_json.encode()).hexdigest()
            fit_hash = fit_configuration_hash(config)
            metrics.append({
                "stage": "E6", "model_id": "Q06", "input_code": input_code, "target": target,
                "split": "validation", "cohort_id": "fs_prefix_common", "n_train": len(train),
                "n_validation": len(validation), "n_test": 0, "support": metric["support"],
                "accuracy": metric["accuracy"], "macro_f1": metric["macro_f1"],
                "balanced_accuracy": metric["balanced_accuracy"], "log_loss": metric["log_loss"],
                "probabilities_available": True, "metric_status": "DONE",
                "feature_count": int(x_train.shape[2]), "parameter_count": fitted["model_parameter_count"],
                "config_hash": config_hash, "fit_config_hash": fit_hash,
            })
            for index, record in enumerate(validation):
                output = {
                    "stage": "E6", "model_id": "Q06", "input_code": input_code, "target": target,
                    "seed": seed, "pitch_uid": record["pitch_uid"], "game_pk": record["game_pk"],
                    "y_true": int(y_val[index]), "y_pred": int(prediction[index]),
                }
                output.update({f"probability_{column}": float(probabilities[index, column]) for column in range(probabilities.shape[1])})
                predictions.append(output)
            for epoch, loss in enumerate(fitted["epoch_train_losses"], 1):
                losses.append({"stage": "E6", "model_id": "Q06", "input_code": input_code, "target": target,
                               "seed": seed, "epoch": epoch, "train_loss": loss,
                               "config_hash": config_hash, "fit_config_hash": fit_hash})
            fits.append({
                "stage": "E6", "model_id": "Q06", "input_code": input_code, "target": target,
                "seed": seed, "status": "DONE", "attempt_count": 1,
                "fit_seconds": time.perf_counter() - start,
                "config_json": config_json, "exception_type": "", "error": "",
                "fit_config_hash": fit_hash,
            })
    return {"metrics": metrics, "predictions": predictions, "fit_log": fits, "training_loss": losses,
            "input_channels": {key: len(value) for key, value in input_names.items()}, "preprocessing": preprocessing}


def _seed_stability(data, reports: Path, validation_prediction_rows: Sequence[Mapping], allowed_ids: set[str]) -> dict:
    train = sorted((row for row in data.records if row["split"] == "train"), key=lambda row: row["pitch_uid"])
    validation = sorted((row for row in data.records if row["split"] == "validation"), key=lambda row: row["pitch_uid"])
    metrics_rows = _read_csv(Path(reports) / "e5_metrics.csv")
    e5_predictions = [row for row in validation_prediction_rows if row["stage"] == "E5"]
    base_metrics = {}
    for row in metrics_rows:
        if row["model_id"] in E6_SEED_CANDIDATE_MODELS and row["input_code"] in E6_SEED_CANDIDATE_INPUTS and row["split"] == "validation":
            base_metrics[(row["model_id"], row["input_code"], row["target"])] = row
    selected = {}
    for target in E6_TARGET_LABELS:
        candidates = []
        for (model_id, input_code, current_target), raw_metric in base_metrics.items():
            if current_target != target:
                continue
            subset = select_condition_rows(e5_predictions, stage="E5", model_id=model_id, input_code=input_code, target=target)
            metric = _predictor_metrics(subset, target=target, allowed_ids=allowed_ids)
            candidates.append({
                "stage": "E5", "model_id": model_id, "input_code": input_code, "target": target,
                **metric,
            })
        winner = _best(candidates, {})
        selected[target] = winner

    preprocessors = {}
    prepared = {}
    for representation in ("R", "K"):
        for has_time in (False, True):
            input_code = f"{representation}_{'time' if has_time else 'no_time'}"
            preprocessor = fit_train_e5_preprocessor(
                train, representation=representation, include_time_features=has_time, max_length=E6_MAX_LENGTH,
            )
            train_x, train_mask, _ = transform_e5_records(preprocessor, train)
            val_x, val_mask, _ = transform_e5_records(preprocessor, validation)
            preprocessors[input_code] = preprocessor
            prepared[input_code] = (train_x, train_mask, val_x, val_mask)

    seeds = []
    seed_predictions = []
    seed_losses = []
    seed_fits = []
    baseline_predictions = [row for row in validation_prediction_rows if row["stage"] == "E1" and row["model_id"] == "B1" and row["input_code"] == "NONE"]
    for target, winner in selected.items():
        condition_rows = select_condition_rows(
            e5_predictions, stage="E5", model_id=winner["model_id"], input_code=winner["input_code"], target=target,
        )
        condition_rows = sorted((row for row in condition_rows if row["pitch_uid"] in allowed_ids), key=lambda row: row["pitch_uid"])
        base_by_id = {row["pitch_uid"]: row for row in condition_rows}
        b1_rows = [row for row in baseline_predictions if row["target"] == target and row["pitch_uid"] in allowed_ids]
        b1_by_id = {row["pitch_uid"]: row for row in b1_rows}
        if set(base_by_id) != set(b1_by_id):
            raise ValueError("E6 seed diagnostic baseline and candidate do not share the common pitches")
        y_b1 = _metric(sorted(b1_rows, key=lambda row: row["pitch_uid"]), target)
        preprocessor = preprocessors[winner["input_code"]]
        train_x, train_mask, val_x, val_mask = prepared[winner["input_code"]]
        y_train = np.asarray([row[target] for row in train], dtype=np.int64)
        y_validation = np.asarray([row[target] for row in validation], dtype=np.int64)
        for seed in E6_SEEDS:
            started = time.perf_counter()
            if seed == 42:
                rows = sorted(condition_rows, key=lambda row: row["pitch_uid"])
                pred = np.asarray([row["y_pred"] for row in rows], dtype=np.int64)
                probability = np.asarray([row["probabilities"] for row in rows], dtype=np.float64)
                fitted = {"epoch_train_losses": [
                    float(loss_row["train_loss"]) for loss_row in _read_csv(Path(reports) / "e5_training_loss.csv")
                    if loss_row["model_id"] == winner["model_id"] and loss_row["input_code"] == winner["input_code"]
                    and loss_row["target"] == target and int(loss_row["seed"]) == 42
                ]}
                source = "existing E5 seed-42 fit"
                base_config_hash = next((row["config_hash"] for row in metrics_rows
                    if row["model_id"] == winner["model_id"] and row["input_code"] == winner["input_code"]
                    and row["target"] == target and row["split"] == "validation"), "")
                base_fit_hash = next((row.get("fit_config_hash", "") for row in metrics_rows
                    if row["model_id"] == winner["model_id"] and row["input_code"] == winner["input_code"]
                    and row["target"] == target and row["split"] == "validation"), "")
                for epoch, loss in enumerate(fitted["epoch_train_losses"], 1):
                    seed_losses.append({
                        "stage": "E6", "model_id": winner["model_id"], "input_code": winner["input_code"],
                        "target": target, "seed": seed, "epoch": epoch, "train_loss": loss,
                        "config_hash": base_config_hash, "fit_config_hash": base_fit_hash,
                    })
            else:
                pred, probability, fitted = _fit_torch_model(
                    winner["model_id"], train_x, y_train, val_x, len(TARGET_LABELS[target]),
                    train_frame_mask=train_mask, validation_frame_mask=val_mask, seed=seed,
                )
                source = "E6 fixed-setting additional-seed refit"
            metric = classification_metrics(
                y_validation, pred, probability, labels=TARGET_LABELS[target], probabilities_available=True,
            )
            seed_metric = {
                "stage": "E6", "selection_type": "posthoc_E5_best_per_target", "model_id": winner["model_id"],
                "input_code": winner["input_code"], "target": target, "seed": seed,
                "split": "validation", "support": metric["support"], "n_validation_games": len({row["game_pk"] for row in validation}),
                "macro_f1": metric["macro_f1"], "log_loss": metric["log_loss"],
                "delta_macro_f1_vs_frequency_prior": metric["macro_f1"] - y_b1["macro_f1"],
                "delta_log_loss_vs_frequency_prior": metric["log_loss"] - y_b1["log_loss"],
                "primary_direction_vs_frequency_prior": (
                    "positive" if metric["macro_f1"] > y_b1["macro_f1"] else "negative" if metric["macro_f1"] < y_b1["macro_f1"] else "tie"
                ),
                "source": source, "config_hash_seed_42": next((row["config_hash"] for row in metrics_rows
                    if row["model_id"] == winner["model_id"] and row["input_code"] == winner["input_code"]
                    and row["target"] == target and row["split"] == "validation"), ""),
                "fit_config_hash_seed_42": next((row.get("fit_config_hash", "") for row in metrics_rows
                    if row["model_id"] == winner["model_id"] and row["input_code"] == winner["input_code"]
                    and row["target"] == target and row["split"] == "validation"), ""),
            }
            seeds.append(seed_metric)
            if seed != 42:
                config = {
                    "model_id": winner["model_id"], "input_code": winner["input_code"], "target": target,
                    "seed": seed, "epochs": 20, "batch_size": 64, "learning_rate": 0.001,
                    "optimizer": "Adam", "train_only_preprocessor": dict(preprocessor.fit_scope),
                    "validation_used_for_fit": False, "internal_validation_split": False,
                    "early_stopping": False, **fitted,
                }
                config_json = json.dumps(config, sort_keys=True, ensure_ascii=False)
                config_hash = hashlib.sha256(config_json.encode()).hexdigest()
                fit_hash = fit_configuration_hash(config)
                seed_fits.append({
                    "stage": "E6", "model_id": winner["model_id"], "input_code": winner["input_code"],
                    "target": target, "seed": seed, "status": "DONE", "attempt_count": 1,
                    "fit_seconds": time.perf_counter() - started, "config_json": config_json,
                    "exception_type": "", "error": "",
                    "fit_config_hash": fit_hash,
                })
                for epoch, loss in enumerate(fitted["epoch_train_losses"], 1):
                    seed_losses.append({
                        "stage": "E6", "model_id": winner["model_id"], "input_code": winner["input_code"],
                        "target": target, "seed": seed, "epoch": epoch, "train_loss": loss,
                        "config_hash": config_hash, "fit_config_hash": fit_hash,
                    })
            for index, record in enumerate(validation):
                if record["pitch_uid"] not in allowed_ids:
                    continue
                output = {
                    "stage": "E6", "model_id": winner["model_id"], "input_code": winner["input_code"],
                    "target": target, "seed": seed, "pitch_uid": record["pitch_uid"], "game_pk": record["game_pk"],
                    "y_true": int(y_validation[index]), "y_pred": int(pred[index]),
                }
                output.update({f"probability_{column}": float(probability[index, column]) for column in range(probability.shape[1])})
                seed_predictions.append(output)
    return {"selected_candidates": selected, "metrics": seeds, "predictions": seed_predictions,
            "training_loss": seed_losses, "fit_log": seed_fits}


def _condition_metrics_lookup(metrics_rows: Sequence[Mapping]) -> dict[tuple, dict]:
    return {(row["stage"], row["model_id"], row["input_code"], row["target"]): dict(row) for row in metrics_rows}


def _append_e7_selection(
    *, target: str, metrics_lookup: Mapping[tuple, dict], runtime_lookup: Mapping[tuple, dict],
    metric_candidates: Sequence[dict],
) -> tuple[list[dict], list[dict], dict]:
    frozen: dict[tuple, dict] = {}
    pair_winners: dict[str, dict] = {}

    def add_condition(metric_row: Mapping, role: str, pair_id: str = ""):
        condition = (metric_row["stage"], metric_row["model_id"], metric_row["input_code"], target)
        output = frozen.setdefault(condition, {
            "stage": metric_row["stage"], "model_id": metric_row["model_id"],
            "input_code": metric_row["input_code"], "target": target, "roles": [], "paired_set_ids": [],
            "validation_macro_f1": metric_row["macro_f1"], "validation_log_loss": metric_row["log_loss"],
            "delta_macro_f1_vs_B1": metric_row.get("delta_macro_f1_vs_B1"),
            "delta_macro_f1_vs_B2_context": metric_row.get("delta_macro_f1_vs_B2_context"),
            "delta_log_loss_vs_B1": metric_row.get("delta_log_loss_vs_B1"),
            "delta_log_loss_vs_B2_context": metric_row.get("delta_log_loss_vs_B2_context"),
            "validation_support": metric_row["n_common_pitches"], "validation_games": metric_row["n_validation_games"],
        })
        if role not in output["roles"]:
            output["roles"].append(role)
        if pair_id and pair_id not in output["paired_set_ids"]:
            output["paired_set_ids"].append(pair_id)

    for stage, model, input_code, role in (
        ("E1", "B1", "NONE", "frequency_prior_baseline"),
        ("E1", "B2", "C", "context_only_baseline"),
    ):
        key = (stage, model, input_code, target)
        if key not in metrics_lookup:
            raise ValueError(f"E6 final selection is missing required baseline {key}")
        add_condition(metrics_lookup[key], role)

    tabular = [row for row in metric_candidates if row["target"] == target and row["stage"] == "E2"
               and row["model_id"].startswith("T") and row["input_code"] == "C+U+T_geometry"]
    best_tabular = _best(tabular, runtime_lookup)
    add_condition(best_tabular, "tabular_track_winner")

    aligned_sequence = [row for row in metric_candidates if row["target"] == target and row["stage"] == "E3"
                        and row["model_id"].startswith("Q") and row["input_code"] == "D+"]
    best_aligned_sequence = _best(aligned_sequence, runtime_lookup)
    add_condition(best_aligned_sequence, "aligned_sequence_Dplus_track_winner")

    original_time = [row for row in metric_candidates if row["target"] == target and (
        (row["stage"] == "E4" and row["model_id"] in {"Q05", "Q06", "Q07", "Q08"} and row["input_code"] == "R_time")
        or (row["stage"] == "E5" and row["model_id"] in {"Q06", "Q07", "Q11"} and row["input_code"] == "K_time")
    )]
    best_original_time = _best(original_time, runtime_lookup)
    add_condition(best_original_time, "original_time_RK_track_winner")

    pair_specs = (
        ("P05", "E3", [f"Q{index:02d}" for index in range(1, 11)], "D", "D+"),
        ("P06", "E4", [f"Q{index:02d}" for index in range(5, 9)], "D_matched", "R_time"),
        ("P07", "E5", ["Q06", "Q07"], "R_time", "K_time"),
    )
    for pair_id, stage, models, left_code, right_code in pair_specs:
        candidates = [row for row in metric_candidates if row["target"] == target and row["stage"] == stage
                      and row["model_id"] in models and row["input_code"] in {left_code, right_code}]
        left, right, selection = _pair_winner(
            candidates, metrics_lookup, runtime_lookup, target=target,
            left_input=left_code, right_input=right_code,
        )
        pair_winners[pair_id] = {
            "stage": stage, "model_id": selection["model_id"], "left_input": left_code,
            "right_input": right_code, "selection_score_mean_macro_f1": selection["mean_pair_macro_f1"],
        }
        add_condition(left, f"{pair_id}_left", pair_id)
        add_condition(right, f"{pair_id}_right", pair_id)
    output_rows = []
    for row in frozen.values():
        row["roles"] = ";".join(row["roles"])
        row["paired_set_ids"] = ";".join(row["paired_set_ids"])
        row["config_hash"] = metrics_lookup[(row["stage"], row["model_id"], row["input_code"], target)].get("config_hash", "")
        row["fit_config_hash"] = metrics_lookup[(row["stage"], row["model_id"], row["input_code"], target)].get("fit_config_hash", "")
        row["fit_seconds"] = runtime_lookup.get((row["stage"], row["model_id"], row["input_code"], target), {}).get("fit_seconds")
        row["parameter_count"] = runtime_lookup.get((row["stage"], row["model_id"], row["input_code"], target), {}).get("parameter_count")
        output_rows.append(row)
    return output_rows, list(pair_winners.values()), pair_winners


def run_e6(data, reports: Path, *, selection_rules: Mapping, config: Mapping, input_hashes: Mapping) -> dict:
    """Analyze all seven required comparisons, diagnostics, and freeze E7 candidates."""
    reports = Path(reports)
    if data.test_target_values_parsed != 0:
        raise ValueError("E6 refuses to run after any Test target values were parsed")
    if any(row.get("split") not in {"train", "validation"} for row in data.records):
        raise ValueError("E6 records must contain Train/Validation only")
    rows = load_validation_predictions(reports)
    allowed_ids = {target: common_pitch_ids(rows, target=target) for target in E6_TARGET_LABELS}
    for target, ids in allowed_ids.items():
        games = {row["game_pk"] for row in rows if row["target"] == target and row["pitch_uid"] in ids}
        expected_pitches = int(config.get("expected_common_validation_pitches", 211))
        expected_games = int(config.get("expected_common_validation_games", 10))
        if len(ids) != expected_pitches or len(games) != expected_games:
            raise ValueError(f"E6 common cohort differs for {target}: {len(ids)} pitches/{len(games)} games")
    metrics_candidates = _all_candidate_metrics(rows, allowed_ids)
    source_metric_lookup = _lookup_source_metric_metadata(reports)
    baseline_lookup = {
        (row["stage"], row["model_id"], row["input_code"], row["target"]): row
        for row in metrics_candidates
    }
    for item in metrics_candidates:
        source_metric = source_metric_lookup.get((item["stage"], item["model_id"], item["input_code"], item["target"]), {})
        item["config_hash"] = source_metric.get("config_hash", "")
        item["fit_config_hash"] = source_metric.get("fit_config_hash", "")
        if item["stage"] in {"E3", "E4", "E5"}:
            item["fit_config_hash"] = fixed_candidate_fit_hash(
                item["stage"], item["model_id"], item["input_code"], item["target"],
            )
        item["feature_count"] = source_metric.get("feature_count")
        if source_metric.get("parameter_count") is not None:
            item["parameter_count"] = source_metric["parameter_count"]
        prior = baseline_lookup[("E1", "B1", "NONE", item["target"])]
        context = baseline_lookup[("E1", "B2", "C", item["target"])]
        item["delta_macro_f1_vs_B1"] = float(item["macro_f1"]) - float(prior["macro_f1"])
        item["delta_macro_f1_vs_B2_context"] = float(item["macro_f1"]) - float(context["macro_f1"])
        item["delta_log_loss_vs_B1"] = (
            None if item["log_loss"] is None or prior["log_loss"] is None
            else float(item["log_loss"]) - float(prior["log_loss"])
        )
        item["delta_log_loss_vs_B2_context"] = (
            None if item["log_loss"] is None or context["log_loss"] is None
            else float(item["log_loss"]) - float(context["log_loss"])
        )
    runtime_lookup = _lookup_runtime_and_params(reports)
    # Attach model-size/runtime evidence only when the source records it.
    for item in metrics_candidates:
        info = runtime_lookup.get((item["stage"], item["model_id"], item["input_code"], item["target"]), {})
        item["fit_seconds"] = info.get("fit_seconds")
        item["parameter_count"] = info.get("parameter_count")
    ranked = []
    for target in E6_TARGET_LABELS:
        tabular = [row for row in metrics_candidates if row["target"] == target and row["stage"] == "E2"
                   and row["model_id"].startswith("T") and row["input_code"] == "C+U+T_geometry"]
        dtw = [row for row in metrics_candidates if row["target"] == target and row["stage"] == "E3"
               and row["model_id"].startswith("Q") and row["input_code"] == "D+"]
        realtime = [row for row in metrics_candidates if row["target"] == target and (
            (row["stage"] == "E4" and row["model_id"] in {"Q05", "Q06", "Q07", "Q08"} and row["input_code"] == "R_time")
            or (row["stage"] == "E5" and row["model_id"] in {"Q06", "Q07", "Q11"} and row["input_code"] == "K_time")
        )]
        ranked.extend({**row, "track": "tabular_C+U+T_geometry"} for row in _rank_rows(tabular, runtime_lookup))
        ranked.extend({**row, "track": "aligned_sequence_D+"} for row in _rank_rows(dtw, runtime_lookup))
        ranked.extend({**row, "track": "original_time_RK"} for row in _rank_rows(realtime, runtime_lookup))

    metrics_lookup = _condition_metrics_lookup(metrics_candidates)
    for target in E6_TARGET_LABELS:
        for stage, model_id, input_code in (("E1", "B1", "NONE"), ("E1", "B2", "C")):
            key = (stage, model_id, input_code, target)
            metrics_lookup[key]["fit_config_hash"] = fixed_validation_fit_hash(stage, model_id, input_code, target)
        tabular_winner = _best(
            [row for row in metrics_candidates if row["stage"] == "E2" and row["target"] == target
             and row["input_code"] == "C+U+T_geometry"],
            runtime_lookup,
        )
        key = (tabular_winner["stage"], tabular_winner["model_id"], tabular_winner["input_code"], target)
        metrics_lookup[key]["fit_config_hash"] = fixed_validation_fit_hash(
            tabular_winner["stage"], tabular_winner["model_id"], tabular_winner["input_code"], target,
        )
    comparison_specs = (
        ("P01", "C_to_C_plus_pose", "E2", ["T01"], "C", "C+U"),
        ("P02", "single_frame_to_unordered", "E2", ["T01"], "S", "U"),
        ("P03", "unordered_to_geometric_change", "E2", ["T01"], "U", "U+T_geometry"),
        ("P04", "unordered_to_duration", "E2", ["T01"], "U", "U+duration"),
        ("P05", "DTW_duration", "E3", [f"Q{index:02d}" for index in range(1, 11)], "D", "D+"),
        ("P06", "alignment_to_original_time", "E4", [f"Q{index:02d}" for index in range(5, 9)], "D_matched", "R_time"),
        ("P07", "geometry_to_keypoint", "E5", ["Q06", "Q07"], "R_time", "K_time"),
    )
    paired_rows, game_rows = [], []
    for pair_id, description, stage, model_ids, left_code, right_code in comparison_specs:
        for model_id in model_ids:
            for target in E6_TARGET_LABELS:
                left = select_condition_rows(rows, stage=stage, model_id=model_id, input_code=left_code, target=target)
                right = select_condition_rows(rows, stage=stage, model_id=model_id, input_code=right_code, target=target)
                left, right = align_pair(left, right)
                if {row["pitch_uid"] for row in left} != allowed_ids[target]:
                    raise ValueError(f"{pair_id} does not use the shared 211-pitch cohort")
                bootstrap = paired_game_bootstrap(
                    left, right, target=target,
                    replicates=int(config["game_cluster_bootstrap"]["replicates"]),
                    seed=int(config["game_cluster_bootstrap"]["seed"]),
                )
                paired_rows.append({
                    "comparison_id": pair_id, "description": description, "stage": stage,
                    "model_id": model_id, "target": target, "left_input": left_code, "right_input": right_code,
                    **bootstrap,
                })
                for row in per_game_macro_f1_differences(left, right, target=target):
                    game_rows.append({"comparison_id": pair_id, "stage": stage, "model_id": model_id,
                                      "target": target, "left_input": left_code, "right_input": right_code, **row})
    expected_pair_rows = 2 * (1 + 1 + 1 + 1 + 10 + 4 + 2)
    if len(paired_rows) != expected_pair_rows or {row["comparison_id"] for row in paired_rows} != {f"P{n:02d}" for n in range(1, 8)}:
        raise RuntimeError("E6 did not complete all seven required paired-comparison groups")

    diagnostics = fit_qc_padding_diagnostics(data, reports)
    stability = _seed_stability(data, reports, rows, allowed_ids["zone_id"])

    e7_frozen, paired_winner_rows, paired_winners_by_target = [], [], {}
    for target in E6_TARGET_LABELS:
        target_frozen, _, pair_winners = _append_e7_selection(
            target=target, metrics_lookup=metrics_lookup, runtime_lookup=runtime_lookup,
            metric_candidates=metrics_candidates,
        )
        e7_frozen.extend(target_frozen)
        paired_winners_by_target[target] = pair_winners
    # Preserve a compact index of the selected matched-pair members.
    for target, pair_winners in paired_winners_by_target.items():
        for pair_id, row in pair_winners.items():
            paired_winner_rows.append({"target": target, "comparison_id": pair_id, **row})

    _write_csv(reports / "e6_paired_comparisons.csv", [
        "comparison_id", "description", "stage", "model_id", "target", "left_input", "right_input",
        "n_common_pitches", "n_validation_games", "left_macro_f1", "right_macro_f1",
        "delta_macro_f1_right_minus_left", "bootstrap_macro_f1_ci_low", "bootstrap_macro_f1_ci_high",
        "bootstrap_macro_f1_fraction_positive", "left_log_loss", "right_log_loss",
        "delta_log_loss_right_minus_left", "bootstrap_log_loss_ci_low", "bootstrap_log_loss_ci_high",
        "probabilities_available_both", "bootstrap_replicates", "bootstrap_seed", "inference_claim",
    ], paired_rows)
    _write_csv(reports / "e6_pair_game_differences.csv", [
        "comparison_id", "stage", "model_id", "target", "left_input", "right_input", "game_pk", "support",
        "left_macro_f1", "right_macro_f1", "delta_macro_f1_right_minus_left",
    ], game_rows)
    _write_csv(reports / "e6_candidate_rankings.csv", [
        "track", "rank", "stage", "model_id", "input_code", "target", "config_hash", "fit_config_hash", "feature_count", "n_common_pitches", "n_validation_games",
        "accuracy", "macro_f1", "balanced_accuracy", "log_loss", "probabilities_available",
        "delta_macro_f1_vs_B1", "delta_macro_f1_vs_B2_context", "delta_log_loss_vs_B1", "delta_log_loss_vs_B2_context",
        "fit_seconds", "parameter_count",
    ], ranked)
    _write_csv(reports / "e6_diagnostic_metrics.csv", [
        "stage", "model_id", "input_code", "target", "split", "cohort_id", "n_train", "n_validation", "n_test",
        "support", "accuracy", "macro_f1", "balanced_accuracy", "log_loss", "probabilities_available",
        "metric_status", "feature_count", "parameter_count", "config_hash", "fit_config_hash",
    ], diagnostics["metrics"])
    _write_csv(reports / "e6_diagnostic_predictions_validation.csv", [
        "stage", "model_id", "input_code", "target", "seed", "pitch_uid", "game_pk", "y_true", "y_pred",
        *[f"probability_{index}" for index in range(13)],
    ], diagnostics["predictions"])
    _write_csv(reports / "e6_seed_stability_metrics.csv", [
        "stage", "selection_type", "model_id", "input_code", "target", "seed", "split", "support",
        "n_validation_games", "macro_f1", "log_loss", "delta_macro_f1_vs_frequency_prior",
        "delta_log_loss_vs_frequency_prior", "primary_direction_vs_frequency_prior", "source", "config_hash_seed_42", "fit_config_hash_seed_42",
    ], stability["metrics"])
    _write_csv(reports / "e6_seed_stability_predictions_validation.csv", [
        "stage", "model_id", "input_code", "target", "seed", "pitch_uid", "game_pk", "y_true", "y_pred",
        *[f"probability_{index}" for index in range(13)],
    ], stability["predictions"])
    _write_csv(reports / "e6_seed_stability_training_loss.csv", [
        "stage", "model_id", "input_code", "target", "seed", "epoch", "train_loss", "config_hash", "fit_config_hash",
    ], stability["training_loss"])
    fit_rows = [*diagnostics["fit_log"], *stability["fit_log"]]
    _write_csv(reports / "e6_fit_log.csv", [
        "stage", "model_id", "input_code", "target", "seed", "status", "attempt_count", "fit_seconds",
        "config_json", "exception_type", "error", "fit_config_hash",
    ], fit_rows)
    _write_csv(reports / "e6_e7_frozen_candidates.csv", [
        "stage", "model_id", "input_code", "target", "roles", "paired_set_ids", "validation_macro_f1",
        "validation_log_loss", "delta_macro_f1_vs_B1", "delta_macro_f1_vs_B2_context",
        "delta_log_loss_vs_B1", "delta_log_loss_vs_B2_context", "validation_support", "validation_games",
        "config_hash", "fit_config_hash", "fit_seconds", "parameter_count",
    ], e7_frozen)
    _write_csv(reports / "e6_selected_matched_pairs.csv", [
        "target", "comparison_id", "stage", "model_id", "left_input", "right_input", "selection_score_mean_macro_f1",
    ], paired_winner_rows)

    seed_by_target = {}
    for target, winner in stability["selected_candidates"].items():
        seed_rows = [row for row in stability["metrics"] if row["target"] == target]
        directions = [row["primary_direction_vs_frequency_prior"] for row in seed_rows]
        seed_by_target[target] = {
            "selected_model": winner["model_id"], "selected_input": winner["input_code"],
            "seeds": [row["seed"] for row in seed_rows], "direction_vs_frequency_prior": directions,
            "same_primary_direction_all_seeds": len(set(directions)) == 1,
            "selection_was_posthoc_from_existing_validation": True,
        }
    summary = {
        "stage": "E6", "status": "PASSED" if len(fit_rows) == 8 and len(paired_rows) == expected_pair_rows else "FAILED",
        "validation_previous_inspection_acknowledged": True,
        "numeric_thresholds_preexisting": False,
        "selection_rule_status": selection_rules["protocol_status"],
        "common_validation_pitches": {target: len(ids) for target, ids in allowed_ids.items()},
        "common_validation_games": {target: len({row["game_pk"] for row in rows if row["target"] == target and row["pitch_uid"] in ids})
                                    for target, ids in allowed_ids.items()},
        "required_pair_groups": 7, "paired_comparison_rows": len(paired_rows),
        "paired_models_by_group": {f"P{n:02d}": len({row["model_id"] for row in paired_rows if row["comparison_id"] == f"P{n:02d}"})
                                   for n in range(1, 8)},
        "game_cluster_bootstrap_replicates_per_row": int(config["game_cluster_bootstrap"]["replicates"]),
        "game_cluster_bootstrap_seed": int(config["game_cluster_bootstrap"]["seed"]),
        "bootstrap_interpretation": "exploratory descriptive intervals; validation has been reused; no multiplicity adjustment",
        "diagnostic_fit_count": len(diagnostics["fit_log"]),
        "diagnostic_inputs": ["QC_only", "padding_only"],
        "diagnostic_channel_counts": diagnostics["input_channels"],
        "seed_stability_refits": len(stability["fit_log"]),
        "seed_stability_candidates": seed_by_target,
        "seed_stability_metric_rows": len(stability["metrics"]),
        "seed_stability_fit_rows": len(stability["fit_log"]),
        "e7_frozen_unique_conditions": len(e7_frozen),
        "matched_pair_winners_by_target": paired_winners_by_target,
        "planned_vs_actual_qc_padding_fits": [4, len(diagnostics["fit_log"])],
        "planned_vs_actual_seed_stability_refits": [4, len(stability["fit_log"])],
        "test_target_values_parsed": data.test_target_values_parsed,
        "test_predictions": 0,
        "test_metrics": 0,
        "input_hashes": dict(input_hashes),
        "outputs": {
            "paired_comparisons": "reports/e6_paired_comparisons.csv",
            "game_differences": "reports/e6_pair_game_differences.csv",
            "candidate_rankings": "reports/e6_candidate_rankings.csv",
            "diagnostics": "reports/e6_diagnostic_metrics.csv",
            "seed_stability": "reports/e6_seed_stability_metrics.csv",
            "frozen_candidates": "reports/e6_e7_frozen_candidates.csv",
        },
    }
    (reports / "e6_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
