"""Train-only preprocessing and controlled Train/Validation E2 model matrix."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

from baselines import (
    MixedFeatureEncoder,
    classification_metrics,
    validate_context_allowlist,
    validate_feature_names,
)


ZONE_LABELS = tuple(range(13))
BINARY_LABELS = (0, 1)
CORE_MODELS = ("T01", "T09", "T11")
CORE_INPUTS = (
    "C", "S", "C+S", "U", "C+U", "T_geometry", "U+T_geometry", "C+T_geometry",
    "C+U+T_geometry", "U+duration", "C+U+duration", "T_full", "C+T_full",
)
REPRESENTATIVE_INPUT = "C+U+T_geometry"
PAIRS = (
    ("C", "C+S"), ("C", "C+U"), ("C", "C+U+T_geometry"),
    ("C", "C+U+duration"), ("C", "C+T_full"),
    ("S", "U"), ("U", "U+T_geometry"), ("U", "U+duration"),
    ("C+U", "C+U+T_geometry"), ("C+U", "C+U+duration"),
)
TARGETS = {"zone_id": ZONE_LABELS, "outside": BINARY_LABELS}


def _json_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _write_csv(path: Path, rows: list[dict], *, empty_fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    if not fields:
        fields = empty_fields
    with Path(path).open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _append_csv(path: Path, rows: list[dict], *, empty_fields: list[str]) -> None:
    if not rows:
        return
    existing: list[dict] = []
    if Path(path).is_file():
        with Path(path).open("r", encoding="utf-8-sig", newline="") as source:
            existing = list(csv.DictReader(source))
    # E2 is append-only: preserve prior stages and replace same-key E2 rows on a controlled rerun.
    incoming_keys = {
        tuple(str(row.get(k, "")) for k in ("stage", "model_id", "input_code", "cohort_id", "target", "split", "pitch_uid", "comparison_id"))
        for row in rows
    }
    existing = [row for row in existing if not (
        row.get("stage") == "E2"
        and tuple(str(row.get(k, "")) for k in ("stage", "model_id", "input_code", "cohort_id", "target", "split", "pitch_uid", "comparison_id")) in incoming_keys
    )]
    _write_csv(path, existing + rows, empty_fields=empty_fields)


def _context_matrix(records: list[dict], context_columns: tuple[str, ...]):
    numeric = tuple(name for name in context_columns if name in {
        "balls", "strikes", "outs_when_up", "inning", "on_1b", "on_2b", "on_3b",
        "home_score", "away_score", "bat_score", "fld_score",
    })
    categorical = tuple(name for name in context_columns if name in {"stand", "p_throws", "inning_topbot"})
    validate_context_allowlist((*numeric, *categorical))
    train_rows = [record["numeric_context"] | record["categorical_context"] for record in records if record["split"] == "train"]
    val_rows = [record["numeric_context"] | record["categorical_context"] for record in records if record["split"] == "validation"]
    encoder = MixedFeatureEncoder.fit(train_rows, numeric_features=numeric, categorical_features=categorical)
    return encoder.transform(train_rows), encoder.transform(val_rows), encoder


def _flat_features(record: dict, source_names: tuple[str, ...]) -> dict[str, float]:
    result: dict[str, float] = {}
    pose = record["pose_features"]
    for source in source_names:
        for name, value in pose[source].items():
            result[f"{source}:{name}"] = float(value)
    return result


def _input_sources(input_code: str) -> tuple[str, ...]:
    if input_code == "C":
        return ()
    if input_code == "S":
        return ("S",)
    if input_code == "U":
        return ("U",)
    if input_code == "T_geometry":
        return ("T_geometry",)
    if input_code == "U+T_geometry":
        return ("U", "T_geometry")
    if input_code == "U+duration":
        return ("U_duration",)
    if input_code == "T_full":
        return ("T_full",)
    source_map = {
        "C+S": ("S",),
        "C+U": ("U",),
        "C+T_geometry": ("T_geometry",),
        "C+U+T_geometry": ("U", "T_geometry"),
        "C+U+duration": ("U_duration",),
        "C+T_full": ("T_full",),
    }
    if input_code not in source_map:
        raise ValueError(f"unsupported E2 input code: {input_code}")
    return source_map[input_code]


def _uses_context(input_code: str) -> bool:
    return input_code == "C" or input_code.startswith("C+")


def _build_input_matrices(records: list[dict], input_code: str, context_columns: tuple[str, ...]):
    train_records = [record for record in records if record["split"] == "train"]
    val_records = [record for record in records if record["split"] == "validation"]
    sources = _input_sources(input_code)
    context_encoder = None
    pieces_train: list[np.ndarray] = []
    pieces_val: list[np.ndarray] = []
    if _uses_context(input_code):
        context_train, context_val, context_encoder = _context_matrix(records, context_columns)
        pieces_train.append(context_train)
        pieces_val.append(context_val)

    source_names = tuple(sources)
    feature_names: tuple[str, ...] = ()
    medians = np.empty(0, dtype=np.float64)
    scales = np.empty(0, dtype=np.float64)
    dropped_all_missing: list[str] = []
    if source_names:
        names = tuple(sorted(_flat_features(train_records[0], source_names)))
        train_raw = np.asarray([
            [_flat_features(record, source_names)[name] for name in names] for record in train_records
        ], dtype=np.float64)
        val_raw = np.asarray([
            [_flat_features(record, source_names)[name] for name in names] for record in val_records
        ], dtype=np.float64)
        finite = np.isfinite(train_raw)
        keep = finite.any(axis=0)
        dropped_all_missing = [names[i] for i in np.flatnonzero(~keep)]
        feature_names = tuple(name for i, name in enumerate(names) if keep[i])
        if not feature_names:
            raise ValueError(f"all pose channels are missing in Train for {input_code}")
        train_raw = train_raw[:, keep]
        val_raw = val_raw[:, keep]
        medians = np.asarray([
            np.median(train_raw[np.isfinite(train_raw[:, i]), i]) for i in range(train_raw.shape[1])
        ])
        train_raw[~np.isfinite(train_raw)] = np.broadcast_to(medians, train_raw.shape)[~np.isfinite(train_raw)]
        val_raw[~np.isfinite(val_raw)] = np.broadcast_to(medians, val_raw.shape)[~np.isfinite(val_raw)]
        pieces_train.append(train_raw)
        pieces_val.append(val_raw)
    if not pieces_train:
        raise ValueError("E2 feature matrix is empty")
    train_x = np.concatenate(pieces_train, axis=1)
    val_x = np.concatenate(pieces_val, axis=1)
    preprocessing = {
        "fit_scope": "Train split only",
        "context_encoder_fit_scope": "Train split only" if context_encoder else "not used",
        "context_numeric_means": {} if context_encoder is None else dict(context_encoder.numeric_means),
        "context_numeric_scales": {} if context_encoder is None else dict(context_encoder.numeric_scales),
        "context_categorical_levels": {} if context_encoder is None else {name: list(levels) for name, levels in context_encoder.categorical_levels.items()},
        "context_feature_names_out": [] if context_encoder is None else list(context_encoder.feature_names_out),
        "pose_imputation": "Train median per feature; all-missing Train features dropped",
        "pose_scaling": "estimator pipeline scaler is fit on Train only when the model requires scaling" if source_names else "not used",
        "pose_feature_names": list(feature_names),
        "pose_train_medians": {} if not source_names else {name: float(medians[index]) for index, name in enumerate(feature_names)},
        "pose_all_missing_dropped": dropped_all_missing,
        "n_context_features_out": 0 if context_encoder is None else context_encoder.n_features_out,
        "n_pose_features_out": len(feature_names),
        "input_code": input_code,
    }
    # Tree models receive unscaled pose values, while linear/distance models use
    # a separate train-fitted scale below. We return the base matrices and fit
    # scope summary; callers apply model-specific scaling without using Val data.
    return train_x, val_x, preprocessing, len(context_encoder.feature_names_out) if context_encoder else 0


def _model_spec(model_id: str, n_classes: int):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC, SVC
    from sklearn.linear_model import RidgeClassifier

    if model_id == "T01":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=3000, tol=1e-5, random_state=42)), True, {"C": 1.0, "penalty": "l2", "solver": "lbfgs", "max_iter": 3000, "tol": 1e-5}
    if model_id == "T02":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, l1_ratio=0.5, solver="saga", max_iter=5000, tol=1e-4, random_state=42)), True, {"C": 1.0, "l1_ratio": 0.5, "solver": "saga", "max_iter": 5000, "tol": 1e-4}
    if model_id == "T03":
        return make_pipeline(StandardScaler(), RidgeClassifier(alpha=1.0)), False, {"alpha": 1.0}
    if model_id == "T04":
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")), True, {"solver": "lsqr", "shrinkage": "auto"}
    if model_id == "T05":
        return GaussianNB(), True, {"var_smoothing": 1e-9}
    if model_id == "T06":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance")), True, {"n_neighbors": 5, "weights": "distance"}
    if model_id == "T07":
        return make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=20000, tol=1e-5, random_state=42)), False, {"C": 1.0, "max_iter": 20000, "tol": 1e-5}
    if model_id == "T08":
        # SVC probability=True performs pitch-level internal calibration CV;
        # the estimator default avoids that split; report hard labels only.
        return make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", random_state=42)), False, {"C": 1.0, "kernel": "rbf", "probability": False, "reason": "avoid pitch-level internal calibration split"}
    if model_id == "T09":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=1), True, {"n_estimators": 300, "min_samples_leaf": 3, "max_features": "sqrt", "class_weight": "balanced_subsample", "n_jobs": 1}
    if model_id == "T10":
        return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=1), True, {"n_estimators": 300, "min_samples_leaf": 3, "max_features": "sqrt", "class_weight": "balanced", "n_jobs": 1}
    if model_id == "T11":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=10, verbosity=-1, random_state=42, n_jobs=1), True, {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 10, "n_jobs": 1}
    if model_id == "T12":
        from xgboost import XGBClassifier
        common = {"n_estimators": 250, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "n_jobs": 1, "random_state": 42, "verbosity": 0}
        objective = {"objective": "multi:softprob", "num_class": n_classes, "eval_metric": "mlogloss"} if n_classes > 2 else {"objective": "binary:logistic", "eval_metric": "logloss"}
        return XGBClassifier(**common, **objective), True, common | objective
    if model_id == "T13":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=250, depth=4, learning_rate=0.03, loss_function="MultiClass" if n_classes > 2 else "Logloss", auto_class_weights="Balanced", random_seed=42, verbose=False, thread_count=1, allow_writing_files=False), True, {"iterations": 250, "depth": 4, "learning_rate": 0.03, "auto_class_weights": "Balanced", "thread_count": 1}
    if model_id == "T14":
        # No estimator-internal pitch-level validation split; fixed-epoch fit.
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32,), alpha=1.0, max_iter=2000, early_stopping=False, random_state=42)), True, {"hidden_layer_sizes": [32], "alpha": 1.0, "max_iter": 2000, "early_stopping": False}
    raise ValueError(f"unsupported E2 model_id: {model_id}")


def _iteration_limit_reached(estimator) -> bool:
    """Detect only explicit positive iteration caps with observed iteration counts."""
    named_steps = getattr(estimator, "named_steps", None)
    steps = list(named_steps.values()) if named_steps else [estimator]
    for step in steps:
        iterations = getattr(step, "n_iter_", None)
        maximum = getattr(step, "max_iter", None)
        if iterations is None or maximum is None:
            continue
        try:
            cap = int(maximum)
        except (TypeError, ValueError, OverflowError):
            continue
        if cap <= 0:
            continue
        observed = np.asarray(iterations)
        if observed.size and np.any(observed >= cap):
            return True
    return False


def _predict_labels(raw_prediction) -> np.ndarray:
    """Normalize estimators that return either (n,) or a single-column (n,1)."""
    prediction = np.asarray(raw_prediction)
    if prediction.ndim == 2 and prediction.shape[1] == 1:
        prediction = prediction[:, 0]
    if prediction.ndim != 1 or not prediction.size:
        raise ValueError("model predictions must be a non-empty vector")
    return prediction.astype(np.int64)


def _align_probabilities(model, x: np.ndarray, labels: tuple[int, ...]):
    if not hasattr(model, "predict_proba"):
        return None
    raw = np.asarray(model.predict_proba(x), dtype=np.float64)
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    classes = np.asarray(estimator.classes_, dtype=np.int64)
    output = np.zeros((len(x), len(labels)), dtype=np.float64)
    for source_index, class_id in enumerate(classes):
        if int(class_id) in labels:
            output[:, labels.index(int(class_id))] = raw[:, source_index]
    totals = output.sum(axis=1)
    if np.any(totals <= 0):
        raise ValueError("model returned a zero probability row")
    return output / totals[:, None]


def _fit_one(records: list[dict], model_id: str, input_code: str, target: str, labels: tuple[int, ...], context_columns: tuple[str, ...], matrices):
    train_x, val_x, preprocessing, _ = matrices[input_code]
    train_records = [record for record in records if record["split"] == "train"]
    val_records = [record for record in records if record["split"] == "validation"]
    train_y = np.asarray([record[target] for record in train_records], dtype=np.int64)
    val_y = np.asarray([record[target] for record in val_records], dtype=np.int64)
    estimator, probability_available, model_config = _model_spec(model_id, len(labels))
    fit_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        estimator.fit(train_x, train_y)
    for item in seen:
        fit_warnings.append(f"{item.category.__name__}: {item.message}")
    nonconverged_warning = any("ConvergenceWarning" in warning for warning in fit_warnings)
    if _iteration_limit_reached(estimator):
        nonconverged_warning = True
        fit_warnings.append("IterationLimit: estimator reached an explicit positive max_iter")
    train_prediction = _predict_labels(estimator.predict(train_x))
    val_prediction = _predict_labels(estimator.predict(val_x))
    train_probability = _align_probabilities(estimator, train_x, labels) if probability_available else None
    val_probability = _align_probabilities(estimator, val_x, labels) if probability_available else None
    config = {"stage": "E2", "model_id": model_id, "input_code": input_code, "target": target, "seed": 42, "estimator": model_config, "preprocessing": preprocessing}
    config_hash = _json_hash(config)
    results = []
    per_class = []
    confusions = []
    game_rows = []
    prediction_rows = []
    for split_name, split_records, truth, predictions, probabilities in (
        ("train", train_records, train_y, train_prediction, train_probability),
        ("validation", val_records, val_y, val_prediction, val_probability),
    ):
        metric_result = classification_metrics(
            truth, predictions, probabilities, labels=labels,
            probabilities_available=probability_available,
        )
        status = "DIAGNOSTIC_NONCONVERGED" if nonconverged_warning else "DONE"
        metric = {
            "stage": "E2", "model_id": model_id, "input_code": input_code,
            "cohort_id": "fs_prefix_common", "target": target, "split": split_name,
            "support": metric_result["support"], "n_games": len({row["game_pk"] for row in split_records}),
            "n_train": len(train_records), "n_validation": len(val_records), "n_test": 0,
            "n_features": train_x.shape[1], "accuracy": metric_result["accuracy"],
            "macro_f1": metric_result["macro_f1"], "balanced_accuracy": metric_result["balanced_accuracy"],
            "log_loss": metric_result["log_loss"], "probabilities_available": probability_available,
            "metric_status": status, "solver_converged": not nonconverged_warning,
            "solver_iterations": "", "config_hash": config_hash,
            "notes": f"Train-only preprocessing/model fit; input={input_code}; config={json.dumps(model_config, sort_keys=True)}",
        }
        results.append(metric)
        for row in metric_result["per_class"]:
            per_class.append({"stage": "E2", "model_id": model_id, "input_code": input_code, "cohort_id": "fs_prefix_common", "target": target, "split": split_name, **row})
        for true_position, true_label in enumerate(labels):
            for predicted_position, predicted_label in enumerate(labels):
                confusions.append({
                    "stage": "E2", "model_id": model_id, "input_code": input_code,
                    "cohort_id": "fs_prefix_common", "target": target, "split": split_name,
                    "true_label": true_label, "predicted_label": predicted_label,
                    "count": int(metric_result["confusion"][true_position, predicted_position]),
                })
        by_game: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(split_records):
            by_game[record["game_pk"]].append(index)
        for game_pk, indices in sorted(by_game.items()):
            ix = np.asarray(indices, dtype=np.int64)
            p_game = None if probabilities is None else probabilities[ix]
            game_metric = classification_metrics(
                truth[ix], predictions[ix], p_game, labels=labels,
                probabilities_available=probability_available,
            )
            present_f1 = [item["f1"] for item in game_metric["per_class"] if item["support"]]
            game_rows.append({
                "stage": "E2", "model_id": model_id, "input_code": input_code,
                "cohort_id": "fs_prefix_common", "target": target, "split": split_name,
                "game_pk": game_pk, "support": len(indices),
                "macro_f1_fixed_labels": game_metric["macro_f1"],
                "macro_f1_present_classes": float(np.mean(present_f1)) if present_f1 else None,
                "balanced_accuracy_present_classes": game_metric["balanced_accuracy"],
                "log_loss": game_metric["log_loss"],
            })
        if split_name == "validation":
            for index, record in enumerate(split_records):
                row = {
                    "stage": "E2", "model_id": model_id, "input_code": input_code,
                    "cohort_id": "fs_prefix_common", "target": target,
                    "pitch_uid": record["pitch_uid"], "game_pk": record["game_pk"],
                    "true_label": int(truth[index]), "predicted_label": int(predictions[index]),
                    "probabilities_available": probability_available,
                    "solver_converged": not nonconverged_warning,
                }
                for label in labels:
                    row[f"probability_{label}"] = "" if probabilities is None else float(probabilities[index, labels.index(label)])
                prediction_rows.append(row)
    return {
        "model_id": model_id, "input_code": input_code, "target": target,
        "metrics": results, "per_class": per_class, "confusions": confusions,
        "games": game_rows, "predictions": prediction_rows,
        "warnings": fit_warnings, "nonconverged": nonconverged_warning,
        "config_hash": config_hash, "preprocessing": preprocessing,
    }


def _paired_rows(results: dict[tuple[str, str, str], dict]) -> list[dict]:
    paired = []
    for model_id in CORE_MODELS:
        for target in TARGETS:
            for left_code, right_code in PAIRS:
                left = results[(model_id, left_code, target)]
                right = results[(model_id, right_code, target)]
                lm = next(row for row in left["metrics"] if row["split"] == "validation")
                rm = next(row for row in right["metrics"] if row["split"] == "validation")
                lg = {row["game_pk"]: row for row in left["games"] if row["split"] == "validation"}
                rg = {row["game_pk"]: row for row in right["games"] if row["split"] == "validation"}
                common = sorted(set(lg) & set(rg))
                if not common or len(lg) != len(rg) or set(lg) != set(rg):
                    raise ValueError(f"paired game support differs for {model_id} {target} {left_code}/{right_code}")
                differences = [rg[game]["macro_f1_fixed_labels"] - lg[game]["macro_f1_fixed_labels"] for game in common]
                paired.append({
                    "stage": "E2", "comparison_id": f"{model_id}:{target}:{left_code}_vs_{right_code}",
                    "left_model_id": model_id, "left_input_code": left_code,
                    "right_model_id": model_id, "right_input_code": right_code,
                    "target": target, "split": "validation", "cohort_id": "fs_prefix_common",
                    "n_common_pitches": lm["support"], "n_common_games": len(common),
                    "left_macro_f1": lm["macro_f1"], "right_macro_f1": rm["macro_f1"],
                    "delta_macro_f1": rm["macro_f1"] - lm["macro_f1"],
                    "left_balanced_accuracy": lm["balanced_accuracy"], "right_balanced_accuracy": rm["balanced_accuracy"],
                    "delta_balanced_accuracy": rm["balanced_accuracy"] - lm["balanced_accuracy"],
                    "left_log_loss": lm["log_loss"], "right_log_loss": rm["log_loss"],
                    "delta_log_loss": "" if lm["log_loss"] is None or rm["log_loss"] is None else rm["log_loss"] - lm["log_loss"],
                    "mean_game_macro_f1_delta_fixed_labels": float(np.mean(differences)),
                    "min_game_macro_f1_delta_fixed_labels": float(np.min(differences)),
                    "max_game_macro_f1_delta_fixed_labels": float(np.max(differences)),
                    "uncertainty_method": "descriptive paired Validation game differences; no inferential claim",
                })
    return paired


def run_e2(data, reports_directory: Path, *, context_columns: tuple[str, ...]) -> dict:
    records = list(data.records)
    if data.test_target_values_parsed != 0:
        raise ValueError("E2 runner requires Test target values to remain unopened")
    if {row["split"] for row in records} != {"train", "validation"}:
        raise ValueError("E2 must contain Train and Validation records only")
    train = [row for row in records if row["split"] == "train"]
    validation = [row for row in records if row["split"] == "validation"]
    if not train or not validation:
        raise ValueError("E2 requires non-empty Train and Validation splits")
    ids = {row["pitch_uid"] for row in records}
    if len(ids) != len(records):
        raise ValueError("E2 common cohort contains duplicate pitch_uid")
    for record in records:
        if set(record.get("pose_features", {})) != {"S", "U", "T_geometry", "U_duration", "T_full"}:
            raise ValueError(f"incomplete S/U/T feature set for {record['pitch_uid']}")
    validate_context_allowlist(context_columns)
    reports = Path(reports_directory)
    reports.mkdir(parents=True, exist_ok=True)
    matrices = {}
    for input_code in CORE_INPUTS:
        matrices[input_code] = _build_input_matrices(records, input_code, context_columns)
    for input_code in (REPRESENTATIVE_INPUT,):
        if input_code not in matrices:
            matrices[input_code] = _build_input_matrices(records, input_code, context_columns)
    preprocessing_manifest = {
        "stage": "E2",
        "cohort_id": "fs_prefix_common",
        "train_rows": len(train),
        "validation_rows": len(validation),
        "fit_scope": "Train only for context encoding, imputation, estimator scaling and estimators",
        "validation_role": "transform and evaluate only",
        "test_target_values_parsed": 0,
        "input_matrices": {
            code: {
                "train_shape": list(matrices[code][0].shape),
                "validation_shape": list(matrices[code][1].shape),
                "preprocessing": matrices[code][2],
            }
            for code in CORE_INPUTS
        },
        "definitions": {
            "S": "same-frame geometry at detected FS",
            "U": "unordered PKH-to-FS geometry summaries",
            "T_geometry": "per-observation-step changes only; no explicit duration or seconds-based rates (step totals depend on observed sample count)",
            "U+duration": "unordered geometry plus source t_FS - t_PKH seconds",
            "T_full": "unordered geometry + per-step changes + per-second rates + source duration",
        },
    }
    (reports / "e2_preprocessing.json").write_text(
        json.dumps(preprocessing_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    model_ids = tuple(f"T{i:02d}" for i in range(1, 15))
    results: dict[tuple[str, str, str], dict] = {}
    failures: list[dict] = []
    warning_rows: list[dict] = []
    attempts = defaultdict(int)
    planned: list[tuple[str, str, str]] = []
    for model_id in model_ids:
        input_codes = CORE_INPUTS if model_id in CORE_MODELS else (REPRESENTATIVE_INPUT,)
        for input_code in input_codes:
            for target in TARGETS:
                planned.append((model_id, input_code, target))
    for model_id, input_code, target in planned:
        attempts[model_id] += 1
        key = (model_id, input_code, target)
        try:
            result = _fit_one(records, model_id, input_code, target, TARGETS[target], context_columns, matrices)
            results[key] = result
            for message in result["warnings"]:
                warning_rows.append({"stage": "E2", "model_id": model_id, "input_code": input_code, "target": target, "message": message})
        except Exception as exc:
            failures.append({
                "stage": "E2", "model_id": model_id, "input_code": input_code,
                "cohort_id": "fs_prefix_common", "target": target,
                "exception_type": type(exc).__name__, "error": str(exc),
            })
    all_results = list(results.values())
    metrics = [row for result in all_results for row in result["metrics"]]
    per_class = [row for result in all_results for row in result["per_class"]]
    confusions = [row for result in all_results for row in result["confusions"]]
    games = [row for result in all_results for row in result["games"]]
    predictions = [row for result in all_results for row in result["predictions"]]
    paired = []
    paired_errors = []
    if all((model_id, input_code, target) in results for model_id in CORE_MODELS for input_code in CORE_INPUTS for target in TARGETS):
        try:
            paired = _paired_rows(results)
        except Exception as exc:
            paired_errors.append(f"paired E2 comparisons: {type(exc).__name__}: {exc}")
    model_summaries = []
    for model_id in model_ids:
        expected = len(CORE_INPUTS) * len(TARGETS) if model_id in CORE_MODELS else len(TARGETS)
        model_results = [result for result in all_results if result["model_id"] == model_id]
        model_failures = [row for row in failures if row["model_id"] == model_id]
        nonconverged = [result for result in model_results if result["nonconverged"]]
        done = len(model_results) == expected and not model_failures and not nonconverged
        state = "DONE" if done else "FAILED"
        model_summaries.append({
            "model_id": model_id, "implementation_status": "IMPLEMENTED", "status": state,
            "attempt_count": attempts[model_id], "fit_count": len(model_results),
            "expected_fit_count": expected, "result_count": sum(1 for row in metrics if row["model_id"] == model_id),
            "nonconverged_fit_count": len(nonconverged),
            "status_reason": (
                f"E2 implemented; {attempts[model_id]} Train/Validation model-target-input fits attempted; "
                f"{len(model_results)} completed; fixed settings, no hyperparameter search."
                if done else f"E2 attempted {attempts[model_id]} fits; completed {len(model_results)}; "
                f"failed {len(model_failures)} and nonconverged {len(nonconverged)}; see reports/failures.csv and solver_warnings.csv."
            ),
        })
    expected_core_fits = len(CORE_MODELS) * len(CORE_INPUTS) * len(TARGETS)
    core_results = [row for row in all_results if row["model_id"] in CORE_MODELS]
    core_completed = len(core_results)
    core_failed = any(row["model_id"] in CORE_MODELS for row in failures)
    core_nonconverged = any(result["model_id"] in CORE_MODELS and result["nonconverged"] for result in all_results)
    cohort_valid = all(row["n_test"] == 0 for row in metrics)
    support_valid = all(
        row["support"] == (len(train) if row["split"] == "train" else len(validation))
        for row in metrics
    )
    stage_passed = (
        core_completed == expected_core_fits and not core_failed and not core_nonconverged
        and support_valid and cohort_valid and not paired_errors and len(paired) == len(CORE_MODELS) * len(TARGETS) * len(PAIRS)
        and data.test_target_values_parsed == 0
    )
    for name, rows, fields in (
        ("metrics.csv", metrics, ["stage"]), ("per_class_metrics.csv", per_class, ["stage"]),
        ("confusion_matrices.csv", confusions, ["stage"]), ("game_uncertainty.csv", games, ["stage"]),
        ("predictions_validation.csv", predictions, ["stage"]), ("paired_comparisons.csv", paired, ["stage"]),
        ("failures.csv", failures, ["stage", "model_id", "input_code", "cohort_id", "target", "exception_type", "error"]),
        ("solver_warnings.csv", warning_rows, ["stage", "model_id", "input_code", "target", "message"]),
    ):
        if name in {"failures.csv", "solver_warnings.csv"} and (reports / name).is_file():
            with (reports / name).open("r", encoding="utf-8-sig", newline="") as existing_file:
                prior_rows = [row for row in csv.DictReader(existing_file) if row.get("stage") != "E2"]
            _write_csv(reports / name, prior_rows, empty_fields=fields)
        _append_csv(reports / name, rows, empty_fields=fields)
    experiment_rows = []
    for metric in metrics:
        experiment_rows.append({
            "stage": "E2", "model_id": metric["model_id"], "input_code": metric["input_code"],
            "cohort_id": metric["cohort_id"], "target": metric["target"], "seed": 42,
            "split": metric["split"], "status": metric["metric_status"],
            "n_train": metric["n_train"], "n_validation": metric["n_validation"], "n_test": 0,
            "primary_metric": metric["macro_f1"] if metric["metric_status"] == "DONE" else "",
            "config_hash": metric["config_hash"], "notes": metric["notes"],
        })
    _append_csv(reports / "experiments_long.csv", experiment_rows, empty_fields=["stage"])
    summary = {
        "stage": "E2", "status": "PASSED" if stage_passed else "FAILED",
        "synthetic": False, "train_rows": len(train), "validation_rows": len(validation),
        "common_cohort_pitch_ids": len(ids), "train_games": len({row["game_pk"] for row in train}),
        "validation_games": len({row["game_pk"] for row in validation}),
        "prefixes_ready": data.n_prefixes_ready, "event_rows_found": data.n_event_rows,
        "no_fs_excluded_from_common_cohort": data.n_no_fs_excluded,
        "no_fs_excluded_by_split": data.no_fs_excluded_by_split,
        "planned_fits": len(planned), "completed_fits": len(all_results),
        "core_planned_fits": expected_core_fits, "core_completed_fits": core_completed,
        "metric_rows": len(metrics), "validation_metric_rows": sum(row["split"] == "validation" for row in metrics),
        "paired_comparisons": len(paired), "paired_errors": paired_errors,
        "failures": failures, "nonconverged_fits": sum(result["nonconverged"] for result in all_results),
        "test_target_values_parsed": data.test_target_values_parsed, "test_predictions": 0, "test_metrics": 0,
        "input_codes": list(CORE_INPUTS), "representative_input_for_extended_models": REPRESENTATIVE_INPUT,
        "models": model_summaries,
        "feature_definition": {
            "S": "same-frame geometry at detected FS using per-pitch prefix-local normalization",
            "U": "unordered PKH-to-FS geometry summaries (mean/std/min/max/q10/q50/q90)",
            "T_geometry": "per-observation-step geometry changes; excludes explicit duration and seconds-based rates (step totals may depend on observed sample count)",
            "U+duration": "unordered geometry summaries plus retrospective source t_FS - t_PKH seconds",
            "T_full": "U + geometry changes + physical per-second rates + source duration",
        },
        "preprocessing_scope": "context encoding, imputation, estimator scaling, and all model fits use Train only; no estimator-internal pitch-level CV/calibration/early-stopping split is used",
        "dependencies": {
            package: importlib.metadata.version(package)
            for package in (
                "scikit-learn", "lightgbm", "xgboost", "catboost", "pandas",
                "numpy", "scipy", "joblib", "threadpoolctl", "matplotlib",
            )
        },
    }
    (reports / "e2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
