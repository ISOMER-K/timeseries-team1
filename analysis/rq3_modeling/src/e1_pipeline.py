"""Run E1 baselines and write pitch-, class-, game- and model-level reports."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from baselines import (
    MixedFeatureEncoder,
    classification_metrics,
    fit_multinomial_logistic,
    frequency_prior,
    majority_class,
    validate_context_allowlist,
    validate_feature_names,
)
from e1_data import E1Data, load_e1_records


LOGISTIC_CONFIG = {"l2": 1e-3, "max_iter": 3000, "tolerance": 1e-6}
ZONE_LABELS = tuple(range(13))
BINARY_LABELS = (0, 1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_e0_gate(delivery_root: Path, split_directory: Path, rq3_root: Path) -> dict:
    report_path = Path(rq3_root) / "reports/data_audit.json"
    audit = json.loads(report_path.read_text(encoding="utf-8"))
    if not audit.get("e0_passed") or audit.get("audit_status") != "E0_SOURCE_AND_PREFIX_CONTRACT_PASSED":
        raise RuntimeError("E0 report does not record a passed gate; E1 is not allowed")
    expected_files = {
        Path(delivery_root) / "data/labels/labels_context.csv": audit["files"]["labels_context"]["sha256"],
        Path(delivery_root) / "data/runs/gerrit_cole_v2/s4_events.csv": audit["files"]["events"]["sha256"],
        Path(split_directory) / "train_manifest_v1.csv": audit["split_evidence"]["split_hashes"]["train_manifest_v1.csv"],
        Path(split_directory) / "validation_manifest_v1.csv": audit["split_evidence"]["split_hashes"]["validation_manifest_v1.csv"],
    }
    for path, expected in expected_files.items():
        if not path.is_file() or _sha256(path) != expected:
            raise RuntimeError(f"E0 input identity changed after the gate: {path}")
    return audit


def _context_rows(records: Iterable[dict]) -> list[dict]:
    return [record["numeric_context"] | record["categorical_context"] for record in records]


def _probability_metric_columns(labels: tuple[int, ...]) -> list[str]:
    return [f"probability_{label}" for label in labels]


def _write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _metrics_for_split(
    model_id: str,
    input_code: str,
    cohort_id: str,
    target: str,
    split: str,
    records: list[dict],
    labels: tuple[int, ...],
    predictions: np.ndarray,
    probabilities: np.ndarray | None,
    probabilities_available: bool,
    *,
    n_train: int,
    n_validation: int,
    n_features: int,
    solver_converged: bool | None,
    solver_iterations: int | None,
    config_hash: str,
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    truth = np.asarray([record[target] for record in records], dtype=np.int64)
    result = classification_metrics(
        truth,
        predictions,
        probabilities,
        labels=labels,
        probabilities_available=probabilities_available,
    )
    metric = {
        "stage": "E1",
        "model_id": model_id,
        "input_code": input_code,
        "cohort_id": cohort_id,
        "target": target,
        "split": split,
        "support": result["support"],
        "n_games": len({record["game_pk"] for record in records}),
        "n_train": n_train,
        "n_validation": n_validation,
        "n_test": 0,
        "n_features": n_features,
        "accuracy": result["accuracy"],
        "macro_f1": result["macro_f1"],
        "balanced_accuracy": result["balanced_accuracy"],
        "log_loss": result["log_loss"],
        "probabilities_available": probabilities_available,
        "metric_status": "DONE" if solver_converged is not False else "DIAGNOSTIC_NONCONVERGED",
        "solver_converged": "" if solver_converged is None else solver_converged,
        "solver_iterations": "" if solver_iterations is None else solver_iterations,
        "config_hash": config_hash,
    }
    per_class_rows = [
        {
            "stage": "E1", "model_id": model_id, "input_code": input_code,
            "cohort_id": cohort_id, "target": target, "split": split, **row,
        }
        for row in result["per_class"]
    ]
    confusion_rows = []
    for true_position, true_label in enumerate(labels):
        for predicted_position, predicted_label in enumerate(labels):
            confusion_rows.append({
                "stage": "E1", "model_id": model_id, "input_code": input_code,
                "cohort_id": cohort_id, "target": target, "split": split,
                "true_label": true_label, "predicted_label": predicted_label,
                "count": int(result["confusion"][true_position, predicted_position]),
            })
    present_label_f1 = [row["f1"] for row in result["per_class"] if row["support"] > 0]
    game_rows = []
    by_game: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_game[record["game_pk"]].append(index)
    for game, positions in sorted(by_game.items()):
        game_idx = np.asarray(positions, dtype=np.int64)
        game_probabilities = None if probabilities is None else probabilities[game_idx]
        game_metric = classification_metrics(
            truth[game_idx],
            predictions[game_idx],
            game_probabilities,
            labels=labels,
            probabilities_available=probabilities_available,
        )
        observed_f1 = [row["f1"] for row in game_metric["per_class"] if row["support"] > 0]
        game_rows.append({
            "stage": "E1", "model_id": model_id, "input_code": input_code,
            "cohort_id": cohort_id, "target": target, "split": split, "game_pk": game,
            "support": len(positions),
            "macro_f1_fixed_labels": game_metric["macro_f1"],
            "macro_f1_present_classes": float(np.mean(observed_f1)) if observed_f1 else None,
            "balanced_accuracy_present_classes": game_metric["balanced_accuracy"],
            "log_loss": game_metric["log_loss"],
        })
    return metric, per_class_rows, confusion_rows, game_rows


def _evaluate_spec(
    records: list[dict],
    *,
    model_id: str,
    input_code: str,
    cohort_id: str,
    target: str,
    labels: tuple[int, ...],
    numeric_features: tuple[str, ...],
    categorical_features: tuple[str, ...],
    config_hash: str,
) -> dict:
    train_records = [record for record in records if record["split"] == "train"]
    validation_records = [record for record in records if record["split"] == "validation"]
    if not train_records or not validation_records:
        raise ValueError(f"{cohort_id} does not contain both Train and Validation samples")
    train_y = np.asarray([record[target] for record in train_records], dtype=np.int64)
    val_y = np.asarray([record[target] for record in validation_records], dtype=np.int64)
    if model_id == "B0":
        majority = majority_class(train_y)
        train_prediction = np.full(len(train_y), majority, dtype=np.int64)
        val_prediction = np.full(len(val_y), majority, dtype=np.int64)
        train_probabilities = val_probabilities = None
        probabilities_available = False
        n_features = 0
        converged = None
        iterations = None
        model_note = f"deterministic hard prediction={majority}; no probability distribution"
    elif model_id == "B1":
        prior = frequency_prior(train_y, len(labels))
        train_prediction = np.full(len(train_y), int(prior.argmax()), dtype=np.int64)
        val_prediction = np.full(len(val_y), int(prior.argmax()), dtype=np.int64)
        train_probabilities = np.broadcast_to(prior, (len(train_y), len(labels))).copy()
        val_probabilities = np.broadcast_to(prior, (len(val_y), len(labels))).copy()
        probabilities_available = True
        n_features = 0
        converged = None
        iterations = None
        model_note = "Train empirical class frequencies; hard prediction is argmax, probabilities are returned separately"
    else:
        train_rows = _context_rows(train_records)
        val_rows = _context_rows(validation_records)
        all_numeric = numeric_features
        all_categorical = categorical_features
        if input_code in {"duration", "C+duration"}:
            all_numeric = (*all_numeric, "duration_sec")
            train_rows = [row | {"duration_sec": record["duration_sec"]} for row, record in zip(train_rows, train_records)]
            val_rows = [row | {"duration_sec": record["duration_sec"]} for row, record in zip(val_rows, validation_records)]
        if input_code == "duration":
            all_numeric = ("duration_sec",)
            all_categorical = ()
            train_rows = [{"duration_sec": record["duration_sec"]} for record in train_records]
            val_rows = [{"duration_sec": record["duration_sec"]} for record in validation_records]
        feature_names = (*all_numeric, *all_categorical)
        validate_feature_names(feature_names)
        encoder = MixedFeatureEncoder.fit(
            train_rows,
            numeric_features=all_numeric,
            categorical_features=all_categorical,
        )
        train_x = encoder.transform(train_rows)
        val_x = encoder.transform(val_rows)
        model = fit_multinomial_logistic(
            train_x,
            train_y,
            n_classes=len(labels),
            **LOGISTIC_CONFIG,
        )
        train_probabilities = model.predict_proba(train_x)
        val_probabilities = model.predict_proba(val_x)
        train_prediction = train_probabilities.argmax(axis=1)
        val_prediction = val_probabilities.argmax(axis=1)
        probabilities_available = True
        n_features = encoder.n_features_out
        converged = model.converged
        iterations = model.n_iter
        model_note = (
            f"NumPy batch multinomial logistic; mean cross-entropy + 0.5*{LOGISTIC_CONFIG['l2']}*||W||^2; "
            f"train-fitted one-hot/scaler; iter={model.n_iter}; grad={model.final_gradient_norm:.3g}; "
            f"converged={model.converged}"
        )

    metrics = []
    per_class = []
    confusions = []
    games = []
    for split_name, split_records, predictions, probabilities in (
        ("train", train_records, train_prediction, train_probabilities),
        ("validation", validation_records, val_prediction, val_probabilities),
    ):
        metric, class_rows, confusion_rows, game_rows = _metrics_for_split(
            model_id,
            input_code,
            cohort_id,
            target,
            split_name,
            split_records,
            labels,
            predictions,
            probabilities,
            probabilities_available,
            n_train=len(train_records),
            n_validation=len(validation_records),
            n_features=n_features,
            solver_converged=converged,
            solver_iterations=iterations,
            config_hash=config_hash,
        )
        metric["notes"] = model_note
        metrics.append(metric)
        per_class.extend(class_rows)
        confusions.extend(confusion_rows)
        games.extend(game_rows)
    val_predictions = []
    for index, record in enumerate(validation_records):
        row = {
            "stage": "E1", "model_id": model_id, "input_code": input_code,
            "cohort_id": cohort_id, "target": target,
            "pitch_uid": record["pitch_uid"], "game_pk": record["game_pk"],
            "true_label": int(val_y[index]), "predicted_label": int(val_prediction[index]),
            "probabilities_available": probabilities_available,
            "solver_converged": "" if converged is None else converged,
        }
        if val_probabilities is not None:
            row.update({f"probability_{label}": float(val_probabilities[index, position])
                        for position, label in enumerate(labels)})
        else:
            row.update({f"probability_{label}": "" for label in labels})
        val_predictions.append(row)
    return {
        "model_id": model_id,
        "input_code": input_code,
        "cohort_id": cohort_id,
        "target": target,
        "records": records,
        "labels": labels,
        "train_records": train_records,
        "validation_records": validation_records,
        "train_predictions": train_prediction,
        "validation_predictions": val_prediction,
        "train_probabilities": train_probabilities,
        "validation_probabilities": val_probabilities,
        "probabilities_available": probabilities_available,
        "metrics": metrics,
        "per_class": per_class,
        "confusions": confusions,
        "games": games,
        "validation_prediction_rows": val_predictions,
        "model_note": model_note,
    }


def _paired_comparison_rows(result_by_key: dict[tuple[str, str, str, str], dict]) -> list[dict]:
    rows = []
    for target in ("zone_id", "outside"):
        context = result_by_key[("B2", "C", "fs_eligible", target)]
        context_duration = result_by_key[("B2", "C+duration", "fs_eligible", target)]
        metric_by_spec = {
            (item["model_id"], item["input_code"]): item
            for item in context["metrics"] + context_duration["metrics"]
            if item["split"] == "validation"
        }
        left = metric_by_spec[("B2", "C")]
        right = metric_by_spec[("B2", "C+duration")]
        left_games = {
            row["game_pk"]: row for row in context["games"]
            if row["split"] == "validation"
        }
        right_games = {
            row["game_pk"]: row for row in context_duration["games"]
            if row["split"] == "validation"
        }
        common_games = sorted(set(left_games) & set(right_games))
        deltas = [
            right_games[game]["macro_f1_fixed_labels"] - left_games[game]["macro_f1_fixed_labels"]
            for game in common_games
        ]
        rows.append({
            "stage": "E1",
            "comparison_id": f"C_vs_C_plus_duration_{target}",
            "left_model_id": "B2", "left_input_code": "C",
            "right_model_id": "B2", "right_input_code": "C+duration",
            "target": target, "split": "validation", "cohort_id": "fs_eligible",
            "n_common_pitches": left["support"],
            "n_common_games": len(common_games),
            "left_macro_f1": left["macro_f1"],
            "right_macro_f1": right["macro_f1"],
            "delta_macro_f1": right["macro_f1"] - left["macro_f1"],
            "left_balanced_accuracy": left["balanced_accuracy"],
            "right_balanced_accuracy": right["balanced_accuracy"],
            "delta_balanced_accuracy": right["balanced_accuracy"] - left["balanced_accuracy"],
            "left_log_loss": left["log_loss"],
            "right_log_loss": right["log_loss"],
            "delta_log_loss": right["log_loss"] - left["log_loss"],
            "mean_game_macro_f1_delta_fixed_labels": float(np.mean(deltas)) if deltas else None,
            "min_game_macro_f1_delta_fixed_labels": float(np.min(deltas)) if deltas else None,
            "max_game_macro_f1_delta_fixed_labels": float(np.max(deltas)) if deltas else None,
            "uncertainty_method": "descriptive paired validation game differences; no inferential claim",
        })
    return rows


def run_e1_baselines(data: E1Data, reports_directory: Path, *, synthetic: bool = False) -> dict:
    """Run the complete E1 model/input/target matrix; never reads Test targets."""
    reports = Path(reports_directory)
    reports.mkdir(parents=True, exist_ok=True)
    validate_context_allowlist(data.context_features)
    config = {
        "stage": "E1",
        "logistic": LOGISTIC_CONFIG,
        "zone_labels": ZONE_LABELS,
        "binary_labels": BINARY_LABELS,
        "context_features": data.context_features,
        "missing_context_features": data.missing_context_features,
        "test_predictions_allowed": False,
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    results: list[dict] = []
    result_by_key: dict[tuple[str, str, str, str], dict] = {}
    failures = []
    attempt_counts = defaultdict(int)
    target_specs = (("zone_id", ZONE_LABELS), ("outside", BINARY_LABELS))
    full_records = list(data.records)
    paired_records = [record for record in full_records if record.get("duration_sec") is not None]
    model_input_specs = (
        ("B0", "NONE", "all_pitches", "all"),
        ("B0", "NONE", "fs_eligible", "fs"),
        ("B1", "NONE", "all_pitches", "all"),
        ("B1", "NONE", "fs_eligible", "fs"),
        ("B2", "C", "all_pitches", "all"),
        ("B2", "C", "fs_eligible", "fs"),
        ("B2", "C+duration", "fs_eligible", "fs"),
        ("B3", "duration", "fs_eligible", "fs"),
    )
    for target, labels in target_specs:
        for model_id, input_code, cohort_id, cohort_source in model_input_specs:
            records = full_records if cohort_source == "all" else paired_records
            attempt_counts[model_id] += 1
            try:
                result = _evaluate_spec(
                    records,
                    model_id=model_id,
                    input_code=input_code,
                    cohort_id=cohort_id,
                    target=target,
                    labels=labels,
                    numeric_features=tuple(
                        name for name in data.context_features
                        if name in ("balls", "strikes", "outs_when_up", "inning", "on_1b", "on_2b", "on_3b",
                                    "home_score", "away_score", "bat_score", "fld_score")
                    ),
                    categorical_features=tuple(
                        name for name in data.context_features
                        if name in ("stand", "p_throws", "inning_topbot")
                    ),
                    config_hash=config_hash,
                )
                results.append(result)
                result_by_key[(model_id, input_code, cohort_id, target)] = result
            except Exception as exc:
                failures.append({
                    "stage": "E1", "model_id": model_id, "input_code": input_code,
                    "cohort_id": cohort_id, "target": target,
                    "exception_type": type(exc).__name__, "error": str(exc),
                })

    metric_rows = [row for result in results for row in result["metrics"]]
    per_class_rows = [row for result in results for row in result["per_class"]]
    confusion_rows = [row for result in results for row in result["confusions"]]
    game_rows = [row for result in results for row in result["games"]]
    validation_predictions = [row for result in results for row in result["validation_prediction_rows"]]
    paired_rows = _paired_comparison_rows(result_by_key) if not failures else []
    solver_warnings = [
        {
            "stage": "E1",
            "model_id": row["model_id"],
            "input_code": row["input_code"],
            "cohort_id": row["cohort_id"],
            "target": row["target"],
            "split": row["split"],
            "iterations": row["solver_iterations"],
            "message": "logistic solver did not meet the configured gradient tolerance; metrics are diagnostic only",
        }
        for row in metric_rows
        if row["solver_converged"] is False
    ]
    exclusions = []
    for split in ("train", "validation"):
        rows = [record for record in full_records if record["split"] == split]
        missing = [record for record in rows if record.get("duration_sec") is None]
        if missing:
            exclusions.append({
                "stage": "E1", "cohort_id": "fs_eligible", "split": split,
                "reason": "missing source PKH or detected FS; duration-only and C+duration cannot be formed",
                "n_excluded": len(missing),
            })

    synthetic_prefix = "SYNTHETIC — NOT SCIENTIFIC RESULTS: " if synthetic else ""
    model_summary = []
    for model_id in ("B0", "B1", "B2", "B3"):
        model_results = [result for result in results if result["model_id"] == model_id]
        expected_model_results = (4 if model_id in {"B0", "B1"} else 6 if model_id == "B2" else 2)
        model_converged = all(
            metric["solver_converged"] is not False
            for result in model_results
            for metric in result["metrics"]
        )
        state = "DONE" if len(model_results) == expected_model_results and model_converged else "FAILED"
        reason = (
            f"{synthetic_prefix}E1 implemented and evaluated on Train/Validation only; "
            f"{attempt_counts[model_id]} model-target-input fits attempted; {len(model_results)} completed."
        )
        model_summary.append({
            "model_id": model_id,
            "implementation_status": "IMPLEMENTED",
            "status": state,
            "status_reason": reason if state == "DONE" else reason + " A fit failed or did not converge; see failures.csv and solver_warnings.csv.",
            "attempt_count": attempt_counts[model_id],
            "result_count": sum(1 for row in metric_rows if row["model_id"] == model_id),
        })
    expected_results = 16
    stage_passed = (
        len(results) == expected_results
        and not failures
        and len(metric_rows) == 32
        and len(paired_rows) == 2
        and all(row["n_test"] == 0 for row in metric_rows)
        and not solver_warnings
        and data.test_target_values_parsed == 0
    )
    for path, fields, rows in (
        (reports / "metrics.csv", list(metric_rows[0]) if metric_rows else ["stage"], metric_rows),
        (reports / "per_class_metrics.csv", list(per_class_rows[0]) if per_class_rows else ["stage"], per_class_rows),
        (reports / "confusion_matrices.csv", list(confusion_rows[0]) if confusion_rows else ["stage"], confusion_rows),
        (reports / "game_uncertainty.csv", list(game_rows[0]) if game_rows else ["stage"], game_rows),
        (reports / "predictions_validation.csv", list(validation_predictions[0]) if validation_predictions else ["stage"], validation_predictions),
        (reports / "paired_comparisons.csv", list(paired_rows[0]) if paired_rows else ["stage"], paired_rows),
        (reports / "excluded_samples.csv", ["stage", "cohort_id", "split", "reason", "n_excluded"], exclusions),
        (reports / "failures.csv", ["stage", "model_id", "input_code", "cohort_id", "target", "exception_type", "error"], failures),
        (reports / "solver_warnings.csv", ["stage", "model_id", "input_code", "cohort_id", "target", "split", "iterations", "message"], solver_warnings),
    ):
        _write_csv(path, fields, rows)
    experiment_rows = []
    for metric in metric_rows:
        experiment_rows.append({
            "stage": metric["stage"], "model_id": metric["model_id"],
            "input_code": metric["input_code"], "cohort_id": metric["cohort_id"],
            "target": metric["target"], "seed": "deterministic",
            "split": metric["split"], "status": metric["metric_status"],
            "n_train": metric["n_train"], "n_validation": metric["n_validation"],
            "n_test": 0,
            "primary_metric": metric["macro_f1"] if metric["metric_status"] == "DONE" else "",
            "config_hash": config_hash, "notes": metric["notes"],
        })
    _write_csv(
        reports / "experiments_long.csv",
        ["stage", "model_id", "input_code", "cohort_id", "target", "seed", "split", "status",
         "n_train", "n_validation", "n_test", "primary_metric", "config_hash", "notes"],
        experiment_rows,
    )
    summary = {
        "stage": "E1",
        "status": "PASSED" if stage_passed else "FAILED",
        "synthetic": synthetic,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "config_hash": config_hash,
        "train_rows": sum(record["split"] == "train" for record in full_records),
        "validation_rows": sum(record["split"] == "validation" for record in full_records),
        "train_fs_eligible_rows": sum(record["split"] == "train" for record in paired_records),
        "validation_fs_eligible_rows": sum(record["split"] == "validation" for record in paired_records),
        "missing_context_features": list(data.missing_context_features),
        "available_context_features": list(data.context_features),
        "event_rows_found": data.event_rows_found,
        "duration_rows": data.duration_rows,
        "attempts": dict(attempt_counts),
        "completed_model_target_input_fits": len(results),
        "metric_rows": len(metric_rows),
        "validation_score_rows": sum(row["split"] == "validation" for row in metric_rows),
        "paired_comparisons": len(paired_rows),
        "failures": failures,
        "solver_warnings": solver_warnings,
        "test_target_values_parsed": data.test_target_values_parsed,
        "test_predictions": 0,
        "test_metrics": 0,
        "models": model_summary,
        "interpretation": (
            "E1 validation is exploratory and descriptive. C vs C+duration uses the same detected-FS cohort; "
            "duration is a retrospective event-interval predictor, not an online prediction feature."
        ),
    }
    (reports / "e1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def run_e1_from_paths(delivery_root: Path, split_directory: Path, rq3_root: Path, *, synthetic: bool = False) -> dict:
    """Pass E0 identity gate, read Train/Validation only, and run E1."""
    _verify_e0_gate(delivery_root, split_directory, rq3_root)
    data = load_e1_records(delivery_root, split_directory)
    return run_e1_baselines(data, Path(rq3_root) / "reports", synthetic=synthetic)
