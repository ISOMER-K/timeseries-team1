"""Replay the fixed E3 matrix after correcting probability-column serialization."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
REPORTS = ROOT / "reports"
AMENDMENT = REPORTS / "e3_repair_amendment.json"
MODELS = tuple(f"Q{index:02d}" for index in range(1, 11))
LABELS = {"zone_id": tuple(range(13)), "outside": (0, 1)}
METRIC_FIELDS = ("support", "accuracy", "macro_f1", "balanced_accuracy", "log_loss",
                 "probabilities_available", "metric_status", "config_hash")
ID_FIELDS = ("stage", "model_id", "input_code", "target", "pitch_uid", "game_pk", "y_true", "y_pred")


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or ()), list(reader)


def row_digest(rows: list[dict], fields: tuple[str, ...]) -> str:
    values = sorted(tuple(str(row.get(field, "")) for field in fields) for row in rows)
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def array_signature(path: Path) -> dict:
    result = {"file_sha256": digest(path), "arrays": {}}
    with np.load(path, allow_pickle=False) as archive:
        for name in sorted(archive.files):
            array = np.asarray(archive[name])
            result["arrays"][name] = {
                "shape": list(array.shape), "dtype": str(array.dtype),
                "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
            }
    return result


def summarize_metrics(rows: list[dict]) -> list[dict]:
    fields = ("support", "accuracy", "macro_f1", "balanced_accuracy", "log_loss",
              "probabilities_available", "metric_status", "config_hash")
    return [
        {"model_id": row["model_id"], "input_code": row["input_code"],
         "target": row["target"], **{field: row.get(field, "") for field in fields}}
        for row in sorted(rows, key=lambda r: (r["model_id"], r["input_code"], r["target"]))
    ]


def compare_metrics(before: list[dict], after: list[dict]) -> dict:
    old = {(r["model_id"], r["input_code"], r["target"]): r for r in before}
    new = {(r["model_id"], r["input_code"], r["target"]): r for r in after}
    differences = []
    for key in sorted(set(old) | set(new)):
        if key not in old or key not in new:
            differences.append({"condition": list(key), "reason": "missing condition"})
            continue
        changed = {}
        for field in METRIC_FIELDS:
            left, right = old[key].get(field, ""), new[key].get(field, "")
            if field in {"support", "probabilities_available", "metric_status", "config_hash"}:
                same = str(left) == str(right)
            elif left in ("", None) or right in ("", None):
                same = left in ("", None) and right in ("", None)
            else:
                same = math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-12)
            if not same:
                changed[field] = {"before": left, "after": right}
        if changed:
            differences.append({"condition": list(key), "differences": changed})
    return {"before_conditions": len(old), "after_conditions": len(new),
            "exact_match": not differences, "differences": differences}


def probability_audit(fields: list[str], rows: list[dict]) -> dict:
    columns = [field for field in fields if field.startswith("probability_")]
    available = [r for r in rows if r.get("probabilities_available", "").lower() == "true"]
    result = {"probability_columns": columns, "available_rows": len(available), "by_target": {}}
    for target, labels in LABELS.items():
        selected = [r for r in available if r["target"] == target]
        complete = 0
        valid = 0
        for row in selected:
            values = [row.get(f"probability_{label}", "") for label in labels]
            if all(value not in ("", None) for value in values):
                complete += 1
                vector = np.asarray([float(value) for value in values])
                valid += bool(np.isfinite(vector).all() and np.all(vector >= 0)
                              and np.isclose(vector.sum(), 1.0, atol=1e-6))
        result["by_target"][target] = {
            "available_rows": len(selected), "complete_vectors": complete, "valid_vectors": int(valid),
        }
    return result


def check_exported_logloss(rows: list[dict], metrics: list[dict]) -> dict:
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["model_id"], row["input_code"], row["target"]), []).append(row)
    metric_map = {(r["model_id"], r["input_code"], r["target"]): r for r in metrics}
    errors = []
    checked = 0
    for key, group in grouped.items():
        metric = metric_map[key]
        if metric["probabilities_available"].lower() != "true":
            if metric.get("log_loss", ""):
                errors.append({"condition": list(key), "reason": "Q04-like row has unavailable probabilities but loss is recorded"})
            continue
        labels = LABELS[key[2]]
        losses = []
        for row in group:
            values = [row.get(f"probability_{label}", "") for label in labels]
            if any(value in ("", None) for value in values):
                errors.append({"condition": list(key), "pitch_uid": row["pitch_uid"], "reason": "incomplete vector"})
                continue
            probs = np.asarray([float(value) for value in values], dtype=np.float64)
            if not np.isfinite(probs).all() or np.any(probs < 0) or not np.isclose(probs.sum(), 1.0, atol=1e-6):
                errors.append({"condition": list(key), "pitch_uid": row["pitch_uid"], "reason": "invalid vector"})
                continue
            losses.append(-math.log(max(float(probs[labels.index(int(row["y_true"]))]), 1e-15)))
        if len(losses) == len(group):
            checked += 1
            if not math.isclose(float(np.mean(losses)), float(metric["log_loss"]), rel_tol=0, abs_tol=1e-12):
                errors.append({"condition": list(key), "reason": "exported probability log loss differs"})
    return {"conditions_checked": checked, "passed": not errors, "errors": errors}


def set_provisional_docs(reason: str) -> None:
    for path in (REPORTS / "coverage_report.md", ROOT / "README.md"):
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if line.startswith("| E3 |"):
                lines[i] = f"| E3 | PROVISIONAL_REPAIR_IN_PROGRESS | {reason} Test use 0. |"
            elif line.startswith("| E4 |") or line.startswith("| E5 |"):
                stage = line.split("|", 2)[1].strip()
                detail = line.split("|", 3)[3].strip() if line.count("|") >= 3 else ""
                lines[i] = f"| {stage} | PASSED_COMPARISON_PROVISIONAL | Existing fits retained; cross-stage comparison awaits E3 replay verification. {detail} |"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name in ("e4_summary.json", "e5_summary.json"):
        path = REPORTS / name
        if path.is_file():
            summary = read_json(path)
            summary["e3_comparison_status"] = "PROVISIONAL_E3_PROBABILITY_EXPORT_REPAIR"
            write_json(path, summary)


def update_attempt_counts(replay_counts: dict[str, int]) -> dict:
    import yaml
    registry_path = ROOT / "configs/model_registry.yaml"
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    previous = {m["id"]: int(m.get("attempt_count", 0)) for m in registry["models"]}
    lines = registry_path.read_text(encoding="utf-8").splitlines()
    current = None
    output = []
    for line in lines:
        if line.startswith("- id: "):
            current = line.split(":", 1)[1].strip()
        if current in replay_counts and line.startswith("  attempt_count:"):
            line = f"  attempt_count: {previous[current] + replay_counts[current]}"
        elif current in replay_counts and line.startswith("  status_reason:"):
            line = "  status_reason: " + json.dumps(
                f"E3 original fit matrix completed; probability-export repair replay added {replay_counts[current]} attempts. See reports/e3_repair_amendment.json.",
                ensure_ascii=False,
            )
        output.append(line)
    registry_path.write_text("\n".join(output) + "\n", encoding="utf-8")
    csv_path = REPORTS / "experiment_registry.csv"
    fields, rows = read_csv(csv_path)
    for row in rows:
        model_id = row.get("model_id")
        if model_id in replay_counts:
            row["attempt_count"] = str(int(row.get("attempt_count") or 0) + replay_counts[model_id])
            row["status_reason"] = f"E3 original fit matrix completed; probability-export repair replay added {replay_counts[model_id]} attempts. See reports/e3_repair_amendment.json."
    with csv_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return previous


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery-root", required=True)
    parser.add_argument("--split-directory", required=True)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("E3 replay requires the established Python 3.12 runtime")
    if AMENDMENT.exists():
        raise FileExistsError("Refusing to replace the original E3 repair amendment.")
    branch = __import__("subprocess").run(
        ["git", "branch", "--show-current"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    if branch != "cm":
        raise RuntimeError("E3 replay is allowed only on the local cm branch.")

    summary_path = REPORTS / "e3_summary.json"
    old_summary = read_json(summary_path)
    metric_path, prediction_path = REPORTS / "e3_metrics.csv", REPORTS / "e3_predictions_validation.csv"
    metric_fields, old_metrics = read_csv(metric_path)
    prediction_fields, old_predictions = read_csv(prediction_path)
    _, old_fits = read_csv(REPORTS / "e3_fit_log.csv")
    inputs_path = REPORTS / "e3_input_hashes.json"
    old_inputs = read_json(inputs_path)
    tracked = {
        "metrics": metric_path, "predictions": prediction_path, "summary": summary_path,
        "fit_log": REPORTS / "e3_fit_log.csv", "game_metrics": REPORTS / "e3_game_metrics.csv",
        "paired": REPORTS / "e3_paired_comparisons.csv", "per_class": REPORTS / "e3_per_class_metrics.csv",
        "confusions": REPORTS / "e3_confusion_matrices.csv", "input_hashes": inputs_path,
    }
    old_template = array_signature(ROOT / "outputs/e3_template.npz")
    old_distances = array_signature(ROOT / "outputs/e3_dtw_distances.npz")
    if len(old_metrics) != 40 or len(old_predictions) != 8440:
        raise RuntimeError("Original E3 outputs do not have 40 metric conditions and 8,440 Validation rows.")
    old_registry = {
        model["id"]: int(model.get("attempt_count", 0))
        for model in __import__("yaml").safe_load((ROOT / "configs/model_registry.yaml").read_text(encoding="utf-8"))["models"]
        if model["id"] in MODELS
    }
    old_probability_audit = probability_audit(prediction_fields, old_predictions)
    amendment = {
        "stage": "E3", "status": "REPAIR_IN_PROGRESS",
        "repair_reason": "The exporter used sample row index instead of fixed class label when naming probability columns; model predictions and aggregate metrics were computed before serialization.",
        "fixed_config_or_seed_changed": False,
        "test_data_used": False,
        "original": {
            "summary": old_summary,
            "artifact_sha256": {name: digest(path) for name, path in tracked.items()},
            "metric_rows": summarize_metrics(old_metrics),
            "prediction_rows": len(old_predictions),
            "prediction_identity_sha256": row_digest(old_predictions, ID_FIELDS),
            "probability_export_audit": old_probability_audit,
            "fit_log_rows": len(old_fits),
            "Q03_fit_seconds": {r["input_code"] + "_" + r["target"]: float(r["fit_seconds"]) for r in old_fits if r["model_id"] == "Q03"},
            "registry_attempt_counts": old_registry,
            "template_arrays": old_template, "distance_arrays": old_distances,
            "input_hash_identity_sha256": hashlib.sha256(json.dumps(old_inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        },
        "replay": {"status": "NOT_STARTED", "expected_fit_attempts": 40, "fixed_seed": 42},
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(AMENDMENT, amendment)
    set_provisional_docs(amendment["repair_reason"])
    old_summary["pre_repair_status"] = old_summary.get("status")
    old_summary["status"] = "REPAIR_IN_PROGRESS"
    old_summary["probability_export_repair"] = "Original status and summary preserved in reports/e3_repair_amendment.json."
    write_json(summary_path, old_summary)

    sys.path.insert(0, str(ROOT / "src"))
    from e1_data import load_e1_records
    from e1_pipeline import _verify_e0_gate
    from e3_data import load_e3_sequences
    from e3_pipeline import run_e3

    for name in ("e1_summary.json", "e2_summary.json"):
        if read_json(REPORTS / name).get("status") != "PASSED":
            raise RuntimeError(f"E3 replay blocked because {name} is not PASSED.")
    delivery, split = Path(args.delivery_root), Path(args.split_directory)
    _verify_e0_gate(delivery, split, ROOT)
    e1_data = load_e1_records(delivery, split)
    data = load_e3_sequences(delivery, e1_data)
    if data.test_target_values_parsed != 0 or any(r["split"] not in {"train", "validation"} for r in data.records):
        raise RuntimeError("E3 replay refuses Test target values or Test input records.")
    write_json(inputs_path, {"source": "approved delivery clean NPZ files; Train/Validation only", "files": data.input_hashes})
    input_ids_match = row_digest(old_inputs["files"], ("pitch_uid", "clean_npz_sha256", "source_pkh_idx", "source_fs_idx")) == row_digest(
        data.input_hashes, ("pitch_uid", "clean_npz_sha256", "source_pkh_idx", "source_fs_idx"))
    amendment["replay"] = {
        "status": "FITTING", "expected_fit_attempts": 40, "fixed_seed": 42,
        "train_pitches": sum(r["split"] == "train" for r in data.records),
        "validation_pitches": sum(r["split"] == "validation" for r in data.records),
        "test_records": 0, "test_target_values_parsed": 0,
        "input_identity_matches_original": input_ids_match,
    }
    write_json(AMENDMENT, amendment)
    try:
        replay = run_e3(data, REPORTS)
    except Exception as exc:
        amendment["replay"].update({"status": "FAILED", "exception_type": type(exc).__name__, "error": str(exc)})
        write_json(AMENDMENT, amendment)
        raise

    _, new_metrics = read_csv(metric_path)
    new_fields, new_predictions = read_csv(prediction_path)
    _, new_fits = read_csv(REPORTS / "e3_fit_log.csv")
    _, losses = read_csv(REPORTS / "e3_training_loss.csv")
    from e6_analysis import normalize_prediction
    normalized = [normalize_prediction(row, stage="E3") for row in new_predictions]
    metric_result = compare_metrics(old_metrics, new_metrics)
    prediction_result = {
        "rows_before": len(old_predictions), "rows_after": len(new_predictions),
        "class_labels_and_pitch_game_identity_match": row_digest(old_predictions, ID_FIELDS) == row_digest(new_predictions, ID_FIELDS),
        "before_sha256": row_digest(old_predictions, ID_FIELDS),
        "after_sha256": row_digest(new_predictions, ID_FIELDS),
    }
    probability_result = probability_audit(new_fields, new_predictions)
    logloss_result = check_exported_logloss(new_predictions, new_metrics)
    new_template = array_signature(ROOT / "outputs/e3_template.npz")
    new_distances = array_signature(ROOT / "outputs/e3_dtw_distances.npz")
    arrays_identical = old_template["arrays"] == new_template["arrays"] and old_distances["arrays"] == new_distances["arrays"]
    shapelet = [r for r in new_fits if r["model_id"] == "Q03"]
    shapelet_result = {
        "fits": len(shapelet), "all_done": len(shapelet) == 4 and all(r["status"] == "DONE" for r in shapelet),
        "fit_seconds": {r["input_code"] + "_" + r["target"]: float(r["fit_seconds"]) for r in shapelet},
        "all_within_120_seconds": len(shapelet) == 4 and all(float(r["fit_seconds"]) <= 120.0 for r in shapelet),
        "fixed_contract": "300 candidates, <=20 retained, transform cap 1 minute, fit cap 2 minutes, seed 42",
    }
    loss_conditions = {(r["model_id"], r["input_code"], r["target"]) for r in losses}
    curve_result = {
        "rows": len(losses), "expected_rows": 480, "fit_conditions": len(loss_conditions),
        "expected_fit_conditions": 24,
        "epochs_1_to_20_each": all(
            {int(r["epoch"]) for r in losses if (r["model_id"], r["input_code"], r["target"]) == key} == set(range(1, 21))
            for key in loss_conditions
        ),
        "seed_42_only": all(int(r["seed"]) == 42 for r in losses),
    }
    probabilities_complete = (
        probability_result["by_target"]["zone_id"]["valid_vectors"] == 3798
        and probability_result["by_target"]["outside"]["valid_vectors"] == 3798
    )
    passed = (
        replay["status"] == "PASSED" and replay["completed_fit_count"] == 40
        and metric_result["exact_match"] and prediction_result["class_labels_and_pitch_game_identity_match"]
        and logloss_result["passed"] and probabilities_complete and input_ids_match and arrays_identical
        and len(normalized) == 8440
        and shapelet_result["all_done"] and shapelet_result["all_within_120_seconds"]
        and curve_result["rows"] == 480 and curve_result["fit_conditions"] == 24
        and curve_result["epochs_1_to_20_each"] and curve_result["seed_42_only"]
        and data.test_target_values_parsed == 0
    )
    replay["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
    replay["git_branch"] = branch
    replay["git_commit_before_replay"] = __import__("subprocess").run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    replay["e1_status"] = replay["e2_status"] = "PASSED"
    replay["predeclared_plan"] = old_summary.get("predeclared_plan")
    replay["repair_replay"] = {
        "reason": "probability export indexing correction; same inputs, configurations and seeds",
        "initial_fit_attempts": 40, "repair_replay_fit_attempts": 40, "cumulative_fit_attempts": 80,
        "metrics_match": metric_result["exact_match"],
        "predicted_classes_match": prediction_result["class_labels_and_pitch_game_identity_match"],
        "probability_loss_check_passed": logloss_result["passed"],
        "training_loss_rows": len(losses), "test_data_used": False,
        "E6_prediction_loader_rows": len(normalized),
    }
    write_json(REPORTS / "e3_summary.json", replay)

    attempt_counts = {model_id: 4 for model_id in MODELS}
    previous_attempts = update_attempt_counts(attempt_counts)
    run_manifest_path = REPORTS / "run_manifest.json"
    run_manifest = read_json(run_manifest_path) if run_manifest_path.is_file() else {}
    run_manifest.update({
        "e3_model_fits": replay["completed_fit_count"],
        "e3_initial_fit_attempts": 40, "e3_repair_replay_fit_attempts": 40,
        "e3_cumulative_fit_attempts": 80,
        "e3_repair_reason": amendment["repair_reason"],
        "e3_repair_status": "REPLAYED",
        "e3_replay_metrics_match_original": metric_result["exact_match"],
        "e3_replay_predicted_classes_match_original": prediction_result["class_labels_and_pitch_game_identity_match"],
        "e3_test_target_values_parsed": 0, "e3_test_predictions": 0, "e3_test_metrics": 0,
    })
    write_json(run_manifest_path, run_manifest)
    amendment.update({
        "status": "PASSED_WITH_AMENDMENT" if passed else "REPAIR_REVIEW_REQUIRED",
        "replay": {
            "status": "PASSED" if passed else "REVIEW_REQUIRED",
            "completed_fits": replay["completed_fit_count"], "attempts_per_model": attempt_counts,
            "registry_attempts_before": previous_attempts, "metric_comparison": metric_result,
            "prediction_comparison": prediction_result, "probability_export_audit_after": probability_result,
            "exported_probability_log_loss_check": logloss_result,
            "E6_prediction_loader_rows": len(normalized),
            "input_identity_matches_original": input_ids_match,
            "input_hash_file_sha256_before": amendment["original"]["artifact_sha256"]["input_hashes"],
            "input_hash_file_sha256_after": digest(inputs_path),
            "template_arrays_identical": old_template["arrays"] == new_template["arrays"],
            "distance_arrays_identical": old_distances["arrays"] == new_distances["arrays"],
            "shapelet_time_contract": shapelet_result, "training_loss_curve_check": curve_result,
            "test_target_values_parsed": 0, "test_predictions": 0, "test_metrics": 0,
            "artifacts_after_sha256": {name: digest(path) for name, path in tracked.items() if path.is_file()}
                | {"training_loss": digest(REPORTS / "e3_training_loss.csv")},
        },
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    write_json(AMENDMENT, amendment)

    note = "E3 predicted classes and aggregate metrics match the original run." if passed else "E3 replay differences remain under review; E6/Test are blocked."
    for name in ("e4_summary.json", "e5_summary.json"):
        path = REPORTS / name
        if path.is_file():
            summary = read_json(path)
            summary["e3_comparison_status"] = "REVALIDATED_IDENTICAL" if passed else "PROVISIONAL_REVIEW_REQUIRED"
            summary["e3_comparison_note"] = note
            write_json(path, summary)

    if passed:
        coverage = REPORTS / "coverage_report.md"
        lines = coverage.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if line.startswith("| E3 |"):
                lines[i] = "| E3 | PASSED_WITH_AMENDMENT | 40/40 fixed-config replay fits; complete probabilities restored; metrics/predicted classes match; 480 Train loss points; Test use 0. |"
            elif line.startswith("| E4 |") or line.startswith("| E5 |"):
                stage = line.split("|", 2)[1].strip()
                detail = line.split("|", 3)[3].strip() if line.count("|") >= 3 else ""
                detail = detail.replace("Existing fits retained; cross-stage comparison awaits E3 replay verification.", "").strip()
                lines[i] = f"| {stage} | PASSED | {note} {detail} |"
        coverage.write_text("\n".join(lines) + "\n", encoding="utf-8")
        readme = ROOT / "README.md"
        lines = readme.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if line.startswith("| E3 |"):
                lines[i] = "| E3 | PASSED_WITH_AMENDMENT | 40/40 fixed replay fits; corrected probability export; metrics/class predictions match; 480 Train loss points; Test use 0. |"
            elif line.startswith("| E4 |") or line.startswith("| E5 |"):
                stage = line.split("|", 2)[1].strip()
                detail = line.split("|", 3)[3].strip() if line.count("|") >= 3 else ""
                detail = detail.replace("Existing fits retained; cross-stage comparison awaits E3 replay verification.", "").strip()
                lines[i] = f"| {stage} | PASSED | {note} {detail} |"
        readme.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": amendment["status"], "completed_fits": replay["completed_fit_count"],
        "metrics_match": metric_result["exact_match"],
        "predicted_classes_match": prediction_result["class_labels_and_pitch_game_identity_match"],
        "probability_log_loss_check": logloss_result["passed"],
        "complete_valid_probability_rows": sum(v["valid_vectors"] for v in probability_result["by_target"].values()),
        "training_loss_rows": len(losses),
        "shapelet_max_fit_seconds": max(shapelet_result["fit_seconds"].values(), default=0),
        "test_target_values_parsed": 0, "E6/Test_allowed": False,
        "report": "reports/e3_repair_amendment.json",
    }, ensure_ascii=False, indent=2))
    if not passed:
        raise RuntimeError("E3 replay requires independent review; E6 and Test remain blocked.")


if __name__ == "__main__":
    main()
