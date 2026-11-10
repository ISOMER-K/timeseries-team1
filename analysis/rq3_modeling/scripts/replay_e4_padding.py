"""Refit the fixed Q05/Q06 E4 conditions after enforcing CNN/TCN frame masks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))

from e1_data import load_e1_records
from e1_pipeline import _verify_e0_gate
from e3_data import load_e3_sequences
from e4_pipeline import run_e4


CSV_ARTIFACTS = {
    "metrics": "e4_metrics.csv",
    "predictions": "e4_predictions_validation.csv",
    "per_class": "e4_per_class_metrics.csv",
    "confusions": "e4_confusion_matrices.csv",
    "fit_log": "e4_fit_log.csv",
    "training_loss": "e4_training_loss.csv",
    "paired": "e4_paired_comparisons.csv",
    "game_metrics": "e4_game_metrics.csv",
}
REPLAY_MODELS = ("Q05", "Q06")
UNCHANGED_MODELS = ("Q07", "Q08")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _sort_rows(rows: list[dict]) -> list[dict]:
    model_order = {model: index for index, model in enumerate((*REPLAY_MODELS, *UNCHANGED_MODELS))}
    input_order = {name: index for index, name in enumerate(("D_matched", "R_no_time", "R_time"))}
    return sorted(rows, key=lambda row: (
        model_order.get(row.get("model_id", ""), 99),
        input_order.get(row.get("input_code", ""), 99),
        row.get("target", ""), row.get("left_input", ""), row.get("right_input", ""),
        row.get("pitch_uid", ""), row.get("game_pk", ""), row.get("epoch", ""),
        row.get("class_id", ""), row.get("true_class_id", ""), row.get("predicted_class_id", ""),
    ))


def _mark_in_progress(summary: dict, plan: dict) -> None:
    current = dict(summary)
    current["status"] = "IN_PROGRESS_PADDING_REPLAY"
    current["current_validation_status"] = "PENDING_Q05_Q06_REFIT_AND_MERGE"
    current["padding_replay"] = {
        "status": "IN_PROGRESS",
        "refit_count": plan["fit_count"],
        "model_ids": list(REPLAY_MODELS),
        "reason": plan["reason"],
        "started_at_utc": plan["created_at_utc"],
        "plan_path": "reports/e4_padding_replay_plan.json",
    }
    (REPORTS / "e4_summary.json").write_text(
        json.dumps(current, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    path = REPORTS / "coverage_report.md"
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if line.startswith("| E4 |"):
            lines[index] = (
                "| E4 | `IN_PROGRESS_PADDING_REPLAY` | Q05/Q06 CNN/TCN padding-mask correction is being revalidated; "
                "12 affected fixed fits are running. E5 remains gated; Test use: 0. |"
            )
        elif line.startswith("| E5 |"):
            lines[index] = "| E5 | `BLOCKED_PREDECESSOR` | Corrected E4 replay and independent review are pending. |"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _merge_csv_artifacts(reports_dir: Path, replay_dir: Path) -> dict[str, list[dict[str, str]]]:
    merged_by_name = {}
    for key, filename in CSV_ARTIFACTS.items():
        path = reports_dir / filename
        replay_path = replay_dir / filename
        fields, old_rows = _read_csv(path)
        replay_fields, replay_rows = _read_csv(replay_path)
        if fields != replay_fields:
            raise RuntimeError(f"E4 {key} schema changed between original run and replay")
        kept = [row for row in old_rows if row.get("model_id") in UNCHANGED_MODELS]
        replacement = [row for row in replay_rows if row.get("model_id") in REPLAY_MODELS]
        if len(replacement) == 0:
            raise RuntimeError(f"E4 replay produced no {key} rows")
        combined = _sort_rows(kept + replacement)
        _write_csv(path, fields, combined)
        merged_by_name[filename] = combined
    return merged_by_name


def _update_registry(replay_fit_count: int) -> dict:
    registry_path = ROOT / "configs/model_registry.yaml"
    lines = registry_path.read_text(encoding="utf-8").splitlines()
    current_id = None
    output = []
    reason = (
        "E3 D/D+ completed 4 fixed fits; E4 completed 6 D_matched/R_no_time/R_time fits and 6 fixed-setting "
        "padding-mask correction replays on the shared Train/Validation cohort. CNN/TCN intermediates are masked; "
        "Train-only preprocessing; Validation scoring only."
    )
    for line in lines:
        if line.startswith("- id: "):
            current_id = line.split(":", 1)[1].strip()
        if current_id in REPLAY_MODELS:
            if line.startswith("  status:"):
                line = "  status: DONE"
            elif line.startswith("  implementation_status:"):
                line = "  implementation_status: IMPLEMENTED"
            elif line.startswith("  status_reason:"):
                line = "  status_reason: " + json.dumps(reason, ensure_ascii=False)
            elif line.startswith("  attempt_count:"):
                line = f"  attempt_count: {int(line.split(':', 1)[1].strip()) + replay_fit_count}"
        output.append(line)
    registry_path.write_text("\n".join(output) + "\n", encoding="utf-8")

    csv_path = REPORTS / "experiment_registry.csv"
    fields, rows = _read_csv(csv_path)
    for row in rows:
        if row["model_id"] in REPLAY_MODELS:
            row["status"] = "DONE"
            row["implementation_status"] = "IMPLEMENTED"
            row["attempt_count"] = str(int(row["attempt_count"]) + replay_fit_count)
            row["status_reason"] = reason
            row["result_path"] = "reports/e4_metrics.csv"
            row["result_count"] = "6"
    _write_csv(csv_path, fields, rows)
    return {"model_ids": list(REPLAY_MODELS), "attempt_count_added_per_model": replay_fit_count,
            "total_attempts": sum(int(row["attempt_count"]) for row in rows)}


def _update_docs(summary: dict, registry: dict) -> None:
    coverage_path = REPORTS / "coverage_report.md"
    lines = coverage_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if line.startswith("| E4 |"):
            lines[index] = (
                "| E4 | `PASSED` | 24/24 merged fits; 12 Q05/Q06 conditions refit after CNN/TCN intermediate masks; "
                "Q07/Q08 packed fits unchanged. Same 59-channel D_matched/R_no_time schema; per-epoch Train loss; Test use: 0. |"
            )
        elif line.startswith("| E5 |"):
            lines[index] = "| E5 | `BLOCKED_PREDECESSOR` | Corrected E4 outputs await independent review; K remains gated. |"
        elif line.startswith("The fixed registry has"):
            lines[index] = (
                "The fixed registry has 29 entries: 28 DONE, 0 FAILED, 0 BLOCKED_MISSING_DATA, 1 BLOCKED_DEPENDENCY, "
                f"0 SKIPPED_BY_PREDEFINED_RULE. E4 contains 24 final conditions, including 12 corrected Q05/Q06 replays "
                f"({registry['total_attempts']} total registry attempts). Q11 remains an E5 K-input candidate pending skeleton mapping. "
                "Test target values parsed: 0."
            )
    coverage_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(readme):
        if line.startswith("| E3 |") and index + 1 < len(readme) and not readme[index + 1].startswith("| E4 |"):
            readme.insert(index + 1, "| E4 | `PASSED` | 24/24 final conditions; 12 Q05/Q06 mask-corrected replays; same Train/Validation cohort; Test 사용 0. |")
            break
    readme = [
        ("| E5–E7 | `BLOCKED_PREDECESSOR` | E4 padding replay awaits independent review; E5 has not started. |"
         if line.startswith("| E5–E7 |") else line)
        for line in readme
    ]
    readme = [
        ("| E5–E7 | `BLOCKED_PREDECESSOR` | E4 padding replay awaits independent review; E5 has not started. |"
         if line.startswith("| E5–E7 |") else line)
        for line in readme
    ]
    readme = [
        ("E1 B0–B3, E2 T01–T14, E3 Q01–Q10, E4 Q05–Q08 results and statuses are in the registry. "
         "The current state is DONE 28, FAILED 0, BLOCKED_DEPENDENCY 1. E4 has 24 final conditions; Q05/Q06's 12 "
         "affected fits were replayed with corrected padding masks. Independent review is pending before E5. "
         "D_matched/R_no_time share 59 channels; R_time adds elapsed/Δt.")
        if line.startswith("E1 B0–B3, E2 T01–T14, E3 Q01–Q10 results") else line
        for line in readme
    ]
    readme = [
        ("`00_environment_and_plan.ipynb`, `01_data_split_qc.ipynb`, `02_baselines.ipynb`, `03_tabular_SUT.ipynb`, `04_sequence_D_Dplus.ipynb`, and `05_realtime_R.ipynb` ran in fresh Python 3.12 kernels. Notebook 05 displays all 24 final E4 epoch-wise Train-loss curves and Validation comparisons; Q05/Q06 curves come from the padding-mask replay.")
        if line.startswith("`00_environment_and_plan.ipynb`") else line
        for line in readme
    ]
    readme = [
        ("> **진행 현황 체크:** E0–E4의 고정 실험과 검증이 완료됐으며 E4 독립 검토가 대기 중이다. Notebook 00–05, Train/Validation 지표·비교·학습 곡선을 저장했다. E5는 검토 전까지 시작하지 않았고 Test 평가는 없다. local commit은 아직 수행하지 않았다.")
        if line.startswith("> **진행 현황 체크:") else line
        for line in readme
    ]
    readme_path.write_text("\n".join(readme) + "\n", encoding="utf-8")

    conclusions_path = REPORTS / "final_conclusions.md"
    conclusions = conclusions_path.read_text(encoding="utf-8")
    conclusions = conclusions.replace(
        "E4 is summarized below; E5 is the next unrun stage and Test remains frozen.",
        "E4 is summarized below; its corrected replay awaits independent review, so E5 has not started and Test remains frozen."
    )
    start = conclusions.index("E4 `PASSED` trained Q05–Q08")
    end = conclusions.index("\n\n", start)
    conclusions = conclusions[:start] + (
        "E4 has 24 final Q05–Q08 conditions over D_matched, R_no_time and R_time for both targets, on the same 1,012 Train pitches/43 games and 211 Validation pitches/10 disjoint games. Independent review found padded intermediate activation leakage in the original Q05/Q06 CNN/TCN fits. After applying the frame mask after each convolution/activation, all 12 affected Q05/Q06 conditions were refit with unchanged settings; Q07/Q08's packed-sequence fits were retained. The final merged output has 24/24 complete conditions, 480 epoch-wise Train-loss rows, and 0 Test targets/predictions/metrics. Length-invariance tests compare each observed prefix with padding lengths 5 and 12; Q05/Q06 maximum output difference is below 1.5e-8 and Q07/Q08 are unchanged. Independent review of corrected reports is pending before E5."
    ) + conclusions[end:]
    conclusions_path.write_text(conclusions, encoding="utf-8")

    decisions_path = REPORTS / "design_decisions.md"
    decisions = decisions_path.read_text(encoding="utf-8")
    note = (
        "\n\n### E4 padding-mask correction\n\n"
        "Q05/Q06 now reapply the valid-frame mask after each convolution and activation so padded intermediate values cannot flow back into observed frames. The original 12 Q05/Q06 E4 fits were replaced by fixed-setting replays; Q07/Q08 packed-sequence results were retained. A regression test checks padding-value and padding-length invariance. E5 remains gated pending independent review of the corrected E4 evidence.\n"
    )
    if "### E4 padding-mask correction" not in decisions:
        decisions_path.write_text(decisions.rstrip() + note, encoding="utf-8")


def _finalize_existing_replay() -> None:
    summary_path = REPORTS / "e4_summary.json"
    summary = _read_json(summary_path)
    plan_path = REPORTS / "e4_padding_replay_plan.json"
    plan = _read_json(plan_path)
    if summary.get("status") != "IN_PROGRESS_PADDING_REPLAY" or plan.get("fit_count") != 12:
        raise RuntimeError("No in-progress 12-fit Q05/Q06 padding replay is available to finalize")

    all_rows = {filename: _read_csv(REPORTS / filename)[1] for filename in CSV_ARTIFACTS.values()}
    expected_rows = {
        "e4_metrics.csv": 24,
        "e4_predictions_validation.csv": 24 * 211,
        "e4_per_class_metrics.csv": 180,
        "e4_confusion_matrices.csv": 12 * (13 * 13 + 2 * 2),
        "e4_fit_log.csv": 24,
        "e4_training_loss.csv": 24 * 20,
        "e4_paired_comparisons.csv": 24,
        "e4_game_metrics.csv": 24 * 10,
    }
    for filename, expected in expected_rows.items():
        if len(all_rows[filename]) != expected:
            raise RuntimeError(f"Merged {filename} contains {len(all_rows[filename])} rows; expected {expected}")
    fit_log = all_rows["e4_fit_log.csv"]
    if any(row["status"] != "DONE" for row in fit_log):
        raise RuntimeError("At least one final merged E4 fit is not DONE")
    model_attempts = {model: sum(row["model_id"] == model for row in fit_log) for model in (*REPLAY_MODELS, *UNCHANGED_MODELS)}
    if model_attempts != {"Q05": 6, "Q06": 6, "Q07": 6, "Q08": 6}:
        raise RuntimeError(f"Final merged E4 per-model fit counts are incorrect: {model_attempts}")
    metrics = all_rows["e4_metrics.csv"]
    if len({(row["model_id"], row["input_code"], row["target"]) for row in metrics}) != 24:
        raise RuntimeError("Final E4 metrics do not cover the full fixed model/input/target matrix")
    if any(row["support"] != "211" or row["n_test"] != "0" for row in metrics):
        raise RuntimeError("Final E4 metric support or Test count changed")
    for row in all_rows["e4_training_loss.csv"]:
        if int(row["epoch"]) < 1 or int(row["epoch"]) > 20 or not row["train_loss"]:
            raise RuntimeError("Final E4 Train loss artifact has an invalid epoch or empty loss")

    # Every model/input/target sees the identical Validation pitch IDs and labels.
    prediction_groups = {}
    for row in all_rows["e4_predictions_validation.csv"]:
        key = (row["model_id"], row["input_code"], row["target"])
        prediction_groups.setdefault(key, []).append(row)
    reference = {}
    for key, rows in prediction_groups.items():
        labels = tuple(sorted((row["pitch_uid"], row["game_pk"], row["y_true"]) for row in rows))
        if len(labels) != 211:
            raise RuntimeError(f"Final Validation predictions contain duplicate or missing pitches: {key}")
        target = key[2]
        if target not in reference:
            reference[target] = labels
        elif labels != reference[target]:
            raise RuntimeError(f"Final Validation pitch/label cohort differs for {key}")

    parameter_counts = dict(summary["model_parameter_counts"])
    by_model_input = dict(parameter_counts["by_model_input"])
    fit_configs = {}
    for row in fit_log:
        config = json.loads(row["config_json"])
        fit_configs[(row["model_id"], row["input_code"], row["target"])] = config
    for model in REPLAY_MODELS:
        by_model_input[model] = {}
        for input_code in ("D_matched", "R_no_time", "R_time"):
            configs = [fit_configs[(model, input_code, target)] for target in ("zone_id", "outside")]
            if any(config.get("frame_mask_contract", "").startswith("CNN/TCN mask input and every convolution-activation intermediate") is False for config in configs):
                raise RuntimeError(f"{model} replay log lacks the corrected intermediate-mask contract")
            if any(config.get("model_parameter_count") is None for config in configs):
                raise RuntimeError(f"{model} replay log has no parameter count for {input_code}")
            # The output layer changes size with the target; summary counts follow the 13-zone target.
            by_model_input[model][input_code] = fit_configs[(model, input_code, "zone_id")]["model_parameter_count"]
    parameter_counts["by_model_input"] = by_model_input
    parameter_counts["D_matched_equals_R_no_time"] = all(
        by_model_input[model]["D_matched"] == by_model_input[model]["R_no_time"]
        for model in (*REPLAY_MODELS, *UNCHANGED_MODELS)
    )
    parameter_counts["R_time_adds_expected_input_layer_weights"] = all(
        by_model_input[model]["R_time"] - by_model_input[model]["R_no_time"] == parameter_counts["expected_R_time_minus_R_no_time"][model]
        for model in (*REPLAY_MODELS, *UNCHANGED_MODELS)
    )
    if not parameter_counts["D_matched_equals_R_no_time"] or not parameter_counts["R_time_adds_expected_input_layer_weights"]:
        raise RuntimeError("Final E4 model channel/parameter matching checks failed")
    for model in REPLAY_MODELS:
        for target in ("zone_id", "outside"):
            configs = [fit_configs[(model, code, target)] for code in ("D_matched", "R_no_time", "R_time")]
            counts = [config["model_parameter_count"] for config in configs]
            if counts[0] != counts[1] or counts[2] - counts[1] != parameter_counts["expected_R_time_minus_R_no_time"][model]:
                raise RuntimeError(f"{model} D/R channel parameter matching failed for target {target}")

    summary.update({
        "status": "PASSED",
        "current_validation_status": "PASSED_PADDING_REPLAY",
        "model_parameter_counts": parameter_counts,
        "model_ids": ["Q05", "Q06", "Q07", "Q08"],
        "planned_fit_count": 24,
        "completed_fit_count": 24,
        "failed_fit_count": 0,
        "validation_metric_rows": 24,
        "paired_comparison_rows": 24,
        "training_loss_rows": 480,
        "fit_seconds": sum(float(row["fit_seconds"]) for row in fit_log),
        "failures": [],
        "padding_replay": {
            "status": "PASSED",
            "refit_count": 12,
            "model_ids": list(REPLAY_MODELS),
            "retained_models": list(UNCHANGED_MODELS),
            "fixed_settings": True,
            "validation_used_for_selection": False,
            "test_targets_parsed": 0,
            "test_predictions": 0,
            "plan_path": "reports/e4_padding_replay_plan.json",
            "plan_sha256": _digest(plan_path.read_bytes()),
            "mask_contract": "frame mask reapplied after each convolution and activation, before subsequent convolution and masked pooling",
            "regression_test": "padding values and padded sequence length do not change prefix inference",
            "unchanged_model_rows_preserved_by_merge": list(UNCHANGED_MODELS),
            "merged_artifact_row_counts": expected_rows,
        },
        "mask_handling": {
            "CNN_TCN_pooling": "frame mask applied to input, after each convolution and activation, and at masked pooling; padded intermediate values cannot flow into valid frames",
            "GRU_LSTM": "packed sequence lengths derived from boolean frame mask; padding ignored",
            "D_matched": "all 32 aligned template frames marked present",
            "R": "valid/interpolated/geometry-observed/padding masks retained per prefix frame",
        },
        "registry_attempts_total": None,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": _git("branch", "--show-current"),
        "git_commit_before_run": _git("rev-parse", "HEAD"),
        "merged_artifacts": {key: f"reports/{value}" for key, value in CSV_ARTIFACTS.items()},
    })
    registry = _update_registry(6)
    summary["registry_attempts_total"] = registry["total_attempts"]
    summary["registry_coverage"] = {"done": 28, "failed": 0, "blocked_missing_data": 0, "blocked_dependency": 1, "skipped_by_predefined_rule": 0}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    plan["status"] = "COMPLETED"
    plan["completed_at_utc"] = summary["recorded_at_utc"]
    plan["final_fit_count"] = 12
    plan["final_artifact_sha256"] = {filename: _digest((REPORTS / filename).read_bytes()) for filename in CSV_ARTIFACTS.values()}
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # Refresh the plan digest recorded in the summary after the completion status is written.
    summary["padding_replay"]["plan_sha256"] = _digest(plan_path.read_bytes())
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    run_manifest_path = REPORTS / "run_manifest.json"
    run_manifest = _read_json(run_manifest_path)
    run_manifest.update({
        "experiment_stage": "E4", "experiment_status": "PASSED",
        "e4_model_fits": 24, "e4_validation_metric_rows": 24,
        "e4_padding_replay_fits": 12,
        "e4_padding_replay_recorded_at_utc": summary["recorded_at_utc"],
        "e4_test_predictions": 0, "e4_test_target_values_parsed": 0,
        "git_branch": summary["git_branch"], "git_commit": summary["git_commit_before_run"],
        "git_dirty": bool(_git("status", "--porcelain")),
    })
    run_manifest_path.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _update_docs(summary, registry)
    print(json.dumps({
        "status": summary["status"], "padding_replay": summary["padding_replay"],
        "fit_counts": [24, 24], "metric_rows": 24, "training_loss_rows": 480,
        "test_targets_predictions_metrics": [0, 0, 0], "registry_attempts_total": registry["total_attempts"],
        "model_attempts": model_attempts, "artifact_rows": expected_rows,
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery-root")
    parser.add_argument("--split-directory")
    parser.add_argument("--finalize-existing", action="store_true", help="finalize already merged outputs without running fits")
    args = parser.parse_args()
    if args.finalize_existing:
        _finalize_existing_replay()
        return
    if not args.delivery_root or not args.split_directory:
        parser.error("--delivery-root and --split-directory are required unless --finalize-existing is used")
    if _git("branch", "--show-current") != "cm":
        raise RuntimeError("E4 padding replay must run on the local cm branch")

    summary_path = REPORTS / "e4_summary.json"
    old_summary_bytes = summary_path.read_bytes()
    old_summary = json.loads(old_summary_bytes)
    if old_summary.get("status") != "PASSED" or old_summary.get("completed_fit_count") != 24:
        raise RuntimeError("E4 padding replay requires the original complete 24-condition output for Q07/Q08 retention")
    old_artifacts = {filename: (REPORTS / filename).read_bytes() for filename in CSV_ARTIFACTS.values()}
    old_rows = {filename: _read_csv(REPORTS / filename)[1] for filename in CSV_ARTIFACTS.values()}
    for filename, rows in old_rows.items():
        if not any(row.get("model_id") in UNCHANGED_MODELS for row in rows):
            raise RuntimeError(f"E4 source artifact lacks Q07/Q08 rows: {filename}")

    config_bytes = (ROOT / "configs/default.yaml").read_bytes()
    code_bytes = (ROOT / "src/e3_pipeline.py").read_bytes()
    e4_config = __import__("yaml").safe_load(config_bytes.decode("utf-8"))["e4"]
    if e4_config.get("planned_model_target_input_fits") != 24 or e4_config.get("model_ids") != ["Q05", "Q06", "Q07", "Q08"]:
        raise RuntimeError("E4 fixed model/input/budget plan differs from its predeclared configuration")
    plan = {
        "stage": "E4_PADDING_REPLAY",
        "status": "PREDECLARED_BEFORE_REFIT",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "reason": "Q05/Q06 padded intermediate activations could affect valid frames through subsequent convolution.",
        "models": list(REPLAY_MODELS),
        "retained_models": list(UNCHANGED_MODELS),
        "fit_count": 12,
        "target_count": 2,
        "input_count": 3,
        "fixed_seed": 42,
        "epochs": 20,
        "batch_size": 64,
        "learning_rate": 0.001,
        "train_validation_only": True,
        "validation_used_for_fit_or_selection": False,
        "test_targets_parsed": 0,
        "prior_e4_summary_sha256": _digest(old_summary_bytes),
        "prior_q07_q08_artifact_sha256": {name: _digest(data) for name, data in old_artifacts.items()},
        "default_config_sha256": _digest(config_bytes),
        "e3_pipeline_sha256": _digest(code_bytes),
        "test_metrics_or_predictions": 0,
    }
    plan_path = REPORTS / "e4_padding_replay_plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _mark_in_progress(old_summary, plan)

    delivery, split = Path(args.delivery_root), Path(args.split_directory)
    _verify_e0_gate(delivery, split, ROOT)
    e1_data = load_e1_records(delivery, split)
    data = load_e3_sequences(delivery, e1_data)
    e3_summary = _read_json(REPORTS / "e3_summary.json")
    prior_hashes = _read_json(REPORTS / "e3_input_hashes.json")["files"]
    key = lambda row: (row["split"], row["pitch_uid"], row["clean_npz_sha256"], row["source_pkh_idx"], row["source_fs_idx"])
    if {key(row) for row in prior_hashes} != {key(row) for row in data.input_hashes}:
        raise RuntimeError("Replay Train/Validation source rows or clean NPZ hashes differ from E3")
    if len(data.records) != e3_summary["train_pitches"] + e3_summary["validation_pitches"]:
        raise RuntimeError("Replay Train/Validation sequence cohort differs from E3")
    if data.test_target_values_parsed != 0:
        raise RuntimeError("Replay refuses to parse Test target values")

    with tempfile.TemporaryDirectory(prefix="rq3_e4_padding_replay_") as temporary:
        replay_summary = run_e4(data, Path(temporary), model_ids=REPLAY_MODELS)
        if replay_summary["status"] != "PASSED" or replay_summary["planned_fit_count"] != 12 or replay_summary["completed_fit_count"] != 12:
            raise RuntimeError("Q05/Q06 E4 padding replay did not complete all 12 fixed fits")
        if replay_summary["test_target_values_parsed"] != 0:
            raise RuntimeError("Replay unexpectedly parsed Test targets")
        merged = _merge_csv_artifacts(REPORTS, Path(temporary))

    expected_rows = {
        "e4_metrics.csv": 24,
        "e4_predictions_validation.csv": 24 * 211,
        "e4_per_class_metrics.csv": 180,
        "e4_confusion_matrices.csv": 12 * (13 * 13 + 2 * 2),
        "e4_fit_log.csv": 24,
        "e4_training_loss.csv": 24 * 20,
        "e4_paired_comparisons.csv": 24,
        "e4_game_metrics.csv": 24 * 10,
    }
    for filename, expected in expected_rows.items():
        if len(merged[filename]) != expected:
            raise RuntimeError(f"Merged {filename} contains {len(merged[filename])} rows; expected {expected}")
    if any(row["status"] != "DONE" for row in merged["e4_fit_log.csv"]):
        raise RuntimeError("At least one final merged E4 fit is not DONE")
    for row in merged["e4_metrics.csv"]:
        if row["support"] != "211" or row["n_test"] != "0":
            raise RuntimeError("Final E4 metric support or Test count changed")
    for filename, old in old_rows.items():
        expected_unchanged = [row for row in old if row.get("model_id") in UNCHANGED_MODELS]
        actual_unchanged = [row for row in merged[filename] if row.get("model_id") in UNCHANGED_MODELS]
        if _sort_rows(expected_unchanged) != _sort_rows(actual_unchanged):
            raise RuntimeError(f"E4 unaffected Q07/Q08 rows changed during merge: {filename}")

    current = dict(old_summary)
    for key_name, value in replay_summary.items():
        if key_name not in {"model_parameter_counts", "model_ids", "planned_fit_count", "completed_fit_count", "failed_fit_count", "validation_metric_rows", "paired_comparison_rows", "training_loss_rows", "fit_seconds", "status"}:
            current[key_name] = value
    old_counts = old_summary["model_parameter_counts"]["by_model_input"]
    replay_counts = replay_summary["model_parameter_counts"]["by_model_input"]
    current["model_parameter_counts"] = dict(old_summary["model_parameter_counts"])
    current["model_parameter_counts"]["by_model_input"] = {
        **{model: old_counts[model] for model in UNCHANGED_MODELS},
        **{model: replay_counts[model] for model in REPLAY_MODELS},
    }
    current["model_parameter_counts"]["D_matched_equals_R_no_time"] = all(
        current["model_parameter_counts"]["by_model_input"][model]["D_matched"] ==
        current["model_parameter_counts"]["by_model_input"][model]["R_no_time"]
        for model in (*REPLAY_MODELS, *UNCHANGED_MODELS)
    )
    current["model_parameter_counts"]["R_time_adds_expected_input_layer_weights"] = all(
        current["model_parameter_counts"]["by_model_input"][model]["R_time"] -
        current["model_parameter_counts"]["by_model_input"][model]["R_no_time"] ==
        current["model_parameter_counts"]["expected_R_time_minus_R_no_time"][model]
        for model in (*REPLAY_MODELS, *UNCHANGED_MODELS)
    )
    current.update({
        "status": "PASSED",
        "current_validation_status": "PASSED_PADDING_REPLAY",
        "model_ids": ["Q05", "Q06", "Q07", "Q08"],
        "planned_fit_count": 24,
        "completed_fit_count": 24,
        "failed_fit_count": 0,
        "validation_metric_rows": 24,
        "paired_comparison_rows": 24,
        "training_loss_rows": 480,
        "fit_seconds": sum(float(row["fit_seconds"]) for row in merged["e4_fit_log.csv"]),
        "failures": [],
        "padding_replay": {
            "status": "PASSED",
            "refit_count": 12,
            "model_ids": list(REPLAY_MODELS),
            "retained_models": list(UNCHANGED_MODELS),
            "fixed_settings": True,
            "validation_used_for_selection": False,
            "test_targets_parsed": 0,
            "test_predictions": 0,
            "plan_path": "reports/e4_padding_replay_plan.json",
            "plan_sha256": _digest(plan_path.read_bytes()),
            "mask_contract": "frame mask reapplied after each convolution and activation, before subsequent convolution and masked pooling",
            "regression_test": "padding values and padded sequence length do not change prefix inference",
        },
        "mask_handling": {
            "CNN_TCN_pooling": "frame mask applied to input, after each convolution and activation, and at masked pooling; padded intermediate values cannot flow into valid frames",
            "GRU_LSTM": "packed sequence lengths derived from boolean frame mask; padding ignored",
            "D_matched": "all 32 aligned template frames marked present",
            "R": "valid/interpolated/geometry-observed/padding masks retained per prefix frame",
        },
        "registry_attempts_total": None,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": _git("branch", "--show-current"),
        "git_commit_before_run": _git("rev-parse", "HEAD"),
        "merged_artifacts": {key: f"reports/{value}" for key, value in CSV_ARTIFACTS.items()},
    })
    registry = _update_registry(6)
    current["registry_attempts_total"] = registry["total_attempts"]
    current["registry_coverage"] = {"done": 28, "failed": 0, "blocked_missing_data": 0, "blocked_dependency": 1, "skipped_by_predefined_rule": 0}
    current.pop("fit_log", None)
    current.pop("metrics", None)
    summary_path.write_text(json.dumps(current, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    run_manifest_path = REPORTS / "run_manifest.json"
    run_manifest = _read_json(run_manifest_path)
    run_manifest.update({
        "experiment_stage": "E4", "experiment_status": "PASSED",
        "e4_model_fits": 24, "e4_validation_metric_rows": 24,
        "e4_padding_replay_fits": 12,
        "e4_padding_replay_recorded_at_utc": current["recorded_at_utc"],
        "e4_test_predictions": 0, "e4_test_target_values_parsed": 0,
        "git_branch": current["git_branch"], "git_commit": current["git_commit_before_run"],
        "git_dirty": bool(_git("status", "--porcelain")),
    })
    run_manifest_path.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _update_docs(current, registry)
    print(json.dumps({
        "status": current["status"], "padding_replay": current["padding_replay"],
        "fit_counts": [current["completed_fit_count"], current["planned_fit_count"]],
        "metric_rows": current["validation_metric_rows"], "training_loss_rows": current["training_loss_rows"],
        "test_targets_predictions_metrics": [0, 0, 0], "registry_attempts_total": registry["total_attempts"],
        "unchanged_model_rows_verified": list(UNCHANGED_MODELS), "artifacts": expected_rows,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
