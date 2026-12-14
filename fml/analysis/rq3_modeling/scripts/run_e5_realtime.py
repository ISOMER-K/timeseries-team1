"""Run the fixed 18-fit E5 R/K, time-ablation and Q11 matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))

from e1_data import load_e1_records
from e1_pipeline import _verify_e0_gate
from e3_data import load_e3_sequences
from e5_graph import ROLE_SKELETON_EDGES
from e5_pipeline import run_e5
from registry import load_registry, validate_registry


E5_ATTEMPTS = {"Q06": 8, "Q07": 8, "Q11": 2}


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _update_registry(summary: dict) -> dict:
    fit_rows = {model: [row for row in summary["fit_log"] if row["model_id"] == model] for model in E5_ATTEMPTS}
    states = {}
    for model, rows in fit_rows.items():
        done = sum(row["status"] == "DONE" for row in rows)
        expected = E5_ATTEMPTS[model]
        states[model] = {
            "status": "DONE" if done == expected else "FAILED",
            "implementation_status": "IMPLEMENTED",
            "attempt_count_add": len(rows),
            "status_reason": (
                f"E5 attempted {done}/{expected} fixed Train/Validation fits on the common FS-prefix cohort. "
                + ("R/K with/without time used the same Q06/Q07 family, seed, epochs, confidence/masks and Train-only scaling. "
                   if model in {"Q06", "Q07"} else "Q11 used the fixed K_time role-joint graph, symmetric adjacency, self-loops and masked nodes. ")
                + "No Test targets, predictions or metrics were used."
            ),
        }
    path = ROOT / "configs/model_registry.yaml"
    lines = path.read_text(encoding="utf-8").splitlines()
    current_id, output = None, []
    for line in lines:
        if line.startswith("- id: "):
            current_id = line.split(":", 1)[1].strip()
        state = states.get(current_id)
        if state:
            if line.startswith("  status:"):
                line = f"  status: {state['status']}"
            elif line.startswith("  implementation_status:"):
                line = f"  implementation_status: {state['implementation_status']}"
            elif line.startswith("  status_reason:"):
                line = "  status_reason: " + json.dumps(state["status_reason"], ensure_ascii=False)
            elif line.startswith("  attempt_count:"):
                line = f"  attempt_count: {int(line.split(':', 1)[1].strip()) + state['attempt_count_add']}"
        output.append(line)
    path.write_text("\n".join(output) + "\n", encoding="utf-8")

    csv_path = REPORTS / "experiment_registry.csv"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields, rows = list(reader.fieldnames), list(reader)
    metrics = summary["metrics"]
    for row in rows:
        state = states.get(row["model_id"])
        if state:
            row["status"] = state["status"]
            row["implementation_status"] = state["implementation_status"]
            row["attempt_count"] = str(int(row["attempt_count"]) + state["attempt_count_add"])
            row["status_reason"] = state["status_reason"]
            row["result_path"] = "reports/e5_metrics.csv"
            row["result_count"] = str(sum(metric["model_id"] == row["model_id"] for metric in metrics))
    _write_csv(csv_path, fields, rows)
    registry = load_registry(path)
    counts = validate_registry(registry)
    counts.update({
        "done": sum(row["status"] == "DONE" for row in registry["models"]),
        "failed": sum(row["status"] == "FAILED" for row in registry["models"]),
        "blocked_missing_data": sum(row["status"] == "BLOCKED_MISSING_DATA" for row in registry["models"]),
        "blocked_dependency": sum(row["status"] == "BLOCKED_DEPENDENCY" for row in registry["models"]),
        "skipped_by_predefined_rule": sum(row["status"] == "SKIPPED_BY_PREDEFINED_RULE" for row in registry["models"]),
    })
    return counts


def _append_general_tables(summary: dict) -> None:
    long_path = REPORTS / "experiments_long.csv"
    with long_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields, rows = list(reader.fieldnames), list(reader)
    rows = [row for row in rows if row["stage"] != "E5"]
    for metric in summary["metrics"]:
        rows.append({
            "stage": "E5", "model_id": metric["model_id"], "input_code": metric["input_code"],
            "cohort_id": metric["cohort_id"], "target": metric["target"], "seed": "42",
            "split": "validation", "status": metric["metric_status"], "n_train": metric["n_train"],
            "n_validation": metric["n_validation"], "n_test": 0,
            "primary_metric": metric["macro_f1"], "config_hash": metric["config_hash"],
            "notes": "fixed Train-only fit; same game-disjoint Validation cohort; no Test data",
        })
    _write_csv(long_path, fields, rows)

    paired_path = REPORTS / "paired_comparisons.csv"
    with paired_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        paired_fields, paired_rows = list(reader.fieldnames), list(reader)
    paired_rows = [row for row in paired_rows if row["stage"] != "E5"]
    for pair in summary["paired"]:
        paired_rows.append({
            "stage": "E5",
            "comparison_id": f"{pair['model_id']}_{pair['left_input']}_vs_{pair['right_input']}_{pair['target']}",
            "left_model_id": pair["model_id"], "left_input_code": pair["left_input"],
            "right_model_id": pair["model_id"], "right_input_code": pair["right_input"],
            "target": pair["target"], "split": "validation", "cohort_id": "fs_prefix_common",
            "n_common_pitches": pair["n_common_pitches"], "n_common_games": pair["n_validation_games"],
            "left_macro_f1": pair["left_macro_f1"], "right_macro_f1": pair["right_macro_f1"],
            "delta_macro_f1": pair["delta_macro_f1"],
            "left_balanced_accuracy": pair["left_balanced_accuracy"],
            "right_balanced_accuracy": pair["right_balanced_accuracy"],
            "delta_balanced_accuracy": pair["delta_balanced_accuracy"],
            "left_log_loss": pair["left_log_loss"], "right_log_loss": pair["right_log_loss"],
            "delta_log_loss": pair["delta_log_loss"],
            "mean_game_macro_f1_delta_fixed_labels": pair["mean_game_macro_f1_delta"],
            "min_game_macro_f1_delta_fixed_labels": pair["min_game_macro_f1_delta"],
            "max_game_macro_f1_delta_fixed_labels": pair["max_game_macro_f1_delta"],
            "uncertainty_method": pair["inference_claim"],
        })
    _write_csv(paired_path, paired_fields, paired_rows)


def _update_reports(summary: dict, counts: dict) -> None:
    coverage_path = REPORTS / "coverage_report.md"
    lines = coverage_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if line.startswith("| E5 |") or line.startswith("| E5–E7 |"):
            lines[index] = (
                f"| E5 | `{summary['status']}` | {summary['completed_fit_count']}/{summary['planned_fit_count']} fits: Q06/Q07 R/K × time ablation plus Q11 K_time; "
                f"{summary['paired_comparison_rows']} paired Validation comparisons on common pitches/games; Test use: 0. |"
            )
        elif line.startswith("| E6 |"):
            lines[index] = "| E6 | `BLOCKED_PREDECESSOR` | E5 results await independent review; model/input selection has not started. |"
        elif line.startswith("| E7 |"):
            lines[index] = "| E7 | `BLOCKED_PREDECESSOR` | No E6 selection lock; Test remains closed. |"
        elif line.startswith("| E8 |"):
            lines[index] = "| E8 | `PARTIAL_REPORTING_ONLY` | E0–E5 Train/Validation evidence is recorded; no Test evaluation exists. |"
        elif line.startswith("| `DONE` |"):
            lines[index] = f"| `DONE` | {counts['done']} |"
        elif line.startswith("| `FAILED` |"):
            lines[index] = f"| `FAILED` | {counts['failed']} |"
        elif line.startswith("| `BLOCKED_MISSING_DATA` |"):
            lines[index] = f"| `BLOCKED_MISSING_DATA` | {counts['blocked_missing_data']} |"
        elif line.startswith("| `BLOCKED_DEPENDENCY` |"):
            lines[index] = f"| `BLOCKED_DEPENDENCY` | {counts['blocked_dependency']} |"
        elif line.startswith("| `SKIPPED_BY_PREDEFINED_RULE` |"):
            lines[index] = f"| `SKIPPED_BY_PREDEFINED_RULE` | {counts['skipped_by_predefined_rule']} |"
        elif line.startswith("The fixed registry has"):
            lines[index] = (
                f"The fixed registry has 29 entries: {counts['done']} DONE, {counts['failed']} FAILED, "
                f"{counts['blocked_missing_data']} BLOCKED_MISSING_DATA, {counts['blocked_dependency']} BLOCKED_DEPENDENCY, "
                f"{counts['skipped_by_predefined_rule']} SKIPPED_BY_PREDEFINED_RULE. E5 recorded {summary['completed_fit_count']}/{summary['planned_fit_count']} fixed fits; "
                f"E6 remains gated. Total model-fit attempts: {counts['attempt_count']}. Test targets parsed: 0."
            )
    if not any(line.startswith("| E5 |") for line in lines):
        position = next(i for i, line in enumerate(lines) if line.startswith("| E4 |"))
        lines.insert(position + 1, f"| E5 | `{summary['status']}` | {summary['completed_fit_count']}/{summary['planned_fit_count']} fixed R/K and Q11 fits; Test use: 0. |")
    coverage_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8").splitlines()
    updated = []
    for line in readme:
        if line.startswith("| E5–E7 |"):
            updated.extend([
                f"| E5 | `{summary['status']}` | 18 fixed fits; Q06/Q07 R/K time ablation and Q11 K_time; Test 사용 0. |",
                "| E6–E7 | `BLOCKED_PREDECESSOR` | E5 독립 검토와 E6 selection lock 전에는 시작하지 않는다. |",
            ])
        elif line.startswith("| E5 |"):
            updated.append(f"| E5 | `{summary['status']}` | 18 fixed R/K/time-ablation and Q11 fits; Test 사용 0. |")
        elif line.startswith("E1 B0–B3, E2 T01–T14, E3 Q01–Q10"):
            updated.append(
                f"E1–E5 result/status records are in the registry. Current state: DONE {counts['done']}, FAILED {counts['failed']}, "
                f"BLOCKED_DEPENDENCY {counts['blocked_dependency']}; total attempts {counts['attempt_count']}. E5 completed {summary['completed_fit_count']}/18 fixed fits and awaits independent review."
            )
        elif line.startswith("`00_environment_and_plan.ipynb`"):
            updated.append(line)
        elif line.startswith("> **진행 현황 체크:"):
            updated.append("> **진행 현황 체크:** E0–E5 고정 실험과 노트북이 완료됐으며 E5 독립 검토가 대기 중이다. E6 선택 단계와 E7 Test 평가는 아직 시작하지 않았다. local commit은 아직 수행하지 않았다.")
        else:
            updated.append(line)
    readme_path.write_text("\n".join(updated) + "\n", encoding="utf-8")

    conclusions_path = REPORTS / "final_conclusions.md"
    text = conclusions_path.read_text(encoding="utf-8")
    text = text.replace("E4 is summarized below; its corrected replay awaits independent review, so E5 has not started and Test remains frozen.",
                        "E4 is summarized below. E5 Train/Validation results are recorded; independent review is pending before E6 and Test remains frozen.")
    if "## E5 original-time keypoint comparison" in text:
        text = text[:text.index("## E5 original-time keypoint comparison")].rstrip()
    metrics = summary["metrics"]
    q06k = next(row for row in metrics if row["model_id"] == "Q06" and row["input_code"] == "K_time" and row["target"] == "zone_id")
    q06r = next(row for row in metrics if row["model_id"] == "Q06" and row["input_code"] == "R_time" and row["target"] == "zone_id")
    q07k = next(row for row in metrics if row["model_id"] == "Q07" and row["input_code"] == "K_time" and row["target"] == "zone_id")
    q07r = next(row for row in metrics if row["model_id"] == "Q07" and row["input_code"] == "R_time" and row["target"] == "zone_id")
    text += (
        "\n\n## E5 original-time keypoint comparison\n\n"
        f"E5 `{summary['status']}` completed {summary['completed_fit_count']}/{summary['planned_fit_count']} fixed fits on the same {summary['train_pitches']} Train and {summary['validation_pitches']} Validation detected-FS prefixes. "
        "Q06/TCN and Q07/GRU each use R_no_time, R_time, K_no_time and K_time for both targets; Q11/ST-GCN uses K_time for both targets. "
        "The 16 Q06/Q07 fits form the fixed 2×4-input×2-target matrix, and two Q11 fits complete the stage. R/K share source confidence, valid, interpolated, source-observed, confidence-observed, padding masks and the exact original elapsed/delta-t axis; K is rebuilt from FS-cropped xy_raw rather than full-clip pose.A. "
        f"The 16 descriptive paired comparisons use the same {summary['shared_validation_cohort']} Validation pitches across {summary['shared_validation_games']} disjoint games. For zone_id with time features, Q06 macro-F1 is R={float(q06r['macro_f1']):.4f} versus K={float(q06k['macro_f1']):.4f}, and Q07 is R={float(q07r['macro_f1']):.4f} versus K={float(q07k['macro_f1']):.4f}. These small-cohort Validation differences do not isolate a pure timing effect; K has 24 coordinate channels versus R's 17 geometry channels, and the result should be interpreted with channel-count and representation differences. Train-only scaling/imputation was used; Test targets, predictions and metrics remain 0. Independent review is pending before E6.\n"
    )
    conclusions_path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery-root", required=True)
    parser.add_argument("--split-directory", required=True)
    args = parser.parse_args()
    if _git("branch", "--show-current") != "cm":
        raise RuntimeError("E5 must run on the local cm branch")
    e1 = _read_json(REPORTS / "e1_summary.json")
    e2 = _read_json(REPORTS / "e2_summary.json")
    e3 = _read_json(REPORTS / "e3_summary.json")
    e4 = _read_json(REPORTS / "e4_summary.json")
    notebook_manifest = _read_json(REPORTS / "notebook_execution.json")
    if any(summary.get("status") != "PASSED" for summary in (e1, e2, e3, e4)):
        raise RuntimeError("E5 is blocked until E1–E4 pass")
    if notebook_manifest.get("e4_status") != "PASSED":
        raise RuntimeError("E5 requires the clean, completed E4 notebook and closed Test gate")

    delivery, split = Path(args.delivery_root), Path(args.split_directory)
    _verify_e0_gate(delivery, split, ROOT)
    e1_data = load_e1_records(delivery, split)
    data = load_e3_sequences(delivery, e1_data)
    e3_hashes = _read_json(REPORTS / "e3_input_hashes.json")["files"]
    e4_hashes = _read_json(REPORTS / "e4_input_hashes.json")["files"]
    key = lambda row: (row["split"], row["pitch_uid"], row["clean_npz_sha256"], row["source_pkh_idx"], row["source_fs_idx"])
    current = {key(row) for row in data.input_hashes}
    if current != {key(row) for row in e3_hashes} or current != {key(row) for row in e4_hashes}:
        raise RuntimeError("E5 Train/Validation prefix membership or hashes differ from E3/E4")
    if data.test_target_values_parsed != 0 or len(data.records) != e3["train_pitches"] + e3["validation_pitches"]:
        raise RuntimeError("E5 source cohort/test-label gate differs from E3")

    full_config = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    config = full_config.get("e5")
    if not isinstance(config, dict) or config.get("total_planned_fits") != 18:
        raise RuntimeError("E5 config must predeclare the full 18-fit model/input/target matrix")
    if config.get("model_ids") != ["Q06", "Q07"] or config.get("inputs") != ["R_no_time", "R_time", "K_no_time", "K_time"]:
        raise RuntimeError("E5 R/K/time ablation matrix differs from the predeclared fixed design")
    if config.get("planned_R_vs_K_model_target_input_fits") != 16 or config.get("Q11", {}).get("planned_K_model_target_fits") != 2:
        raise RuntimeError("E5 core/Q11 fit counts differ from the predeclared matrix")
    if config.get("Q11", {}).get("adjacency_edges") != [list(edge) for edge in ROLE_SKELETON_EDGES]:
        raise RuntimeError("E5 Q11 graph differs from the tested role-joint adjacency")
    canonical_config = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    e5_plan = {
        "stage": "E5", "status": "PREDECLARED_BEFORE_FIT",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": "configs/default.yaml", "config_sha256": _sha256(canonical_config),
        "config": config, "planned_fit_count": 18,
        "matrix": "Q06/Q07 × R_no_time/R_time/K_no_time/K_time × zone_id/outside = 16; Q11 × K_time × both targets = 2",
        "e4_summary_sha256": _sha256((REPORTS / "e4_summary.json").read_bytes()),
        "source_input_hashes_sha256": _sha256(json.dumps(data.input_hashes, sort_keys=True).encode()),
        "test_targets_parsed": 0,
        "validation_used_for_fit_or_selection": False,
        "adjacency_source_documents": ["docs/handoff_ai_en.md", "docs/mapping_tables.md", "preprocessing/skeletons.py", "preprocessing/ts_common.py"],
        "graph_policy": "fixed anatomical role-joint chains and torso bridges; symmetric with self loops; per-frame invalid nodes masked",
        "implementation_sha256": {
            "src/e5_pipeline.py": _sha256((ROOT / "src/e5_pipeline.py").read_bytes()),
            "src/e5_realtime.py": _sha256((ROOT / "src/e5_realtime.py").read_bytes()),
            "src/e5_graph.py": _sha256((ROOT / "src/e5_graph.py").read_bytes()),
        },
    }
    plan_path = REPORTS / "e5_plan.json"
    plan_path.write_text(json.dumps(e5_plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (REPORTS / "e5_input_hashes.json").write_text(
        json.dumps({"source": "same approved Train/Validation prefix rows as E3/E4", "files": list(data.input_hashes)}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    coverage_path = REPORTS / "coverage_report.md"
    lines = coverage_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if line.startswith("| E5 |"):
            lines[index] = "| E5 | `IN_PROGRESS` | Predeclared 18-fit R/K/time-ablation matrix is running; Q11 graph mask/adjacency is fixed; Test remains closed. |"
    coverage_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = run_e5(data, REPORTS, config=config)
    summary.update({
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": _git("branch", "--show-current"),
        "git_commit_before_run": _git("rev-parse", "HEAD"),
        "e4_status": e4["status"],
        "predeclared_plan": {"path": "reports/e5_plan.json", "config_sha256": e5_plan["config_sha256"], "fit_count": 18},
        "adjacency_source_hashes": {},
    })
    source_root = delivery
    for relative in ("docs/handoff_ai_en.md", "docs/mapping_tables.md", "preprocessing/skeletons.py", "preprocessing/ts_common.py"):
        source = source_root / relative
        summary["adjacency_source_hashes"][relative] = _sha256(source.read_bytes())
    versions = {}
    for package in ("torch", "numpy", "pandas", "scikit-learn", "PyYAML", "ipykernel", "jupyter_client", "ipython", "matplotlib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    summary["runtime_environment"] = {
        "python_version": sys.version.split()[0], "platform": platform.system() + " " + platform.machine(),
        "versions": versions,
    }
    with (REPORTS / "e5_fit_log.csv").open("r", encoding="utf-8", newline="") as source:
        summary["fit_log"] = list(csv.DictReader(source))
    with (REPORTS / "e5_metrics.csv").open("r", encoding="utf-8", newline="") as source:
        summary["metrics"] = list(csv.DictReader(source))
    with (REPORTS / "e5_paired_comparisons.csv").open("r", encoding="utf-8", newline="") as source:
        summary["paired"] = list(csv.DictReader(source))
    counts = _update_registry(summary)
    summary["registry_coverage"] = counts
    _append_general_tables(summary)
    _update_reports(summary, counts)
    e5_plan["status"] = summary["status"]
    e5_plan["completed_at_utc"] = summary["recorded_at_utc"]
    e5_plan["completed_fit_count"] = summary["completed_fit_count"]
    e5_plan["failed_fit_count"] = summary["failed_fit_count"]
    e5_plan["final_artifact_sha256"] = {
        filename: _sha256((REPORTS / filename).read_bytes())
        for filename in ("e5_metrics.csv", "e5_fit_log.csv", "e5_paired_comparisons.csv", "e5_training_loss.csv")
    }
    plan_path.write_text(json.dumps(e5_plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    run_manifest_path = REPORTS / "run_manifest.json"
    run_manifest = _read_json(run_manifest_path)
    run_manifest.update({
        "experiment_stage": "E5", "experiment_status": summary["status"],
        "e5_model_fits": summary["completed_fit_count"], "e5_validation_metric_rows": summary["validation_metric_rows"],
        "e5_paired_comparison_rows": summary["paired_comparison_rows"],
        "e5_test_predictions": 0, "e5_test_target_values_parsed": 0,
        "e5_recorded_at_utc": summary["recorded_at_utc"],
        "git_branch": summary["git_branch"], "git_commit": summary["git_commit_before_run"],
        "git_dirty": bool(_git("status", "--porcelain")),
    })
    run_manifest_path.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary.pop("fit_log", None)
    summary.pop("metrics", None)
    summary.pop("paired", None)
    (REPORTS / "e5_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": summary["status"], "fit_counts": [summary["completed_fit_count"], summary["planned_fit_count"]],
        "metrics": summary["validation_metric_rows"], "paired": summary["paired_comparison_rows"],
        "loss_rows": summary["training_loss_rows"], "q11": summary["q11"],
        "registry_coverage": counts, "test_targets_predictions_metrics": [0, 0, 0],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
