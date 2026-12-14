"""Run the E2 prefix-safe tabular model matrix on approved Train/Validation rows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from e1_data import load_e1_records
from e1_pipeline import _verify_e0_gate
from e2_data import load_e2_records
from e2_pipeline import run_e2


REGISTRY = ROOT / "configs/model_registry.yaml"
REPORTS = ROOT / "reports"
EXPECTED_E1 = ROOT / "reports/e1_summary.json"


def _git(*args: str) -> str | None:
    result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _update_registry(summary: dict) -> dict:
    states = {row["model_id"]: row for row in summary["models"]}
    prior_registry = {}
    prior_registry_path = REPORTS / "experiment_registry.csv"
    if prior_registry_path.is_file():
        with prior_registry_path.open("r", encoding="utf-8-sig", newline="") as source:
            prior_registry = {row["model_id"]: row for row in csv.DictReader(source)}
    source = REGISTRY.read_text(encoding="utf-8")
    current_id = None
    output = []
    for line in source.splitlines():
        if line.startswith("- id: "):
            current_id = line.split(":", 1)[1].strip()
        if current_id in states:
            state = states[current_id]
            replacements = {
                "implementation_status": state["implementation_status"],
                "status": state["status"],
                "status_reason": json.dumps(state["status_reason"], ensure_ascii=False),
                "attempt_count": str(state["attempt_count"]),
            }
            for field, value in replacements.items():
                if line.startswith(f"  {field}:"):
                    line = f"  {field}: {value}"
                    break
        elif current_id and current_id.startswith("Q"):
            if line.startswith("  status:"):
                line = "  status: BLOCKED_DEPENDENCY"
            elif line.startswith("  status_reason:"):
                reason = (
                    "E2 passed. Later sequential sequence-stage work remains unimplemented; E3 requires actual prefix-only DTW, Train-only fitting and future-mutation validation."
                    if summary["status"] == "PASSED"
                    else "E2 did not pass. Later stages remain blocked by the failed predecessor gate."
                )
                line = "  status_reason: " + json.dumps(reason, ensure_ascii=False)
            elif line.startswith("  attempt_count:"):
                line = "  attempt_count: 0"
        output.append(line)
    REGISTRY.write_text("\n".join(output) + "\n", encoding="utf-8")
    entries: dict[str, dict] = {}
    current_id = None
    parsed = {}
    in_models = False
    for line in output:
        if line == "models:":
            in_models = True
            continue
        if not in_models:
            continue
        if line.startswith("- id: "):
            if current_id:
                entries[current_id] = parsed
            current_id = line.split(":", 1)[1].strip()
            parsed = {}
        elif current_id and line.startswith("  ") and ":" in line:
            key, value = line.strip().split(":", 1)
            parsed[key] = value.strip().strip('"')
    if current_id:
        entries[current_id] = parsed
    model_rows = []
    for model_id, entry in entries.items():
        model = states.get(model_id, {})
        prior = prior_registry.get(model_id, {})
        model_rows.append({
            "model_id": model_id,
            "name": entry.get("name", ""),
            "family": entry.get("family", ""),
            "priority": entry.get("priority", ""),
            "implementation_status": model.get("implementation_status", entry.get("implementation_status", "NOT_IMPLEMENTED")),
            "status": entry.get("status", ""),
            "status_reason": model.get("status_reason", prior.get("status_reason", entry.get("status_reason", ""))),
            "attempt_count": model.get("attempt_count", entry.get("attempt_count", "0")),
            "config_path": "configs/default.yaml",
            "result_path": "reports/experiments_long.csv",
            "result_count": model.get("result_count", prior.get("result_count", 0)),
        })
    path = REPORTS / "experiment_registry.csv"
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(model_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(model_rows)
    return {
        "model_count": len(entries),
        "done": sum(item.get("status") == "DONE" for item in entries.values()),
        "failed": sum(item.get("status") == "FAILED" for item in entries.values()),
        "blocked_dependency": sum(item.get("status") == "BLOCKED_DEPENDENCY" for item in entries.values()),
    }


def _update_reports(summary: dict, registry_counts: dict) -> None:
    coverage_path = REPORTS / "coverage_report.md"
    text = coverage_path.read_text(encoding="utf-8")
    e2_state = summary["status"]
    e2_explanation = (
        f"{summary['completed_fits']}/{summary['planned_fits']} T01–T14 fits completed ({summary['core_completed_fits']}/{summary['core_planned_fits']} required core); "
        f"{summary['metric_rows']} metric rows ({summary['validation_metric_rows']} Validation), {summary['paired_comparisons']} paired comparisons on {summary['common_cohort_pitch_ids']} shared FS-prefix pitches; Test targets/predictions: 0."
        if e2_state == "PASSED" else
        f"Core fit gate failed: {summary['core_completed_fits']}/{summary['core_planned_fits']} required fits completed; see E2 summary/failures and keep E3 blocked."
    )
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("| E2 |"):
            lines[i] = f"| E2 | `{e2_state}` | {e2_explanation} |"
        elif line.startswith("| E3 |"):
            reason = "E2 passed, but actual prefix-only DTW, Train-only fitting and future-mutation tests remain required before E3." if e2_state == "PASSED" else "E2 did not pass; actual prefix-only DTW remains unstarted."
            lines[i] = f"| E3 | `BLOCKED_PREDECESSOR` | {reason} |"
        elif line.startswith("| E4 |") or line.startswith("| E5 |") or line.startswith("| E6 |") or line.startswith("| E7 |"):
            label = line.split("|", 2)[1].strip()
            reason = "E3–E5 remain gated on later stage completion." if e2_state == "PASSED" else "E2 failed; later modeling remains blocked."
            lines[i] = f"| {label} | `BLOCKED_PREDECESSOR` | {reason} |"
        elif line.startswith("| E8 |"):
            lines[i] = "| E8 | `PARTIAL_REPORTING_ONLY` | E0–E2 evidence, notebooks, Train/Validation metrics and plots are recorded; no Test evaluation exists. |"
        elif line.startswith("| `DONE` |"):
            lines[i] = f"| `DONE` | {registry_counts['done']} |"
        elif line.startswith("| `FAILED` |"):
            lines[i] = f"| `FAILED` | {registry_counts['failed']} |"
        elif line.startswith("| `BLOCKED_DEPENDENCY` |"):
            lines[i] = f"| `BLOCKED_DEPENDENCY` | {registry_counts['blocked_dependency']} |"
    for i, line in enumerate(lines):
        if line.startswith("All 29 entries are") or line.startswith("Completed E1 results are limited"):
            lines[i] = (
                f"The fixed registry has 29 entries: {registry_counts['done']} DONE, {registry_counts['failed']} FAILED, "
                f"{registry_counts['blocked_dependency']} BLOCKED_DEPENDENCY. B0–B3 and T01–T14 have recorded results; Q01–Q11 remain unimplemented with 0 attempts awaiting E3–E7. "
                f"E2 reports same-cohort Train/Validation results only. Test target values parsed: 0; Test predictions: 0."
            )
    with (REPORTS / "metrics.csv").open("r", encoding="utf-8-sig", newline="") as metrics_file:
        all_metrics = list(csv.DictReader(metrics_file))
    snapshot_rows = []
    for model_id in ("T01", "T09", "T11"):
        for input_code in ("C", "C+S", "C+U", "C+U+T_geometry", "C+U+duration", "C+T_full"):
            for target in ("zone_id", "outside"):
                metric = next((row for row in all_metrics if row.get("stage") == "E2" and row.get("split") == "validation"
                               and row.get("model_id") == model_id and row.get("input_code") == input_code and row.get("target") == target), None)
                if metric is None:
                    continue
                loss = "n/a" if not metric.get("log_loss") else f"{float(metric['log_loss']):.4f}"
                snapshot_rows.append(
                    f"| {model_id} | {input_code} | {target} | {metric['support']} | {float(metric['macro_f1']):.4f} | {float(metric['balanced_accuracy']):.4f} | {loss} |"
                )
    snapshot_section = "\n".join([
        "<!-- E2_VALIDATION_SNAPSHOT_START -->",
        "## E2 Validation snapshot (core models)",
        "",
        "Fixed Validation results on the common detected-FS cohort. Scores are descriptive; paired game differences are reported without inferential claims.",
        "",
        "| Model | Input | Target | N | Macro F1 | Balanced accuracy | Log loss |",
        "|---|---|---|---:|---:|---:|---:|",
        *snapshot_rows,
        "",
        "<!-- E2_VALIDATION_SNAPSHOT_END -->",
    ])
    coverage_text = "\n".join(lines) + "\n"
    if "<!-- E2_VALIDATION_SNAPSHOT_START -->" in coverage_text:
        start = coverage_text.index("<!-- E2_VALIDATION_SNAPSHOT_START -->")
        end_marker = "<!-- E2_VALIDATION_SNAPSHOT_END -->"
        end = coverage_text.index(end_marker, start) + len(end_marker)
        coverage_text = coverage_text[:start] + snapshot_section + coverage_text[end:]
    else:
        anchor = "## E1 Validation snapshot"
        insert = coverage_text.index(anchor) if anchor in coverage_text else len(coverage_text)
        coverage_text = coverage_text[:insert] + snapshot_section + "\n\n" + coverage_text[insert:]
    coverage_path.write_text(coverage_text, encoding="utf-8")

    e1_summary = json.loads((REPORTS / "e1_summary.json").read_text(encoding="utf-8"))
    core_validation = [row for row in all_metrics if row.get("stage") == "E2" and row.get("split") == "validation"
                       and row.get("model_id") in {"T01", "T09", "T11"}]
    best_by_target = {
        target: max((row for row in core_validation if row.get("target") == target),
                    key=lambda row: float(row["macro_f1"]), default=None)
        for target in ("zone_id", "outside")
    }
    best_zone = best_by_target["zone_id"]
    best_binary = best_by_target["outside"]
    best_zone_text = "unavailable" if best_zone is None else f"{best_zone['model_id']} {best_zone['input_code']}, macro-F1 {float(best_zone['macro_f1']):.4f}, log loss {float(best_zone['log_loss']):.4f}"
    best_binary_text = "unavailable" if best_binary is None else f"{best_binary['model_id']} {best_binary['input_code']}, macro-F1 {float(best_binary['macro_f1']):.4f}, log loss {float(best_binary['log_loss']):.4f}"
    (REPORTS / "final_conclusions.md").write_text(f"""# RQ3 conclusions (E0–E2 complete; Test remains closed)

E0 verified the user-confirmed fixed split, source joins and cutoff reconstruction. The candidate source delivery matches the approved split hashes and v1 raw-source metadata. The original v1 raw keypoint bytes were absent, so exact raw-file identity could not be byte-compared; no alternate re-extraction was used.

E1 completed all {e1_summary['completed_model_target_input_fits']} B0–B3 model-target-input fits and produced {e1_summary['metric_rows']} Train/Validation metric rows. It used only pre-pitch allowlisted context, Train-fitted preprocessing and retrospective PKH→FS duration where specified.

E2 {e2_state}: all {summary['completed_fits']}/{summary['planned_fits']} T01–T14 model-target-input fits completed, including {summary['core_completed_fits']}/{summary['core_planned_fits']} required T01/T09/T11 fits. Every condition uses the same detected-FS cohort: {summary['train_rows']} Train pitches from {summary['train_games']} games and {summary['validation_rows']} Validation pitches from {summary['validation_games']} games. The {summary['no_fs_excluded_from_common_cohort']} Train/Validation pitches without detected FS were excluded without inventing event positions. E2 recorded {summary['validation_metric_rows']} Validation metric rows and {summary['paired_comparisons']} descriptive paired comparisons.

Among the core models and tested input conditions, the highest 13-zone Validation macro-F1 was {best_zone_text}; the highest recorded inside/outside Validation macro-F1 was {best_binary_text}. These fixed-split summaries are exploratory and vary by model/input/target; they do not establish generalization. See `metrics.csv`, `paired_comparisons.csv`, `game_uncertainty.csv`, `e2_summary.json`, and executed Notebook 03 for the full matrix.

E1/E2 used Train and Validation only. Test target values parsed: 0; Test predictions: 0; Test metrics: 0. No selection lock or confirmatory conclusion exists. Detected FS is retrospective and does not support online utility. This remains a single-pitcher study.

The 29-entry registry records {registry_counts['done']} DONE, {registry_counts['failed']} FAILED, and {registry_counts['blocked_dependency']} BLOCKED_DEPENDENCY models. E3 remains blocked until an actual prefix-only DTW, Train-only template fitting, fit-scope checks and post-prefix mutation tests are implemented and pass.

RQ1/RQ2 findings remain context only: tested geometry comparisons did not show clear associations, while the same-zone PKH→FS timing difference was a small exploratory signal.
""", encoding="utf-8")

    readme_path = ROOT / "README.md"
    readme_lines = readme_path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(readme_lines):
        if line.startswith("| E2 |"):
            readme_lines[i] = f"| E2 | `{e2_state}` | {summary['completed_fits']}/{summary['planned_fits']} T01–T14 fits ({summary['core_completed_fits']} core); Validation paired comparisons {summary['paired_comparisons']}; Test 사용 0. |"
        elif line.startswith("| E8 |"):
            readme_lines[i] = "| E8 | `PARTIAL_REPORTING_ONLY` | E0–E2 노트북·검증표·Validation 결과가 저장됐다. 최종 Test 평가는 없다. |"
        elif line.startswith("E1 B0–B3 및 E2 T01–T14") or line.startswith("E1의 B0–B3는 모두 구현"):
            readme_lines[i] = f"E1 B0–B3 및 E2 T01–T14의 상태와 시도 수가 registry에 기록됐다. 현재 상태는 DONE {registry_counts['done']}, FAILED {registry_counts['failed']}, BLOCKED_DEPENDENCY {registry_counts['blocked_dependency']}개다. E2는 Train/Validation만 사용했다. E3 진입 전 실제 prefix-DTW, Train-only template fit scope, future-mutation 검증이 필요하며, 현재 `dtw_prefix.py`는 scope helper만 제공한다."
        elif line.startswith("- [x] **29개 모델 registry**"):
            readme_lines[i] = f"- [x] **29개 모델 registry**에 상태·사유 기재 (B0–B3와 T01–T14 실행, Q01–Q11은 후속 gate 대기; {registry_counts['done']} DONE / {registry_counts['failed']} FAILED / {registry_counts['blocked_dependency']} BLOCKED_DEPENDENCY)"
        elif line.startswith("> **진행 현황 체크:"):
            readme_lines[i] = f"> **진행 현황 체크:** E0/E1 검토를 통과했고 E2는 `{e2_state}`로 실행됐다. E2 Notebook 03, Train/Validation 지표·비교·그림을 저장했다. E3 이후는 순차 gate 대기이며, local commit은 아직 수행하지 않았다."
    readme_path.write_text("\n".join(readme_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery-root", default=os.environ.get("TIMESERIES_RQ3_DELIVERY"))
    parser.add_argument("--split-directory", default=os.environ.get("TIMESERIES_RQ3_SPLIT_DIRECTORY"))
    args = parser.parse_args()
    if not args.delivery_root or not args.split_directory:
        parser.error("set --delivery-root/--split-directory or TIMESERIES_RQ3_* environment variables")
    if _git("branch", "--show-current") != "cm":
        raise RuntimeError("E2 may run only on local branch cm")
    e1 = json.loads(EXPECTED_E1.read_text(encoding="utf-8"))
    if e1.get("status") != "PASSED":
        raise RuntimeError("E1 did not pass; E2 is blocked")
    _verify_e0_gate(Path(args.delivery_root), Path(args.split_directory), ROOT)
    loaded = load_e1_records(Path(args.delivery_root), Path(args.split_directory))
    data = load_e2_records(Path(args.delivery_root), loaded)
    (REPORTS / "e2_input_hashes.json").write_text(
        json.dumps({"source": "approved delivery clean NPZ files; Train/Validation only", "files": data.input_hashes}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = run_e2(data, REPORTS, context_columns=loaded.context_features)
    summary["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
    summary["git_branch"] = _git("branch", "--show-current")
    summary["git_commit_before_run"] = _git("rev-parse", "HEAD")
    summary["runner_python"] = sys.version.split()[0]
    summary["runtime_environment"] = {
        "python_executable": "TIMESERIES_RQ3_E2_PYTHON/PATH",
        "pythonpath_target": "$TIMESERIES_RQ3_E2_TARGET",
        "dyld_library_path": "$TIMESERIES_RQ3_OMP_LIBRARY_DIR",
        "requirements_lock_sha256": hashlib.sha256((ROOT / "configs/e2_requirements.txt").read_bytes()).hexdigest(),
        "python_version": sys.version.split()[0],
        "versions": {
            package: importlib.metadata.version(package)
            for package in (
                "scikit-learn", "lightgbm", "xgboost", "catboost", "pandas",
                "numpy", "scipy", "joblib", "threadpoolctl", "matplotlib", "jupyter_client",
            )
        },
    }
    (REPORTS / "e2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    counts = _update_registry(summary)
    summary["registry_coverage"] = counts
    (REPORTS / "e2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _update_reports(summary, counts)
    run_manifest_path = REPORTS / "run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8")) if run_manifest_path.is_file() else {}
    run_manifest.update({
        "experiment_stage": "E2", "experiment_status": summary["status"],
        "e2_model_fits": summary["completed_fits"], "e2_validation_metric_rows": summary["validation_metric_rows"],
        "e2_test_predictions": 0, "e2_test_target_values_parsed": 0,
        "e2_recorded_at_utc": summary["recorded_at_utc"], "git_branch": summary["git_branch"],
        "git_commit": summary["git_commit_before_run"], "git_dirty": bool(_git("status", "--porcelain")),
    })
    run_manifest_path.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": summary["status"], "planned_fits": summary["planned_fits"],
        "completed_fits": summary["completed_fits"], "core_completed_fits": summary["core_completed_fits"],
        "metrics": summary["metric_rows"], "validation_metrics": summary["validation_metric_rows"],
        "paired_comparisons": summary["paired_comparisons"], "failures": len(summary["failures"]),
        "nonconverged_fits": summary["nonconverged_fits"], "test_target_values_parsed": 0,
        "test_predictions": 0, "registry_coverage": counts,
    }, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
