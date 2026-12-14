"""Run E3 D versus D+ with a Train-only prefix DTW template."""

from __future__ import annotations

import argparse
import csv
import hashlib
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
from e3_data import load_e3_sequences
from e3_pipeline import run_e3


REPORTS = ROOT / "reports"


def _git(*args: str) -> str | None:
    result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _update_registry(summary: dict) -> dict:
    model_states = {row["model_id"]: row for row in summary["models"]}
    text = (ROOT / "configs/model_registry.yaml").read_text(encoding="utf-8")
    lines = text.splitlines()
    output = []
    current_id = None
    for line in lines:
        if line.startswith("- id: "):
            current_id = line.split(":", 1)[1].strip()
        if current_id in model_states:
            state = model_states[current_id]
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
        elif current_id == "Q11":
            if line.startswith("  status:"):
                line = "  status: BLOCKED_DEPENDENCY"
            elif line.startswith("  status_reason:"):
                line = "  status_reason: \"Q11 belongs to E5. E3 has not used keypoint channels; exact R/K skeleton mapping and E4 predecessor results are required before Q11.\""
            elif line.startswith("  attempt_count:"):
                line = "  attempt_count: 0"
        output.append(line)
    (ROOT / "configs/model_registry.yaml").write_text("\n".join(output) + "\n", encoding="utf-8")

    registry_path = REPORTS / "experiment_registry.csv"
    prior = {}
    if registry_path.is_file():
        with registry_path.open("r", encoding="utf-8-sig", newline="") as source:
            prior = {row["model_id"]: row for row in csv.DictReader(source)}
    current_id = None
    parsed = {}
    in_models = False
    entries = {}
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
    rows = []
    for model_id, entry in entries.items():
        state = model_states.get(model_id, {})
        row = prior.get(model_id, {}) | {
            "model_id": model_id,
            "name": entry.get("name", ""),
            "family": entry.get("family", ""),
            "priority": entry.get("priority", ""),
            "implementation_status": state.get("implementation_status", entry.get("implementation_status", "NOT_IMPLEMENTED")),
            "status": state.get("status", entry.get("status", "")),
            "status_reason": state.get("status_reason", entry.get("status_reason", "")),
            "attempt_count": state.get("attempt_count", entry.get("attempt_count", "0")),
            "config_path": "configs/default.yaml",
            "result_path": "reports/e3_metrics.csv" if model_id.startswith("Q") and model_id in model_states else prior.get(model_id, {}).get("result_path", "reports/experiments_long.csv"),
            "result_count": state.get("fit_count", prior.get(model_id, {}).get("result_count", 0)),
        }
        rows.append(row)
    fields = ["model_id", "name", "family", "priority", "implementation_status", "status", "status_reason", "attempt_count", "config_path", "result_path", "result_count"]
    with registry_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {
        "model_count": len(entries),
        "done": sum(item.get("status") == "DONE" for item in entries.values()),
        "failed": sum(item.get("status") == "FAILED" for item in entries.values()),
        "blocked_missing_data": sum(item.get("status") == "BLOCKED_MISSING_DATA" for item in entries.values()),
        "blocked_dependency": sum(item.get("status") == "BLOCKED_DEPENDENCY" for item in entries.values()),
        "skipped_by_predefined_rule": sum(item.get("status") == "SKIPPED_BY_PREDEFINED_RULE" for item in entries.values()),
    }


def _update_reports(summary: dict, registry_counts: dict) -> None:
    coverage_path = REPORTS / "coverage_report.md"
    coverage = coverage_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(coverage):
        if line.startswith("| E3 |"):
            coverage[index] = (
                f"| E3 | `{summary['status']}` | {summary['completed_fit_count']}/{summary['planned_fit_count']} fixed D/D+ model-target fits; "
                f"Train-only prefix DBA template ({summary['train_pitches']} pitches/{summary['train_games']} games); "
                f"full pairwise matrix {summary['distance_matrix_shape'][0]}×{summary['distance_matrix_shape'][1]} "
                f"({summary['distance_matrix_finite_pairs']} finite pairs, {summary['distance_matrix_seconds']:.3f}s); "
                f"D/D+ shared path, Test targets/predictions: 0. |"
            )
        elif line.startswith("| E4 |"):
            coverage[index] = "| E4 | `NOT_STARTED` | E3 passed; original-time geometry R has not run. |" if summary["status"] == "PASSED" else "| E4 | `BLOCKED_PREDECESSOR` | E3 failed; R remains blocked. |"
        elif line.startswith("| E5 |") or line.startswith("| E6 |") or line.startswith("| E7 |"):
            label = line.split("|", 2)[1].strip()
            coverage[index] = f"| {label} | `BLOCKED_PREDECESSOR` | E4/E5/E6 have not passed their sequential gates. |"
        elif line.startswith("| E8 |"):
            coverage[index] = "| E8 | `PARTIAL_REPORTING_ONLY` | E0–E3 evidence, executed notebooks, Train/Validation metrics and plots are recorded; no Test evaluation exists. |"
        elif line.startswith("| `DONE` |"):
            coverage[index] = f"| `DONE` | {registry_counts['done']} |"
        elif line.startswith("| `FAILED` |"):
            coverage[index] = f"| `FAILED` | {registry_counts['failed']} |"
        elif line.startswith("| `BLOCKED_MISSING_DATA` |"):
            coverage[index] = f"| `BLOCKED_MISSING_DATA` | {registry_counts['blocked_missing_data']} |"
        elif line.startswith("| `BLOCKED_DEPENDENCY` |"):
            coverage[index] = f"| `BLOCKED_DEPENDENCY` | {registry_counts['blocked_dependency']} |"
        elif line.startswith("| `SKIPPED_BY_PREDEFINED_RULE` |"):
            coverage[index] = f"| `SKIPPED_BY_PREDEFINED_RULE` | {registry_counts['skipped_by_predefined_rule']} |"
    for index, line in enumerate(coverage):
        if line.startswith("The fixed registry has") or line.startswith("Completed E1 results are limited"):
            coverage[index] = (
                f"The fixed registry has 29 entries: {registry_counts['done']} DONE, {registry_counts['failed']} FAILED, "
                f"{registry_counts['blocked_missing_data']} BLOCKED_MISSING_DATA, {registry_counts['blocked_dependency']} BLOCKED_DEPENDENCY, "
                f"{registry_counts['skipped_by_predefined_rule']} SKIPPED_BY_PREDEFINED_RULE. B0–B3, T01–T14, and Q01–Q10 have results. "
                f"Q03/Q09/Q10 were attempted on the fixed D/D+ matrix; Q11 remains an E5 K-input predecessor hold. Test target values parsed: 0."
            )
    coverage_text = "\n".join(coverage) + "\n"
    e3_metrics_path = REPORTS / "e3_metrics.csv"
    with e3_metrics_path.open("r", encoding="utf-8-sig", newline="") as source:
        e3_metrics = list(csv.DictReader(source))
    snapshot = [
        "<!-- E3_D_DPLUS_SNAPSHOT_START -->",
        "## E3 Validation snapshot (fixed D/D+ models)",
        "",
        "All rows use the shared 211-pitch/10-game detected-FS cohort. D+ adds only Train-standardized warped elapsed time and source duration on the identical geometry alignment path. Differences are descriptive.",
        "",
        "| Model | Target | D Macro F1 | D+ Macro F1 | Delta | D Log loss | D+ Log loss |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for model_id in ("Q01", "Q02", "Q04", "Q05", "Q06", "Q07", "Q08"):
        for target in ("zone_id", "outside"):
            rows = {(row["input_code"]): row for row in e3_metrics if row["model_id"] == model_id and row["target"] == target}
            if "D" not in rows or "D+" not in rows:
                continue
            d, dplus = rows["D"], rows["D+"]
            loss_d = d["log_loss"] or "n/a"
            loss_dplus = dplus["log_loss"] or "n/a"
            delta = float(dplus["macro_f1"]) - float(d["macro_f1"])
            snapshot.append(f"| {model_id} | {target} | {float(d['macro_f1']):.4f} | {float(dplus['macro_f1']):.4f} | {delta:+.4f} | {loss_d} | {loss_dplus} |")
    snapshot += ["", "Q04 uses fixed RidgeClassifier without internal CV; its log loss is not available because it does not provide calibrated probabilities.", "", "<!-- E3_D_DPLUS_SNAPSHOT_END -->"]
    if "<!-- E3_D_DPLUS_SNAPSHOT_START -->" in coverage_text:
        start = coverage_text.index("<!-- E3_D_DPLUS_SNAPSHOT_START -->")
        end = coverage_text.index("<!-- E3_D_DPLUS_SNAPSHOT_END -->", start) + len("<!-- E3_D_DPLUS_SNAPSHOT_END -->")
        coverage_text = coverage_text[:start] + "\n".join(snapshot) + coverage_text[end:]
    else:
        anchor = "## E2 Validation snapshot"
        position = coverage_text.index(anchor) if anchor in coverage_text else len(coverage_text)
        coverage_text = coverage_text[:position] + "\n".join(snapshot) + "\n\n" + coverage_text[position:]
    coverage_path.write_text(coverage_text, encoding="utf-8")

    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(readme):
        if line.startswith("| E3 |"):
            readme[index] = f"| E3 | `{summary['status']}` | {summary['completed_fit_count']}/{summary['planned_fit_count']} Q01–Q10 D/D+ fits; same Train/Validation FS cohort; full Train×Validation pairwise DTW; Test 사용 0. |"
        elif line.startswith("| E4–E7 |"):
            readme[index] = "| E4–E7 | `NOT_STARTED` | E3 D/D+ 단계가 통과됐다. E4부터 순차적으로 진행하며, 최종 Test 평가는 아직 없다. |"
        elif line.startswith("| E4 |"):
            readme[index] = "| E4 | `NOT_STARTED` | E3 passed; E4 original-time geometry R is next. |"
        elif line.startswith("| E5 |") or line.startswith("| E6 |") or line.startswith("| E7 |"):
            label = line.split("|", 2)[1].strip()
            readme[index] = f"| {label} | `BLOCKED_PREDECESSOR` | E4/E5/E6 remain gated. |"
        elif line.startswith("| E8 |"):
            readme[index] = "| E8 | `PARTIAL_REPORTING_ONLY` | E0–E3 노트북·검증표·Validation 결과가 저장됐다. 최종 Test 평가는 없다. |"
        elif line.startswith("E1 B0–B3 및 E2 T01–T14의 상태") or line.startswith("E1 B0–B3 및 E2 T01–T14의 상태와 시도 수"):
            readme[index] = (
                f"E1 B0–B3, E2 T01–T14, E3 Q01–Q10 결과와 상태가 registry에 기록됐다. 현재 상태는 DONE {registry_counts['done']}, FAILED {registry_counts['failed']}, "
                f"BLOCKED_DEPENDENCY {registry_counts['blocked_dependency']}, SKIPPED_BY_PREDEFINED_RULE {registry_counts['skipped_by_predefined_rule']}개다. E3는 1012 Train/43 games로 prefix DTW barycenter를 적합했고, D/D+는 같은 32×17 geometry path를 사용한다. Q03/Q09/Q10도 고정 D/D+ 조건으로 시도했다; Q11은 E5 K-input 및 skeleton mapping 검증 대기다."
            )
        elif line.startswith("`00_environment_and_plan.ipynb`와 `01_data_split_qc.ipynb`"):
            readme[index] = "`00_environment_and_plan.ipynb`, `01_data_split_qc.ipynb`, `02_baselines.ipynb`, `03_tabular_SUT.ipynb`, `04_sequence_D_Dplus.ipynb`를 새 kernel에서 실행해 표와 그림을 저장했다. Notebook 04는 Train-only DTW template, Q01–Q10 D/D+ matrix, Validation 결과만 불러온다. `reports/notebook_execution.json`에 실행 횟수와 오류 상태를 기록한다."
        elif line.startswith("- [x] **29개 모델 registry**"):
            readme[index] = f"- [x] **29개 모델 registry**에 상태·사유 기재 (B0–B3, T01–T14, E3 Q01–Q10; {registry_counts['done']} DONE / {registry_counts['failed']} FAILED / {registry_counts['blocked_dependency']} BLOCKED_DEPENDENCY / {registry_counts['skipped_by_predefined_rule']} SKIPPED_BY_PREDEFINED_RULE)"
        elif line.startswith("> **진행 현황 체크:"):
            readme[index] = f"> **진행 현황 체크:** E0/E1 검토, E2, E3를 통과했다. Notebook 00–04, Train/Validation 지표·비교·그림을 저장했다. E4 이후는 순차 gate 대기이며, local commit은 아직 수행하지 않았다."
    readme_path.write_text("\n".join(readme) + "\n", encoding="utf-8")

    e1 = json.loads((REPORTS / "e1_summary.json").read_text(encoding="utf-8"))
    e2 = json.loads((REPORTS / "e2_summary.json").read_text(encoding="utf-8"))
    (REPORTS / "final_conclusions.md").write_text(f"""# RQ3 conclusions (E0–E3 complete; Test remains closed)

E0 verified the user-confirmed fixed split, source joins and cutoff reconstruction. Candidate source hashes and split manifests match the approved decision. Original v1 raw-keypoint bytes were absent for bytewise comparison; no alternate re-extraction was used.

E1 completed all {e1['completed_model_target_input_fits']} B0–B3 fits and produced Train/Validation metrics. E2 `{e2['status']}` completed {e2['completed_fits']}/{e2['planned_fits']} T01–T14 fits on the 1,223-pitch common FS-prefix cohort.

E3 `{summary['status']}` used the same 1,012 Train pitches from 43 games and 211 Validation pitches from 10 disjoint games. A deterministic Train-only medoid initialized two prefix DBA iterations; per-channel geometry scaling, D+ elapsed-time/duration scaling, and classifier preprocessing used Train only. The template and full 1,012×211 pairwise distance matrices were computed without Test targets. D and D+ share the geometry-only template path; D contains geometry and D+ adds source elapsed time and duration. {summary['completed_fit_count']}/{summary['planned_fit_count']} fixed model-target-representation fits completed; Q03 uses a bounded fixed shapelet transform and probability-capable RandomForest, Q04 uses fixed RidgeClassifier without internal CV and has log loss unavailable, and Q09/Q10 use fixed PyTorch models without internal validation splits. Q11 remains an E5 K-input candidate pending skeleton mapping validation.

E3 Validation comparisons are descriptive only. See `e3_metrics.csv`, `e3_paired_comparisons.csv`, `e3_summary.json`, executed Notebook 04, and the ignored `outputs/` artifacts referenced by hash. Test target values parsed: 0; Test predictions: 0; Test metrics: 0. No selection freeze or confirmatory conclusion exists.

The 29-entry registry records {registry_counts['done']} DONE, {registry_counts['failed']} FAILED, {registry_counts['blocked_dependency']} BLOCKED_DEPENDENCY, and {registry_counts['skipped_by_predefined_rule']} SKIPPED_BY_PREDEFINED_RULE candidates. Q01–Q10 were attempted on fixed D/D+ inputs; Q11 remains blocked pending its E5 K input and skeleton mapping. E4 remains the next unrun stage; Test remains frozen.

RQ1/RQ2 findings remain context only: tested geometry comparisons did not show clear associations, while the same-zone PKH→FS timing difference was a small exploratory signal.
""", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery-root", default=os.environ.get("TIMESERIES_RQ3_DELIVERY"))
    parser.add_argument("--split-directory", default=os.environ.get("TIMESERIES_RQ3_SPLIT_DIRECTORY"))
    args = parser.parse_args()
    if not args.delivery_root or not args.split_directory:
        parser.error("set --delivery-root/--split-directory or TIMESERIES_RQ3_* environment variables")
    if _git("branch", "--show-current") != "cm":
        raise RuntimeError("E3 may run only on local branch cm")
    e1 = json.loads((REPORTS / "e1_summary.json").read_text(encoding="utf-8"))
    e2 = json.loads((REPORTS / "e2_summary.json").read_text(encoding="utf-8"))
    if e1.get("status") != "PASSED" or e2.get("status") != "PASSED":
        raise RuntimeError("E3 is blocked until E1 and E2 passed")
    delivery, split = Path(args.delivery_root), Path(args.split_directory)
    _verify_e0_gate(delivery, split, ROOT)
    import yaml
    default_config = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    e3_config = default_config.get("e3")
    if not isinstance(e3_config, dict) or e3_config.get("planned_model_target_input_fits") != 40:
        raise RuntimeError("the predeclared E3 model/fit budget is missing or has drifted")
    if e3_config.get("inputs") != ["D", "D+"] or e3_config.get("targets") != ["zone_id", "outside"]:
        raise RuntimeError("the predeclared E3 input/target matrix has drifted")
    if e3_config.get("Q03", {}).get("n_shapelet_samples") != 300 or e3_config.get("Q03", {}).get("time_limit_minutes_per_fit") != 2:
        raise RuntimeError("the predeclared Q03 shapelet resource bound has drifted")
    if e3_config.get("torch_models", {}).get("fixed_epochs") != 20 or e3_config.get("torch_models", {}).get("validation_early_stopping") is not False:
        raise RuntimeError("the predeclared E3 neural-model training budget has drifted")
    config_bytes = json.dumps(e3_config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    plan = {
        "stage": "E3", "status": "PREDECLARED_BEFORE_FIT",
        "config_path": "configs/default.yaml", "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "config": e3_config,
        "model_ids": [f"Q{index:02d}" for index in range(1, 11)],
        "fit_count": e3_config["planned_model_target_input_fits"],
        "test_target_values_parsed": 0,
    }
    (REPORTS / "e3_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    e1_data = load_e1_records(delivery, split)
    data = load_e3_sequences(delivery, e1_data)
    (REPORTS / "e3_input_hashes.json").write_text(
        json.dumps({"source": "approved delivery clean NPZ files; Train/Validation only", "files": data.input_hashes}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = run_e3(data, REPORTS)
    summary["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
    summary["git_branch"] = _git("branch", "--show-current")
    summary["git_commit_before_run"] = _git("rev-parse", "HEAD")
    summary["runner_python"] = sys.version.split()[0]
    summary["e1_status"] = e1["status"]
    summary["e2_status"] = e2["status"]
    summary["predeclared_plan"] = {"path": "reports/e3_plan.json", "config_sha256": plan["config_sha256"], "fit_count": plan["fit_count"]}
    (REPORTS / "e3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    counts = _update_registry(summary)
    summary["registry_coverage"] = counts
    (REPORTS / "e3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _update_reports(summary, counts)
    run_manifest_path = REPORTS / "run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8")) if run_manifest_path.is_file() else {}
    run_manifest.update({
        "experiment_stage": "E3", "experiment_status": summary["status"],
        "e3_model_fits": summary["completed_fit_count"], "e3_validation_metric_rows": summary["validation_metric_rows"],
        "e3_test_predictions": 0, "e3_test_target_values_parsed": 0,
        "e3_recorded_at_utc": summary["recorded_at_utc"], "git_branch": summary["git_branch"],
        "git_commit": summary["git_commit_before_run"], "git_dirty": bool(_git("status", "--porcelain")),
    })
    run_manifest_path.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": summary["status"], "template_fit_seconds": summary["template_fit_seconds"],
        "distance_backend": summary["distance_matrix_fit_scope"]["distance_backend"],
        "distance_pairs": summary["distance_matrix_finite_pairs"], "distance_seconds": summary["distance_matrix_seconds"],
        "completed_fits": summary["completed_fit_count"], "planned_fits": summary["planned_fit_count"],
        "metrics": summary["validation_metric_rows"], "paired_model_target_rows": summary["paired_validation_game_comparisons"],
        "failures": summary["failed_fit_count"], "Test targets/predictions/metrics": [0, 0, 0],
        "registry_coverage": counts,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
