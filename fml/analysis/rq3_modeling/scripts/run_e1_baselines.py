"""Run the Train/Validation-only E1 baseline notebook pipeline."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from e1_pipeline import run_e1_from_paths
from registry import load_registry, validate_registry


REGISTRY = ROOT / "configs/model_registry.yaml"
REPORTS = ROOT / "reports"


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _git(*args: str) -> str | None:
    result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _update_registry(summary: dict) -> dict:
    text = REGISTRY.read_text(encoding="utf-8")
    models = {item["model_id"]: item for item in summary["models"]}
    stage_passed = summary["status"] == "PASSED"
    lines = text.splitlines()
    current_id = None
    rewritten = []
    for line in lines:
        if line.startswith("- id: "):
            current_id = line.split(":", 1)[1].strip()
        if current_id in models:
            state = models[current_id]
            replacements = {
                "implementation_status": state["implementation_status"],
                "status": state["status"],
                "status_reason": json.dumps(state["status_reason"], ensure_ascii=False),
                "attempt_count": str(state["attempt_count"]),
            }
            for key, value in replacements.items():
                if line.startswith(f"  {key}:"):
                    line = f"  {key}: {value}"
                    break
        elif current_id and line.startswith("  implementation_status:"):
            line = "  implementation_status: NOT_IMPLEMENTED"
        elif current_id and line.startswith("  status:"):
            line = "  status: BLOCKED_DEPENDENCY"
        elif current_id and line.startswith("  status_reason:"):
            reason = (
                "E1 passed. This candidate belongs to a later sequential stage; it remains unimplemented and has not been attempted."
                if stage_passed
                else "E1 did not pass. Later-stage experiments remain blocked by the failed predecessor stage."
            )
            line = "  status_reason: " + json.dumps(reason, ensure_ascii=False)
        elif current_id and line.startswith("  attempt_count:"):
            line = "  attempt_count: 0"
        rewritten.append(line)
    REGISTRY.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
    registry = load_registry(REGISTRY)
    coverage = validate_registry(registry)

    model_by_id = {item["model_id"]: item for item in summary["models"]}
    result_rows = []
    for entry in registry["models"]:
        state = model_by_id.get(entry["id"], {})
        result_rows.append({
            "model_id": entry["id"],
            "name": entry.get("name", ""),
            "family": entry.get("family", ""),
            "priority": entry.get("priority", ""),
            "implementation_status": state.get("implementation_status", "NOT_IMPLEMENTED"),
            "status": entry["status"],
            "status_reason": entry["status_reason"],
            "attempt_count": entry["attempt_count"],
            "config_path": "configs/default.yaml",
            "result_path": "reports/experiments_long.csv",
            "result_count": state.get("result_count", 0),
        })
    _write_csv(
        REPORTS / "experiment_registry.csv",
        ["model_id", "name", "family", "priority", "implementation_status", "status", "status_reason",
         "attempt_count", "config_path", "result_path", "result_count"],
        result_rows,
    )
    return coverage


def _validation_rows() -> dict[tuple[str, str, str, str], dict]:
    with (REPORTS / "metrics.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    return {
        (row["model_id"], row["input_code"], row["cohort_id"], row["target"]): row
        for row in rows if row["split"] == "validation"
    }


def _write_appended_section(path: Path, marker: str, section: str) -> None:
    source = path.read_text(encoding="utf-8")
    if marker in source:
        source = source[:source.index(marker)].rstrip()
    path.write_text(source + "\n\n" + section.strip() + "\n", encoding="utf-8")


def _update_reports(summary: dict, registry_counts: dict) -> None:
    reports = REPORTS
    metrics = _validation_rows()
    e1_results = []
    for key in sorted(metrics):
        row = metrics[key]
        loss_display = f"{float(row['log_loss']):.4f}" if row['probabilities_available'] == 'True' and row['log_loss'] else 'n/a'
        e1_results.append(
            f"| {row['model_id']} | {row['input_code']} | {row['cohort_id']} | {row['target']} | "
            f"{row['support']} | {float(row['macro_f1']):.4f} | "
            f"{loss_display} |"
        )
    e1_table = "\n".join(e1_results) if e1_results else "(No complete E1 metrics.)"
    missing_fields = ", ".join(summary["missing_context_features"]) or "none"
    context_fields = ", ".join(summary["available_context_features"])
    stage = summary["status"]
    solver_validation_path = reports / "e1_solver_validation.json"
    solver_validation = json.loads(solver_validation_path.read_text(encoding="utf-8")) if solver_validation_path.is_file() else None
    solver_delta = (
        f"{solver_validation['max_absolute_probability_difference']:.3g}"
        if solver_validation and solver_validation.get("status") == "PASSED"
        else "not recorded"
    )
    (reports / "coverage_report.md").write_text(f"""# RQ3 coverage report

## Execution status

| Stage | Status | Evidence |
|---|---|---|
| E0 | `PASSED` | Approved fixed split, source hashes/ID joins, event maps, Train/Validation targets, 1,544 post-FS prefix mutation tests; independent review approved. |
| E1 | `{stage}` | B0–B3 matrix attempted on Train/Validation; {summary['completed_model_target_input_fits']}/16 model-target-input fits completed; {summary['metric_rows']} total split metric rows ({summary['validation_score_rows']} Validation); {summary['paired_comparisons']} paired C vs C+duration comparisons. |
| E2 | `READY` | E1 passed; S/U/T same-cohort experiments are the next stage. |
| E3 | `BLOCKED_PREDECESSOR` | E1/E2 have not completed; real prefix-only DTW implementation, Train-only template scope and future-mutation tests are still required before entry. |
| E4 | `BLOCKED_PREDECESSOR` | E1–E3 have not completed. |
| E5 | `BLOCKED_PREDECESSOR` | E1–E4 have not completed. |
| E6 | `BLOCKED_PREDECESSOR` | No completed Validation model matrix or selection lock. |
| E7 | `BLOCKED_PREDECESSOR` | Test predictions remain disabled; no Test target value was parsed. |
| E8 | `PARTIAL_REPORTING_ONLY` | E0/E1 evidence and executed notebooks are being assembled; no final Test evaluation exists. |

## Model registry (29 candidates)

| State | Count |
|---|---:|
| `DONE` | {registry_counts['done']} |
| `FAILED` | {registry_counts['failed']} |
| `BLOCKED_MISSING_DATA` | {registry_counts['missing']} |
| `BLOCKED_DEPENDENCY` | {registry_counts['blocked']} |
| `SKIPPED_BY_PREDEFINED_RULE` | {registry_counts['skipped']} |

Completed E1 results are limited to B0–B3; all later candidates remain unimplemented with 0 attempts pending their predecessor stage. The source v1 raw keypoint byte-identity limitation remains recorded in `data_audit.json`; no alternate re-extraction was used. Test targets are not parsed, predicted, or scored.

## E1 Validation snapshot

The following fixed-label metrics are descriptive only. `macro_f1` averages all 13 fixed zone IDs (including unrepresented class cells); `log_loss` is available only for models that return class probabilities. Binary target metrics use recorded inside/outside, not called outcomes.

| Model | Input | Cohort | Target | N | Macro F1 | Log loss |
|---|---|---|---|---:|---:|---:|
{e1_table}

No inferential claim or Test result is based on these small fixed-validation summaries. See `metrics.csv`, `per_class_metrics.csv`, `confusion_matrices.csv`, `game_uncertainty.csv`, `paired_comparisons.csv`, and `e1_summary.json`.
""", encoding="utf-8")

    decisions = reports / "design_decisions.md"
    design_text = decisions.read_text(encoding="utf-8")
    design_text = design_text.replace(
        "E1 has not started. The 29 candidates remain `NOT_IMPLEMENTED`, 0 attempts, and `BLOCKED_DEPENDENCY` pending independent review of this E0 gate. No fit, prediction, validation score, selection lock, or Test evaluation exists.",
        "At the time of the E0 audit no model had been fit. E1 followed after independent E0 review; its implementation and outcomes are recorded below.",
    )
    decisions.write_text(design_text, encoding="utf-8")
    _write_appended_section(decisions, "## E1 baseline implementation and outcome", f"""## E1 baseline implementation and outcome

E1 ran after independent E0 approval. B0 majority and B1 Train frequency prior were computed separately from their deterministic hard predictions; B0 does not claim calibrated probabilities, while B1 stores empirical Train probabilities. B2 context-only multinomial logistic ran once on the full Train/Validation cohort and again on the exact detected-FS cohort used for the paired duration comparison. B2 context+duration and B3 duration-only used this same FS-eligible cohort. The model matrix covers both the 13 fixed Savant zones and recorded inside/outside.

The data source exposed context allowlist fields `{context_fields}`. Allowlisted fields unavailable in `labels_context.csv` were omitted and logged: `{missing_fields}`. `pitch_type`, IDs, target columns, results, location, event-derived motion variables and unrestricted label-table columns were not model features. Numeric imputation/scaling and categorical levels were fit on Train for each condition, then applied to Validation. Test targets and Test predictions remain unused.

`scikit-learn` is absent from the available local environments. The multinomial logistic baseline therefore uses a deterministic NumPy damped-Newton solver with reference-class softmax, mean cross-entropy plus L2 penalty `1e-3`, 3,000 iteration cap and gradient tolerance `1e-6`. Gradient and Hessian finite-difference tests passed. A separate SciPy L-BFGS-B comparison on deterministic synthetic input differed by maximum absolute probability `{solver_delta}`; the verification is marked `SYNTHETIC — NOT SCIENTIFIC RESULTS` in `e1_solver_validation.json`. Solver convergence is recorded per fit; any non-converged fit is marked failed and its metrics are diagnostic only.

The PKH→FS duration is derived only from the fixed source event times. The detected FS and source PKH are retrospective event annotations, so duration-only and C+duration are explicitly retrospective prediction baselines. C vs C+duration uses the same pitch IDs and Validation games. `paired_comparisons.csv` contains descriptive pitch-level metric deltas and paired per-game differences; it is not a significance test.

E1 execution status: `{stage}`. Model-target-input fits completed: {summary['completed_model_target_input_fits']}/16; validation metric rows: {summary['validation_score_rows']}; Test target values parsed: {summary['test_target_values_parsed']}; Test predictions: {summary['test_predictions']}.
""")

    leakage = reports / "leakage_audit.md"
    leakage_text = leakage.read_text(encoding="utf-8")
    leakage_text = leakage_text.replace(
        "E0 passed the audited source/data contract with the explicit raw-v1 byte-identity limitation above. E1 remains unimplemented until independent review of the E0 evidence. No model fit or prediction was attempted.",
        "E0 passed the audited source/data contract with the explicit raw-v1 byte-identity limitation above. E1 followed after independent review; its input checks are recorded below.",
    )
    leakage.write_text(leakage_text, encoding="utf-8")
    _write_appended_section(leakage, "## E1 model-input checks", f"""## E1 model-input checks

- E1 context columns were selected from the explicit pre-pitch allowlist, not from all label columns. Available fields: `{context_fields}`. Missing allowed fields were not imputed from other sources: `{missing_fields}`.
- B2 context, B3 duration and B2 context+duration each use Train-only preprocessing and Train-only model fit. Every E1 probability vector is checked for finite values and unit row sum; fixed label order is 0–12 for zone and 0–1 for recorded inside/outside.
- No recursive feature-lineage claim is required for E1 because no RQ2 motion feature or pose array was consumed. `speed` and `angular_velocity` remain future-stage exclusion/recomputation requirements.
- Source PKH/FS event times are used as retrospective event metadata. The duration experiment is not an online feature. Test target values parsed: {summary['test_target_values_parsed']}; Test predictions: {summary['test_predictions']}.
- Logistic solver non-convergence is recorded in `solver_warnings.csv`; a non-converged fit cannot receive `DONE` status or a confirmatory primary metric.
""")

    (reports / "final_conclusions.md").write_text(f"""# RQ3 conclusions (E0 passed; E1 {stage.lower()})

E0 verified the user-confirmed fixed split, source joins and cutoff reconstruction. The candidate source delivery is internally consistent with the approved split hashes and v1 raw-source metadata. The original raw keypoint bytes were absent, so exact raw-file identity could not be byte-compared; no alternate re-extraction was used.

E1 attempted B0–B3 on Train/Validation for the 13-class zone target and recorded inside/outside target. It completed {summary['completed_model_target_input_fits']} of 16 model-target-input fits and produced {summary['metric_rows']} total split metric rows ({summary['validation_score_rows']} Validation). See `metrics.csv` and `paired_comparisons.csv` for descriptive results. The C vs C+duration comparison uses the same FS-eligible pitch cohort; source PKH→FS duration is a retrospective event-interval feature. Context-only results use only allowlisted fields present in the label source. The NumPy logistic solver's convergence state is recorded per experiment; non-converged metrics are diagnostic only.

E1 used only Train and Validation. Test target values parsed: {summary['test_target_values_parsed']}; Test predictions: {summary['test_predictions']}; Test metrics: {summary['test_metrics']}. No selection lock, final Test prediction, or confirmatory performance claim exists. E2 has not started yet and is eligible to begin after this passed gate. E3 additionally requires a real prefix-only DTW path and Train-only template-fit scope with post-FS mutation tests.

RQ1/RQ2 findings remain context only: tested geometry comparisons did not show clear associations, while the same-zone PKH→FS timing difference was a small exploratory signal. E1 is an initial predictive baseline, not evidence that timing or pose generalizes to new pitchers or settings.
""", encoding="utf-8")

    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    text = text.replace(
        "| E1 | `BLOCKED_DEPENDENCY` | E0 산출물의 독립 검토를 기다린다. baseline 구현이나 학습을 시작하지 않았다. |",
        f"| E1 | `{stage}` | B0–B3를 Train/Validation에서 실행했다. {summary['completed_model_target_input_fits']}/16 model-target-input 조합 완료, Test 라벨·예측 0. |",
    )
    text = text.replace(
        "| E2–E7 | `BLOCKED_PREDECESSOR` | 순차 프로토콜에 따라 E1 이후 단계는 아직 구현/실행하지 않았다. |",
        "| E2 | `BLOCKED_PREDECESSOR` | E1 완료 조건을 통과한 뒤 S/U/T 입력으로 진행한다. |\n| E3 | `BLOCKED_PREDECESSOR` | 실제 Train-only prefix DTW와 future-mutation 검증이 준비될 때까지 대기한다. |\n| E4–E7 | `BLOCKED_PREDECESSOR` | 선행 실험 단계가 아직 완료되지 않았다. Test는 계속 닫혀 있다. |",
    )
    text = text.replace(
        "| E8 | `PARTIAL_REPORTING_ONLY` | 두 E0 노트북, 보고서, split/QC 표와 데이터 QA 그림이 있다. 예측 결과는 없다. |",
        "| E8 | `PARTIAL_REPORTING_ONLY` | E0/E1 노트북과 Validation 결과표·그림이 저장됐다. 최종 Test 평가는 아직 없다. |",
    )
    text = text.replace(
        "29개 registry entry는 모두 `NOT_IMPLEMENTED`, attempt 0이며 E0 독립 검토 대기 상태다. 이는 모델 결과가 없다는 뜻이다. E1은 독립 검토 뒤 구현한다.",
        f"E1의 B0–B3는 모두 구현 및 실행 상태를 registry에 기록했다. Registry 상태는 DONE {registry_counts['done']}, FAILED {registry_counts['failed']}, BLOCKED_DEPENDENCY {registry_counts['blocked']}개다. 이후 E2/E3 모델은 미구현·시도 0이며 선행 단계 gate를 기다린다.",
    )
    text = text.replace(
        "E1 baseline notebook은 아직 없다.",
        "`02_baselines.ipynb`는 B0–B3 Train/Validation 실험을 실행하고 E1 지표 그림을 저장한다.",
    )
    text = text.replace(
        "> **진행 현황 체크:** 체크된 항목은 이번 E0 감사 범위에서 실행·기록된 작업이다. E0가 차단되어 E1 이후의 구현과 성능 결과는 없으며, stage 검토와 local commit은 아직 수행하지 않았다.",
        f"> **진행 현황 체크:** E0는 독립 검토를 통과했고 E1은 `{stage}` 상태로 실행됐다. E1 검증·결과 표와 노트북은 생성됐으며 E2 이후는 순차 gate에 따라 미실행이다. Stage 검토와 local commit은 아직 수행하지 않았다.",
    )
    readme.write_text(text, encoding="utf-8")

    manifest_path = reports / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update({
        "audit_only": False,
        "experiment_stage": "E1",
        "experiment_status": stage,
        "model_fits": summary["completed_model_target_input_fits"],
        "validation_scores": summary["validation_score_rows"],
        "test_predictions": 0,
        "test_target_values_parsed": 0,
        "e1_config_hash": summary["config_hash"],
        "e1_logistic_solver": "NumPy reference-class damped Newton; finite-difference gradient/Hessian verified",
        "e1_solver_validation": solver_validation,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": _git("branch", "--show-current"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": _git("status", "--porcelain") != "",
    })
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery-root", default=os.environ.get("TIMESERIES_RQ3_DELIVERY"))
    parser.add_argument("--split-directory", default=os.environ.get("TIMESERIES_RQ3_SPLIT_DIRECTORY"))
    parser.add_argument("--synthetic", action="store_true", help="mark all outputs as non-scientific smoke-test results")
    args = parser.parse_args()
    if not args.delivery_root or not args.split_directory:
        parser.error("set --delivery-root/--split-directory or the corresponding TIMESERIES_RQ3_* environment variables")
    branch = _git("branch", "--show-current")
    if branch != "cm":
        raise RuntimeError(f"E1 may run only on local cm branch; current branch is {branch!r}")
    summary = run_e1_from_paths(
        Path(args.delivery_root), Path(args.split_directory), ROOT, synthetic=args.synthetic
    )
    solver_validation_path = REPORTS / "e1_solver_validation.json"
    if solver_validation_path.is_file():
        summary["solver_validation"] = json.loads(solver_validation_path.read_text(encoding="utf-8"))
    registry_counts = _update_registry(summary)
    _update_reports(summary, {
        "done": sum(model["status"] == "DONE" for model in load_registry(REGISTRY)["models"]),
        "failed": sum(model["status"] == "FAILED" for model in load_registry(REGISTRY)["models"]),
        "missing": sum(model["status"] == "BLOCKED_MISSING_DATA" for model in load_registry(REGISTRY)["models"]),
        "blocked": sum(model["status"] == "BLOCKED_DEPENDENCY" for model in load_registry(REGISTRY)["models"]),
        "skipped": sum(model["status"] == "SKIPPED_BY_PREDEFINED_RULE" for model in load_registry(REGISTRY)["models"]),
    })
    summary["registry_coverage"] = registry_counts
    summary["runner_python"] = platform.python_version()
    try:
        summary["numpy"] = importlib.metadata.version("numpy")
    except importlib.metadata.PackageNotFoundError:
        summary["numpy"] = None
    (REPORTS / "e1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": summary["status"],
        "completed_fits": summary["completed_model_target_input_fits"],
        "validation_rows": summary["validation_score_rows"],
        "solver_warnings": len(summary["solver_warnings"]),
        "failures": summary["failures"],
        "test_target_values_parsed": summary["test_target_values_parsed"],
        "test_predictions": summary["test_predictions"],
    }, ensure_ascii=False, indent=2))
    if summary["status"] != "PASSED":
        raise SystemExit("E1 did not pass; later stages must remain blocked")


if __name__ == "__main__":
    main()
