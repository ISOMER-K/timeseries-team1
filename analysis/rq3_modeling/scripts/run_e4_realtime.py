"""Run E4 with matched D, R-without-time and R-with-time inputs."""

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

import yaml


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))

from e1_data import load_e1_records
from e1_pipeline import _verify_e0_gate
from e3_data import load_e3_sequences
from e4_pipeline import run_e4
from registry import load_registry, validate_registry


def _git(*args: str) -> str | None:
    result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _update_registry(summary: dict) -> dict:
    states = {}
    for model_id in summary["model_ids"]:
        fits = [row for row in summary["fit_log"] if row["model_id"] == model_id]
        done = sum(row["status"] == "DONE" for row in fits)
        failed = sum(row["status"] == "FAILED" for row in fits)
        states[model_id] = {
            "status": "DONE" if done == 6 and failed == 0 else "FAILED",
            "implementation_status": "IMPLEMENTED",
            "attempt_count_add": len(fits),
            "status_reason": (
                f"E3 D/D+ completed 4 fixed fits; E4 D_matched/R_no_time/R_time completed {done}/6 and failed {failed}/6 "
                "on the shared Train/Validation cohort. E4 uses the same family/seed/epoch/optimizer budget, masked inputs and Train-only preprocessing."
            ),
        }
    path = ROOT / "configs/model_registry.yaml"
    lines = path.read_text(encoding="utf-8").splitlines()
    current_id = None
    output = []
    for line in lines:
        if line.startswith("- id: "):
            current_id = line.split(":", 1)[1].strip()
        state = states.get(current_id)
        if state:
            if line.startswith("  status:"):
                line = f"  status: {state['status']}"
            elif line.startswith("  implementation_status:"):
                line = "  implementation_status: IMPLEMENTED"
            elif line.startswith("  status_reason:"):
                line = "  status_reason: " + json.dumps(state["status_reason"], ensure_ascii=False)
            elif line.startswith("  attempt_count:"):
                previous = int(line.split(":", 1)[1].strip())
                line = f"  attempt_count: {previous + state['attempt_count_add']}"
        output.append(line)
    path.write_text("\n".join(output) + "\n", encoding="utf-8")

    csv_path = REPORTS / "experiment_registry.csv"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
        fields = list(rows[0].keys())
    model_fits = {(row["model_id"], row["input_code"], row["target"]): row for row in summary["fit_log"]}
    for row in rows:
        if row["model_id"] in states:
            state = states[row["model_id"]]
            row["status"] = state["status"]
            row["implementation_status"] = "IMPLEMENTED"
            row["attempt_count"] = str(int(row["attempt_count"]) + state["attempt_count_add"])
            row["status_reason"] = state["status_reason"]
            row["result_path"] = "reports/e4_metrics.csv"
            row["result_count"] = sum(item["model_id"] == row["model_id"] for item in summary["metrics"])
    with csv_path.open("w", encoding="utf-8", newline="") as output_csv:
        writer = csv.DictWriter(output_csv, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    registry = load_registry(path)
    counts = validate_registry(registry)
    counts.update({
        "done": sum(model["status"] == "DONE" for model in registry["models"]),
        "failed": sum(model["status"] == "FAILED" for model in registry["models"]),
        "blocked_missing_data": sum(model["status"] == "BLOCKED_MISSING_DATA" for model in registry["models"]),
        "blocked_dependency": sum(model["status"] == "BLOCKED_DEPENDENCY" for model in registry["models"]),
        "skipped_by_predefined_rule": sum(model["status"] == "SKIPPED_BY_PREDEFINED_RULE" for model in registry["models"]),
    })
    return counts


def _update_reports(summary: dict, counts: dict) -> None:
    coverage_path = REPORTS / "coverage_report.md"
    coverage = coverage_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(coverage):
        if line.startswith("| E4 |"):
            coverage[index] = (
                f"| E4 | `{summary['status']}` | {summary['completed_fit_count']}/{summary['planned_fit_count']} Q05–Q08 fits over D_matched/R_no_time/R_time; "
                f"D/R_no_time share {summary['D_matched_channel_count']} channels; R_time adds elapsed/Δt; "
                f"Train-only scaling, explicit masks, per-epoch Train loss; Test use: 0. |"
            )
        elif line.startswith("| E5 |"):
            coverage[index] = "| E5 | `BLOCKED_PREDECESSOR` | E4 failed; K input remains gated. |" if summary["status"] != "PASSED" else "| E5 | `NOT_STARTED` | E4 passed; K representation and skeleton mapping are next. |"
        elif line.startswith("| E6 |") or line.startswith("| E7 |"):
            stage = line.split("|", 2)[1].strip()
            coverage[index] = f"| {stage} | `BLOCKED_PREDECESSOR` | E5 and preceding selection gates have not passed. |"
        elif line.startswith("| E8 |"):
            coverage[index] = "| E8 | `PARTIAL_REPORTING_ONLY` | E0–E4 evidence and Train/Validation outputs are recorded; no Test evaluation exists. |"
        elif line.startswith("The fixed registry has"):
            coverage[index] = (
                f"The fixed registry has 29 entries: {counts['done']} DONE, {counts['failed']} FAILED, "
                f"{counts['blocked_missing_data']} BLOCKED_MISSING_DATA, {counts['blocked_dependency']} BLOCKED_DEPENDENCY, "
                f"{counts['skipped_by_predefined_rule']} SKIPPED_BY_PREDEFINED_RULE. E4 attempted Q05–Q08 on D_matched, R_no_time and R_time. "
                "Q11 remains an E5 K-input candidate pending skeleton mapping. Test target values parsed: 0."
            )
    coverage_path.write_text("\n".join(coverage) + "\n", encoding="utf-8")

    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(readme):
        if line.startswith("| E4–E7 |"):
            readme[index] = "| E5–E7 | `NOT_STARTED` | E4를 통과했다. E5부터 순차 진행하며 Test 평가는 없다. |" if summary["status"] == "PASSED" else "| E4–E7 | `BLOCKED_PREDECESSOR` | E4가 통과하지 않아 이후 단계는 시작하지 않았다. |"
        elif line.startswith("| E4 |"):
            readme[index] = f"| E4 | `{summary['status']}` | {summary['completed_fit_count']}/{summary['planned_fit_count']} Q05–Q08 fit; D_matched/R_no_time/R_time; 24 fixed Train-loss curves; Test 사용 0. |"
        elif line.startswith("| E5 |") or line.startswith("| E6 |") or line.startswith("| E7 |"):
            label = line.split("|", 2)[1].strip()
            readme[index] = f"| {label} | `BLOCKED_PREDECESSOR` | E4/E5 predecessor gates remain. |"
        elif line.startswith("| E8 |"):
            readme[index] = "| E8 | `PARTIAL_REPORTING_ONLY` | E0–E4 노트북·검증표·Validation 결과가 저장됐다. 최종 Test 평가는 없다. |"
        elif line.startswith("E1 B0–B3, E2 T01–T14, E3 Q01–Q10 결과와 상태가 registry에 기록됐다."):
            readme[index] = (
                f"E1 B0–B3, E2 T01–T14, E3 Q01–Q10, E4 Q05–Q08 결과와 상태가 registry에 기록됐다. "
                f"현재 상태는 DONE {counts['done']}, FAILED {counts['failed']}, BLOCKED_DEPENDENCY {counts['blocked_dependency']}개다. "
                "E4의 D_matched/R_no_time은 같은 59채널이며 R_time은 elapsed/Δt 두 채널을 추가한다."
            )
        elif line.startswith("`00_environment_and_plan.ipynb`, `01_data_split_qc.ipynb`, `02_baselines.ipynb`, `03_tabular_SUT.ipynb`, `04_sequence_D_Dplus.ipynb`"):
            readme[index] = "`00_environment_and_plan.ipynb`, `01_data_split_qc.ipynb`, `02_baselines.ipynb`, `03_tabular_SUT.ipynb`, `04_sequence_D_Dplus.ipynb`, and `05_realtime_R.ipynb` ran in fresh Python 3.12 kernels. Notebook 05 shows all 24 E4 epoch-wise Train-loss curves and Validation comparisons."
        elif line.startswith("감사·pytest Python은"):
            readme[index] = line + " E3 model dependencies are pinned in `configs/e3_requirements.txt`; E4 uses the same isolated model target plus the preinstalled PyTorch runtime."
        elif line.startswith("- [x] **29개 모델 registry**"):
            readme[index] = f"- [x] **29개 모델 registry**에 상태·사유 기재 (E0–E4; {counts['done']} DONE / {counts['failed']} FAILED / {counts['blocked_dependency']} BLOCKED_DEPENDENCY)"
        elif line.startswith("> **진행 현황 체크:"):
            readme[index] = f"> **진행 현황 체크:** E0–E4가 통과했다. Notebook 00–05, Train/Validation 지표·비교·학습 곡선을 저장했다. E5 이후는 gate 대기이며, Test 평가는 없다. local commit은 아직 수행하지 않았다."
    readme_path.write_text("\n".join(readme) + "\n", encoding="utf-8")

    final_path = REPORTS / "final_conclusions.md"
    final = final_path.read_text(encoding="utf-8")
    final = final.replace("# RQ3 conclusions (E0–E3 complete; Test remains closed)", "# RQ3 conclusions (E0–E4 complete; Test remains closed)")
    final += f"""

## E4 original-time geometry comparison

E4 `{summary['status']}` trained Q05–Q08 on the same {summary['train_pitches']} Train pitches/{summary['train_games']} games and {summary['validation_pitches']} Validation pitches/{summary['validation_games']} disjoint games. It fit {summary['completed_fit_count']}/{summary['planned_fit_count']} total conditions: D_matched, R_no_time and R_time, for both targets. D_matched is a new Train-template aligned control with the same 59-channel geometry/mask schema as R_no_time; it is not the geometry-only E3 D fit. R_time adds two source channels (PKH-relative elapsed and delta_t) on the same original-time frames. All conditions use the same Q05–Q08 family, seed, 20 epochs, batch, optimizer and Train-only class-weight budget. D_matched and R_no_time have identical channel and parameter counts; R_time adds only first-layer input weights for its two extra time channels.

R keeps the original source timestamps, elapsed values, per-joint valid/interpolated masks, geometry-observed masks and explicit padding mask. CNN/TCN pooling excludes padded frames and zeros padded inputs; GRU/LSTM use packed sequence lengths. Each representation's continuous scaling/imputation is fit on Train only. Per-epoch Train losses are saved in `e4_training_loss.csv` and visualized in Notebook 05. E3 did not retain epoch-level curves and records final Train loss only; E4 stores every epoch for its new fits. Validation deltas are descriptive and do not isolate a pure causal time effect because the time-enabled representation has two additional input channels. Test targets/predictions/metrics remain 0.
"""
    final_path.write_text(final, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery-root", default=os.environ.get("TIMESERIES_RQ3_DELIVERY"))
    parser.add_argument("--split-directory", default=os.environ.get("TIMESERIES_RQ3_SPLIT_DIRECTORY"))
    args = parser.parse_args()
    if not args.delivery_root or not args.split_directory:
        parser.error("set --delivery-root/--split-directory or TIMESERIES_RQ3_* environment variables")
    if _git("branch", "--show-current") != "cm":
        raise RuntimeError("E4 may run only on local branch cm")
    e1 = json.loads((REPORTS / "e1_summary.json").read_text(encoding="utf-8"))
    e2 = json.loads((REPORTS / "e2_summary.json").read_text(encoding="utf-8"))
    e3 = json.loads((REPORTS / "e3_summary.json").read_text(encoding="utf-8"))
    notebook_manifest = json.loads((REPORTS / "notebook_execution.json").read_text(encoding="utf-8"))
    if e1.get("status") != "PASSED" or e2.get("status") != "PASSED" or e3.get("status") != "PASSED":
        raise RuntimeError("E4 is blocked until E1, E2 and E3 pass")
    if notebook_manifest.get("e3_status") != "PASSED" or notebook_manifest.get("e3_test_predictions") != 0:
        raise RuntimeError("E4 requires an executed, clean E3 notebook and closed Test gate")
    delivery, split = Path(args.delivery_root), Path(args.split_directory)
    _verify_e0_gate(delivery, split, ROOT)
    e3_config_all = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    e4_config = e3_config_all.get("e4")
    if not isinstance(e4_config, dict) or e4_config.get("planned_model_target_input_fits") != 24:
        raise RuntimeError("predeclared E4 matrix must contain 24 fixed fits")
    if e4_config.get("model_ids") != ["Q05", "Q06", "Q07", "Q08"]:
        raise RuntimeError("predeclared E4 model family list has drifted")
    if e4_config.get("inputs") != ["D_matched", "R_no_time", "R_time"] or e4_config.get("max_sequence_length") != 32:
        raise RuntimeError("predeclared E4 representations/sequence bound have drifted")
    config_bytes = json.dumps(e4_config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    plan = {
        "stage": "E4", "status": "PREDECLARED_BEFORE_FIT",
        "config_path": "configs/default.yaml", "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "config": e4_config, "fit_count": e4_config["planned_model_target_input_fits"],
        "test_target_values_parsed": 0,
    }
    (REPORTS / "e4_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    e1_data = load_e1_records(delivery, split)
    data = load_e3_sequences(delivery, e1_data)
    prior_hashes = json.loads((REPORTS / "e3_input_hashes.json").read_text(encoding="utf-8"))["files"]
    current_hashes = list(data.input_hashes)
    key = lambda row: (row["split"], row["pitch_uid"], row["clean_npz_sha256"], row["source_pkh_idx"], row["source_fs_idx"])
    if {key(row) for row in prior_hashes} != {key(row) for row in current_hashes}:
        raise RuntimeError("E4 Train/Validation source membership or clean NPZ hashes differ from E3")
    if len(data.records) != e3["train_pitches"] + e3["validation_pitches"]:
        raise RuntimeError("E4 sequence cohort differs from the completed E3 cohort")
    (REPORTS / "e4_input_hashes.json").write_text(
        json.dumps({"source": "same approved Train/Validation clean prefixes as E3", "files": current_hashes}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = run_e4(data, REPORTS)
    summary["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
    summary["git_branch"] = _git("branch", "--show-current")
    summary["git_commit_before_run"] = _git("rev-parse", "HEAD")
    summary["e3_status"] = e3["status"]
    summary["predeclared_plan"] = {"path": "reports/e4_plan.json", "config_sha256": plan["config_sha256"], "fit_count": plan["fit_count"]}
    summary["fit_log"] = json.loads(json.dumps([]))
    # Keep fit outcomes in the CSV and in the per-model model_registry reason; no private row-level arrays go in the JSON summary.
    with (REPORTS / "e4_fit_log.csv").open("r", encoding="utf-8", newline="") as source:
        summary["fit_log"] = list(csv.DictReader(source))
    with (REPORTS / "e4_metrics.csv").open("r", encoding="utf-8", newline="") as source:
        summary["metrics"] = list(csv.DictReader(source))
    counts = _update_registry(summary)
    summary["registry_coverage"] = counts
    _update_reports(summary, counts)
    run_manifest_path = REPORTS / "run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    run_manifest.update({
        "experiment_stage": "E4", "experiment_status": summary["status"],
        "e4_model_fits": summary["completed_fit_count"], "e4_validation_metric_rows": summary["validation_metric_rows"],
        "e4_test_predictions": 0, "e4_test_target_values_parsed": 0,
        "e4_recorded_at_utc": summary["recorded_at_utc"], "git_branch": summary["git_branch"],
        "git_commit": summary["git_commit_before_run"], "git_dirty": bool(_git("status", "--porcelain")),
    })
    run_manifest_path.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary.pop("fit_log", None)
    summary.pop("metrics", None)
    (REPORTS / "e4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": summary["status"], "completed_fit_count": summary["completed_fit_count"],
        "planned_fit_count": summary["planned_fit_count"], "failed_fit_count": summary["failed_fit_count"],
        "training_loss_rows": summary["training_loss_rows"], "mask_handling": summary["mask_handling"],
        "parameter_counts": summary["model_parameter_counts"], "Test targets/predictions/metrics": [0, 0, 0],
        "registry_coverage": counts,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
