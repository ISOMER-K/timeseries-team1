"""Run E6 Validation-only paired game analysis, diagnostics and candidate freeze."""

from __future__ import annotations

import argparse
import csv
import hashlib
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
from e6_pipeline import run_e6
from registry import load_registry, validate_registry


E6_VERSIONED_INPUTS = (
    "reports/predictions_validation.csv",
    "reports/e3_predictions_validation.csv",
    "reports/e4_predictions_validation.csv",
    "reports/e5_predictions_validation.csv",
    "reports/e1_summary.json",
    "reports/e2_summary.json",
    "reports/e3_summary.json",
    "reports/e3_metrics.csv",
    "reports/e3_fit_log.csv",
    "reports/e4_summary.json",
    "reports/e4_metrics.csv",
    "reports/e4_fit_log.csv",
    "reports/e5_summary.json",
    "reports/e5_metrics.csv",
    "reports/e5_fit_log.csv",
    "reports/e5_input_hashes.json",
    "reports/e3_repair_amendment.json",
    "reports/data_audit.json",
    "reports/e2_input_hashes.json",
    "reports/e3_input_hashes.json",
    "reports/e4_input_hashes.json",
)
CODE_HASH_FILES = (
    "configs/default.yaml", "configs/model_registry.yaml", "configs/selection_rules.yaml",
    "src/baselines.py", "src/config_fingerprint.py", "src/e1_data.py", "src/e1_pipeline.py",
    "src/e2_data.py", "src/e2_features.py", "src/e2_pipeline.py", "src/e3_data.py",
    "src/e3_pipeline.py", "src/dtw_prefix.py", "src/prefix_data.py", "src/e4_pipeline.py",
    "src/e4_realtime.py", "src/e5_pipeline.py", "src/e5_realtime.py", "src/e5_graph.py",
    "src/e6_analysis.py", "src/e6_pipeline.py", "src/e7_data.py", "src/e7_gate.py", "src/e7_pipeline.py",
    "scripts/run_e6_validation.py", "scripts/run_e7_test.py",
    "tests/test_future_leakage.py", "tests/test_registry_coverage.py", "tests/test_split.py",
    "tests/test_split_evidence.py", "tests/test_prefix_data.py", "tests/test_dtw_train_only.py",
    "tests/test_source_evidence.py", "tests/test_time_and_masks.py", "tests/test_e6_analysis.py",
    "tests/test_e4_realtime.py", "tests/test_e6_pipeline.py", "tests/test_e7_data.py", "tests/test_e7_pipeline.py",
    "scripts/build_e6_notebook.py", "scripts/execute_e6_notebook.py", "scripts/build_e7_notebook.py",
)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def _notebook_code_sha256(path: Path) -> str:
    notebook = _json(path)
    cells = [
        {"cell_type": cell.get("cell_type"), "source": "".join(cell.get("source", []))}
        for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"
    ]
    return _sha256_bytes(json.dumps(cells, ensure_ascii=False, sort_keys=True).encode())


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _update_registry(fit_rows: list[dict], diagnostic_metrics: list[dict], seed_metrics: list[dict]) -> dict:
    add_attempts: dict[str, int] = {}
    for row in fit_rows:
        add_attempts[row["model_id"]] = add_attempts.get(row["model_id"], 0) + 1
    add_results: dict[str, int] = {}
    for row in diagnostic_metrics:
        add_results[row["model_id"]] = add_results.get(row["model_id"], 0) + 1
    for row in seed_metrics:
        if int(row["seed"]) != 42:
            add_results[row["model_id"]] = add_results.get(row["model_id"], 0) + 1
    state_rows = {
        model: {
            "attempts": attempts,
            "results": add_results.get(model, 0),
            "reason": (
                f"E1–E6 completed; E6 added {attempts} Train/Validation-only fixed-seed/QC-padding diagnostic fits. "
                "P01–P07 use same-pitch game-cluster bootstrap; Test targets/predictions/metrics remain unused."
            ),
        }
        for model, attempts in add_attempts.items()
    }
    registry_path = ROOT / "configs/model_registry.yaml"
    lines, updated = registry_path.read_text(encoding="utf-8").splitlines(), []
    current_id = None
    for line in lines:
        if line.startswith("- id: "):
            current_id = line.split(":", 1)[1].strip()
        state = state_rows.get(current_id)
        if state:
            if line.startswith("  status_reason:"):
                line = "  status_reason: " + json.dumps(state["reason"], ensure_ascii=False)
            elif line.startswith("  attempt_count:"):
                line = f"  attempt_count: {int(line.split(':', 1)[1].strip()) + state['attempts']}"
            elif line.startswith("  result_path:"):
                line = "  result_path: reports/e6_fit_log.csv"
            elif line.startswith("  result_count:"):
                line = f"  result_count: {int(line.split(':', 1)[1].strip()) + state['results']}"
        updated.append(line)
    registry_path.write_text("\n".join(updated) + "\n", encoding="utf-8")
    registry = load_registry(registry_path)
    counts = validate_registry(registry)
    counts.update({
        "done": sum(row["status"] == "DONE" for row in registry["models"]),
        "failed": sum(row["status"] == "FAILED" for row in registry["models"]),
        "blocked_missing_data": sum(row["status"] == "BLOCKED_MISSING_DATA" for row in registry["models"]),
        "blocked_dependency": sum(row["status"] == "BLOCKED_DEPENDENCY" for row in registry["models"]),
        "skipped_by_predefined_rule": sum(row["status"] == "SKIPPED_BY_PREDEFINED_RULE" for row in registry["models"]),
    })
    csv_path = REPORTS / "experiment_registry.csv"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields, rows = list(reader.fieldnames), list(reader)
    for row in rows:
        state = state_rows.get(row["model_id"])
        if state:
            row["attempt_count"] = str(int(row["attempt_count"]) + state["attempts"])
            row["result_count"] = str(int(row["result_count"]) + state["results"])
            row["result_path"] = "reports/e6_fit_log.csv"
            row["status_reason"] = state["reason"]
    with csv_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return counts


def _selection_lock(summary: dict, selection_rules: dict, code_hashes: dict, input_hashes: dict) -> dict:
    frozen_path = REPORTS / "e6_e7_frozen_candidates.csv"
    with frozen_path.open("r", encoding="utf-8", newline="") as source:
        frozen = list(csv.DictReader(source))
    pairs_path = REPORTS / "e6_selected_matched_pairs.csv"
    with pairs_path.open("r", encoding="utf-8", newline="") as source:
        pairs = list(csv.DictReader(source))
    rank_path = REPORTS / "e6_candidate_rankings.csv"
    with rank_path.open("r", encoding="utf-8", newline="") as source:
        rankings = list(csv.DictReader(source))
    track_winners = [row for row in rankings if row["rank"] == "1"]
    frozen_by_condition = {
        (row["stage"], row["model_id"], row["input_code"], row["target"]): row
        for row in frozen
    }
    frozen_conditions = {
        (row["stage"], row["model_id"], row["input_code"], row["target"])
        for row in frozen
    }
    missing_track_winners = [
        row for row in track_winners
        if (row["stage"], row["model_id"], row["input_code"], row["target"]) not in frozen_conditions
    ]
    if missing_track_winners:
        raise RuntimeError("E6 frozen candidates omit one or more recorded track winners")
    missing_fit_hash = [row for row in frozen if not row.get("fit_config_hash")]
    if missing_fit_hash:
        raise RuntimeError("E6 frozen candidates must all have deterministic fixed-fit hashes")
    for pair in pairs:
        for input_code in (pair["left_input"], pair["right_input"]):
            condition = (pair["stage"], pair["model_id"], input_code, pair["target"])
            if condition not in frozen_by_condition:
                raise RuntimeError(f"E6 frozen candidates omit matched-pair member {condition}")
            if not frozen_by_condition[condition].get("fit_config_hash"):
                raise RuntimeError(f"E6 matched-pair member has no deterministic fit hash: {condition}")
    for winner in track_winners:
        condition = (winner["stage"], winner["model_id"], winner["input_code"], winner["target"])
        winner["fit_config_hash"] = frozen_by_condition[condition]["fit_config_hash"]
    payload = {
        "lock_status": "FROZEN_PENDING_INDEPENDENT_REVIEW",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "E6",
        "protocol_status": selection_rules["protocol_status"],
        "validation_was_previously_inspected": True,
        "selection_is_exploratory": True,
        "numeric_thresholds_preexisting": False,
        "selection_source_principles": selection_rules["source_principles"],
        "candidate_hash_semantics": (
            "fit_config_hash is the deterministic canonical settings/input-contract hash with measured losses removed; "
            "legacy config_hash remains a result-sensitive serialized run fingerprint."
        ),
        "selection_rules_sha256": _sha256_file(ROOT / "configs/selection_rules.yaml"),
        "default_config_sha256": _sha256_file(ROOT / "configs/default.yaml"),
        "frozen_candidates_sha256": _sha256_file(frozen_path),
        "e6_selection_notebook_code_sha256": _notebook_code_sha256(ROOT / "notebooks/06_exploratory_selection.ipynb"),
        "e7_test_notebook_code_sha256": _notebook_code_sha256(ROOT / "notebooks/07_final_test.ipynb"),
        "freeze_amendment_sha256": _sha256_file(REPORTS / "e6_freeze_amendment.json"),
        "git_diff_sha256": _sha256_bytes(_git("diff", "--binary", "HEAD", "--", "analysis/rq3_modeling").encode()),
        "git_branch": _git("branch", "--show-current"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_working_tree_dirty": bool(_git("status", "--porcelain")),
        "code_file_sha256": code_hashes,
        "validation_input_sha256": input_hashes,
        "validation_cohort": {
            "pitches": summary["common_validation_pitches"],
            "games": summary["common_validation_games"],
        },
        "candidate_track_winners": track_winners,
        "matched_pair_winners": pairs,
        "frozen_conditions": frozen,
        "train_plus_validation_refit": selection_rules["selection"]["train_plus_validation_refit"],
        "test_labels_read_before_lock": False,
        "test_predictions_before_lock": 0,
        "test_metrics_before_lock": 0,
        "e7_authorized": False,
        "e7_gate": "independent review is required before Test labels, targets or metrics are accessed",
        "lock_sha256": "",
    }
    dependency_abort_path = REPORTS / "e7_pre_target_dependency_abort_amendment.json"
    dependency_source_lock = REPORTS / "selection_lock_pre_dependency_abort_recovery.json"
    if dependency_abort_path.is_file() and dependency_source_lock.is_file():
        dependency_abort = _json(dependency_abort_path)
        payload.update({
            "e7_pre_target_dependency_abort_amendment_sha256": _sha256_file(dependency_abort_path),
            "e7_pre_target_dependency_abort_source_lock_sha256": dependency_abort["source_selection_lock_sha256"],
            "e7_pre_target_dependency_abort_source_lock_file_sha256": _sha256_file(dependency_source_lock),
            "e7_pre_target_dependency_abort_source_lock_path": "reports/selection_lock_pre_dependency_abort_recovery.json",
            "e7_gate": (
                "attempt 3 failed importing CatBoost for frozen E2/T13 after 13 targetless predictions in memory; "
                "no Test targets/scores were read or Test result artifacts persisted; all frozen model dependencies "
                "must import before reservation or Test feature loading; independent review is required"
            ),
        })
    payload["lock_sha256"] = _sha256_bytes(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode())
    return payload


def _refresh_existing_lock_code_hashes() -> dict:
    """Refresh the final code snapshot in an already frozen, still-gated E6 lock.

    This metadata-only path is used when E6 has already updated the registry and
    the lock must capture that final registry file. It never loads split or
    delivery data and never changes frozen candidates or their settings hashes.
    """
    lock_path = REPORTS / "selection_lock.json"
    frozen_path = REPORTS / "e6_e7_frozen_candidates.csv"
    summary = _json(REPORTS / "e6_summary.json")
    lock = _json(lock_path)
    if summary.get("status") != "PASSED" or lock.get("e7_authorized") is not False:
        raise RuntimeError("Code-hash refresh requires a passed E6 lock that remains gated")
    if lock.get("frozen_candidates_sha256") != _sha256_file(frozen_path):
        raise RuntimeError("Frozen candidate file changed; code-hash refresh cannot alter selection evidence")
    with frozen_path.open("r", encoding="utf-8", newline="") as source:
        frozen = list(csv.DictReader(source))
    if lock.get("frozen_conditions") != frozen:
        raise RuntimeError("Frozen rows differ from the existing lock")
    if int(lock.get("test_predictions_before_lock", -1)) != 0 or int(lock.get("test_metrics_before_lock", -1)) != 0:
        raise RuntimeError("Code-hash refresh only accepts a lock with zero pre-lock Test outputs")

    old_lock_digest = _sha256_file(lock_path)
    current_candidates_digest = _sha256_file(frozen_path)
    amendment_path = REPORTS / "e6_lock_hash_amendment.json"
    superseded_amendment = None
    prior_amendment_archive = None
    if lock.get("code_hash_refresh_amendment_sha256"):
        if not amendment_path.is_file() or _sha256_file(amendment_path) != lock["code_hash_refresh_amendment_sha256"]:
            raise RuntimeError("The existing code-hash refresh amendment does not match its lock")
        previous_amendment = _json(amendment_path)
        previous_digest = _sha256_file(amendment_path)
        prior_amendment_path = REPORTS / f"e6_lock_hash_amendment_pre_refresh_{previous_digest[:12]}.json"
        if prior_amendment_path.exists():
            if _sha256_file(prior_amendment_path) != previous_digest:
                raise RuntimeError("A different archived code-hash refresh amendment already exists")
        else:
            prior_amendment_path.write_bytes(amendment_path.read_bytes())
        prior_amendment_archive = {
            "prior_code_hash_refresh_amendment_path": f"reports/{prior_amendment_path.name}",
            "prior_code_hash_refresh_amendment_sha256": previous_digest,
        }
        if previous_amendment.get("frozen_candidates_sha256") != current_candidates_digest:
            b2_path = REPORTS / "e6_b2_context_contract_amendment.json"
            b2_digest = lock.get("e6_b2_context_contract_amendment_sha256")
            if not b2_digest or not b2_path.is_file() or _sha256_file(b2_path) != b2_digest:
                raise RuntimeError("Candidate digest changed without the exact locked B2 context amendment")
            b2_amendment = _json(b2_path)
            if (previous_amendment.get("frozen_candidates_sha256") != b2_amendment.get("prior_frozen_candidates_sha256") or
                current_candidates_digest != b2_amendment.get("corrected_frozen_candidates_sha256")):
                raise RuntimeError("Code-hash refresh candidate digest is not explained by the B2 amendment")
            superseded_amendment = {
                "superseded_code_hash_refresh_amendment_path": f"reports/{prior_amendment_path.name}",
                "superseded_code_hash_refresh_amendment_sha256": previous_digest,
                "b2_context_contract_amendment_sha256": b2_digest,
            }
        elif previous_amendment.get("superseded_code_hash_refresh_amendment_path"):
            superseded_amendment = {
                key: previous_amendment[key]
                for key in (
                    "superseded_code_hash_refresh_amendment_path",
                    "superseded_code_hash_refresh_amendment_sha256",
                    "b2_context_contract_amendment_sha256",
                )
            }

    archive_path = REPORTS / f"selection_lock_pre_code_hash_refresh_{lock.get('lock_sha256', '')[:12]}.json"
    if archive_path.exists():
        if _sha256_file(archive_path) != old_lock_digest:
            raise RuntimeError("A different pre-refresh lock archive already exists")
    else:
        archive_path.write_bytes(lock_path.read_bytes())

    old_registry_hash = lock.get("code_file_sha256", {}).get("configs/model_registry.yaml")
    current_registry_hash = _sha256_file(ROOT / "configs/model_registry.yaml")
    code_hashes = {relative: _sha256_file(ROOT / relative) for relative in CODE_HASH_FILES}
    amendment = {
        "amendment": "E6 lock code-hash refresh",
        "reason": "Refresh all locked source hashes against the final E6 files without changing Validation outcomes or frozen settings.",
        "prior_lock_path": f"reports/{archive_path.name}",
        "prior_lock_file_sha256": _sha256_file(archive_path),
        "prior_lock_payload_sha256": lock.get("lock_sha256"),
        "frozen_candidates_sha256": current_candidates_digest,
        "frozen_candidate_count": len(frozen),
        "prior_model_registry_sha256": old_registry_hash,
        "final_model_registry_sha256": current_registry_hash,
        "candidate_rows_or_fit_config_hashes_changed": False,
        "validation_scores_or_metrics_changed": False,
        "test_labels_predictions_metrics_accessed": False,
        "test_predictions": 0,
        "test_metrics": 0,
        **(prior_amendment_archive or {}),
        **(superseded_amendment or {}),
    }
    _write_json(amendment_path, amendment)
    lock["code_file_sha256"] = code_hashes
    lock["code_hash_refresh_amendment_sha256"] = _sha256_file(amendment_path)
    lock["prior_lock_payload_sha256_before_code_hash_refresh"] = lock.get("lock_sha256")
    lock["lock_sha256"] = ""
    lock["lock_sha256"] = _sha256_bytes(json.dumps(lock, sort_keys=True, ensure_ascii=False).encode())
    _write_json(lock_path, lock)
    run_manifest_path = REPORTS / "run_manifest.json"
    if run_manifest_path.is_file():
        run_manifest = _json(run_manifest_path)
        run_manifest["selection_lock_sha256"] = lock["lock_sha256"]
        run_manifest["code_hash_refresh_amendment_sha256"] = lock["code_hash_refresh_amendment_sha256"]
        run_manifest["test_predictions"] = 0
        run_manifest["test_metrics"] = 0
        _write_json(run_manifest_path, run_manifest)
    return {
        "status": summary["status"],
        "frozen_candidates": len(frozen),
        "code_file_hashes": len(code_hashes),
        "prior_lock_file_sha256": old_lock_digest,
        "lock_file_sha256": _sha256_file(lock_path),
        "lock_payload_sha256": lock["lock_sha256"],
        "test_predictions": 0,
        "test_metrics": 0,
    }


def _update_reports(summary: dict, registry_counts: dict, lock: dict) -> None:
    coverage_path = REPORTS / "coverage_report.md"
    coverage = coverage_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(coverage):
        if line.startswith("| E6 |"):
            coverage[index] = "| E6 | `PASSED` | P01–P07 same-pitch comparisons; whole-game bootstrap; QC/padding baselines; posthoc three-seed neural stability diagnostics; E7 candidates frozen pending independent review. |"
        elif line.startswith("| E7 |"):
            coverage[index] = "| E7 | `BLOCKED_PREDECESSOR` | Selection lock is frozen but awaiting independent review; no Test targets, predictions or metrics. |"
        elif line.startswith("| E8 |"):
            coverage[index] = "| E8 | `PARTIAL_REPORTING_ONLY` | E0–E6 Train/Validation evidence is recorded; no Test evaluation exists. |"
    coverage = [line for line in coverage if not line.startswith("The fixed registry has 29 entries:")]
    coverage.append(
        f"The fixed registry has {registry_counts['model_count']} entries: {registry_counts['done']} DONE, "
        f"{registry_counts['failed']} FAILED, {registry_counts['blocked_missing_data']} BLOCKED_MISSING_DATA, "
        f"{registry_counts['blocked_dependency']} BLOCKED_DEPENDENCY, {registry_counts['skipped_by_predefined_rule']} SKIPPED_BY_PREDEFINED_RULE. "
        f"E6 added {summary['diagnostic_fit_count'] + summary['seed_stability_refits']} fits; total model-fit attempts: {registry_counts['attempt_count']}. Test targets parsed: 0."
    )
    coverage_path.write_text("\n".join(coverage) + "\n", encoding="utf-8")

    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(list(readme)):
        if line.startswith("| E6 |"):
            readme[index] = (f"| E6 | `PASSED` | 7 paired group sets, 10,000-replicate game-cluster bootstrap, QC/padding-only controls, "
                             f"posthoc 3-seed NN stability; {summary['e7_frozen_unique_conditions']} baseline, all-track-winner, "
                             "and matched-pair conditions frozen pending review. |")
        elif line.startswith("| E6–E7 |"):
            readme[index] = "| E6 | `PASSED` | 7 paired group sets, 10,000-replicate game-cluster bootstrap, QC/padding-only controls, posthoc 3-seed NN stability; E7 candidates frozen pending review. |"
            readme.insert(index + 1, "| E7 | `BLOCKED_PREDECESSOR` | Selection lock is frozen; independent review is required before Test labels/predictions/metrics. |")
        elif line.startswith("| E8 |"):
            readme[index] = "| E8 | `PARTIAL_REPORTING_ONLY` | E0–E6 notebooks, validation tables and outputs are saved. No final Test evaluation exists. |"
        elif line.startswith("E1–E5 result/status records"):
            readme[index] = f"E1–E6 results/status records are in the registry. Current state: DONE {registry_counts['done']}, FAILED {registry_counts['failed']}, BLOCKED_DEPENDENCY {registry_counts['blocked_dependency']}; total attempts {registry_counts['attempt_count']}. The E6 selection lock is frozen pending independent review."
        elif line.startswith("`00_environment_and_plan.ipynb`"):
            readme[index] = "`00_environment_and_plan.ipynb`, `01_data_split_qc.ipynb`, `02_baselines.ipynb`, `03_tabular_SUT.ipynb`, `04_sequence_D_Dplus.ipynb`, `05_realtime_R.ipynb`, and `06_validation_compare.ipynb` ran in fresh Python 3.12 kernels. Notebook 05 displays E4/E5 results; Notebook 06 shows P01–P07 game-cluster bootstrap intervals, QC/padding controls and seed-stability diagnostics."
        elif line.startswith("- [x] **29개 모델 registry**"):
            line = f"- [x] **29개 모델 registry**에 상태·사유 기재 (E0–E6; {registry_counts['done']} DONE / {registry_counts['failed']} FAILED / {registry_counts['blocked_dependency']} BLOCKED_DEPENDENCY)"
            readme[index] = line
        elif line.startswith("> **진행 현황 체크:**"):
            readme[index] = "> **진행 현황 체크:** E0–E6 고정 Validation 실험 및 선택 lock이 완료됐다. E7은 독립 검토 대기 상태이며 Test 라벨/예측/지표를 만들지 않았다. local commit은 아직 수행하지 않았다."
    readme_path.write_text("\n".join(readme) + "\n", encoding="utf-8")

    decisions_path = REPORTS / "design_decisions.md"
    decisions = decisions_path.read_text(encoding="utf-8")
    if "\n### E6 selection timing and freeze\n" in decisions:
        decisions = decisions.split("\n### E6 selection timing and freeze\n", 1)[0].rstrip() + "\n"
    decisions += "\n\n### E6 selection timing and freeze\n\n"
    decisions += (
        "README sections 7.1–7.2 originally state the primary macro-F1 metric, secondary log loss, paired pitch comparisons, "
        "game-cluster uncertainty, baseline/per-zone review, feasibility/leakage checks, and a multi-seed neural stability check. "
        "No `selection_rules.yaml` or numeric acceptance threshold existed before E1–E5 Validation scores were observed. "
        "The new E6 rules file was written afterward as an operational selection procedure, explicitly marked posthoc; it does not claim preregistration. "
        "All seven P01–P07 pairs are reported on identical pitch IDs, with 10,000 whole-game resamples per row. QC-only and padding-only Q06 controls "
        "are separate; the former uses confidence/QC masks, the latter only valid-frame length. Three-seed NN diagnostics select the per-target top E5 Q06/Q07 condition "
        "by already observed Validation macro-F1, so they are exploratory. Matched D/D+, D_matched/R_time, and R_time/K_time model/input pairs are all included in the frozen E7 candidates. "
        "The lock is pending independent review; no Test target values were read.\n"
    )
    decisions_path.write_text(decisions, encoding="utf-8")

    conclusions_path = REPORTS / "final_conclusions.md"
    conclusions = conclusions_path.read_text(encoding="utf-8")
    conclusions = conclusions.replace("# RQ3 conclusions (E0–E5 complete; Test remains closed)", "# RQ3 conclusions (E0–E6 complete; Test remains closed)")
    conclusions = conclusions.replace("Independent review is pending before E6, and Test remains frozen.", "E5 review approved before E6. The E6 selection lock awaits independent review before E7, and Test remains frozen.")
    if "\n## E6 exploratory selection and paired evidence\n" in conclusions:
        conclusions = conclusions.split("\n## E6 exploratory selection and paired evidence\n", 1)[0].rstrip() + "\n"
    conclusions += "\n\n## E6 exploratory selection and paired evidence\n\n"
    conclusions += (
        f"E6 `PASSED` completed {summary['paired_comparison_rows']} Validation pair rows across all seven registry comparisons P01–P07, "
        f"with 10,000 whole-game cluster bootstrap resamples per row over the common 211 pitches/10 games. "
        f"It also completed {summary['diagnostic_fit_count']} Q06 QC-only/padding-only fits and {summary['seed_stability_refits']} extra-seed refits; "
        "the three-seed diagnostics were selected posthoc from existing E5 Validation macro-F1 and remain exploratory. The original README supplied metric/interpretation principles "
        "but no numeric threshold or `selection_rules.yaml`; those operational rules were added after prior Validation results were visible, and are not described as preregistered. "
        f"The resulting E7 candidate lock contains {summary['e7_frozen_unique_conditions']} unique model-target-input conditions, including B1/B2 and matched D/D+, D_matched/R_time, and R_time/K_time pairs. "
        "No Test label, prediction or metric was read or generated. E7 remains gated on independent review of `reports/selection_lock.json`.\n"
    )
    conclusions_path.write_text(conclusions, encoding="utf-8")

    manifest_path = REPORTS / "run_manifest.json"
    manifest = _json(manifest_path)
    manifest.update({
        "e6_status": summary["status"],
        "e6_summary_sha256": _sha256_file(REPORTS / "e6_summary.json"),
        "selection_lock_sha256": lock["lock_sha256"],
        "e6_test_target_values_parsed": 0,
        "e6_test_predictions": 0,
        "e6_test_metrics": 0,
        "e6_pair_groups": 7,
        "e6_pair_rows": summary["paired_comparison_rows"],
    })
    _write_json(manifest_path, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery-root")
    parser.add_argument("--split-directory")
    parser.add_argument("--refresh-existing-lock-code-hashes", action="store_true",
                        help="metadata-only refresh of locked source hashes after the registry is finalized")
    args = parser.parse_args()
    if args.refresh_existing_lock_code_hashes:
        print(json.dumps(_refresh_existing_lock_code_hashes(), ensure_ascii=False, indent=2))
        return
    if not args.delivery_root or not args.split_directory:
        parser.error("--delivery-root and --split-directory are required unless refreshing an existing lock")
    delivery_root, split_directory = Path(args.delivery_root), Path(args.split_directory)
    config_all = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    config = config_all["e6"]
    rules = yaml.safe_load((ROOT / config["selection_rules_path"]).read_text(encoding="utf-8"))
    if rules.get("validation_was_previously_inspected") is not True or rules.get("numeric_thresholds", {}).get("status") != "none_were_specified_before_validation_inspection":
        raise ValueError("E6 rules must disclose prior Validation inspection and missing pre-existing thresholds")
    gate = _verify_e0_gate(delivery_root, split_directory, ROOT)
    stage_summaries = {f"e{index}": _json(REPORTS / f"e{index}_summary.json") for index in range(1, 6)}
    if _json(REPORTS / "e3_summary.json").get("status") != "PASSED":
        raise RuntimeError("E6 is blocked while E3 replay verification is provisional or review-required")
    if any(item.get("status") != "PASSED" for item in stage_summaries.values()):
        raise RuntimeError("E6 requires E1–E5 to be PASSED")
    inputs = {relative: _sha256_file(ROOT / relative) for relative in E6_VERSIONED_INPUTS}
    code_hashes = {relative: _sha256_file(ROOT / relative) for relative in CODE_HASH_FILES}
    default_hash, rules_hash = _sha256_file(ROOT / "configs/default.yaml"), _sha256_file(ROOT / "configs/selection_rules.yaml")
    plan = {
        "stage": "E6", "status": "PLAN_LOCKED_BEFORE_E6_FITS", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_status": rules["protocol_status"], "validation_already_inspected": True,
        "preexisting_numeric_thresholds": False,
        "source_principles": rules["source_principles"], "comparison_ids": rules["paired_comparisons"]["mapping"],
        "bootstrap": rules["paired_comparisons"]["bootstrap"],
        "diagnostics": config["qc_padding_diagnostics"], "seed_stability": config["seed_stability"],
        "e7_candidate_policy": rules["selection"]["final_frozen_conditions_per_target"],
        "train_plus_validation_refit": rules["selection"]["train_plus_validation_refit"],
        "selection_rules_sha256": rules_hash, "default_e6_config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "default_yaml_sha256": default_hash, "input_prediction_hashes": inputs,
        "code_file_sha256_before_fits": code_hashes, "git_branch": _git("branch", "--show-current"),
        "git_commit": _git("rev-parse", "HEAD"), "e0_gate": gate,
        "test_labels_read": False, "test_predictions_before_lock": False,
    }
    _write_json(REPORTS / "e6_plan.json", plan)

    e1_data = load_e1_records(delivery_root, split_directory)
    data = load_e3_sequences(delivery_root, e1_data)
    if data.test_target_values_parsed != 0 or any(row["split"] == "test" for row in data.records):
        raise ValueError("E6 loader exposed Test data")
    summary = run_e6(
        data, REPORTS, selection_rules=rules, config=config,
        input_hashes={**inputs, "selection_rules.yaml": rules_hash, "default.yaml": default_hash},
    )
    with (REPORTS / "e6_fit_log.csv").open("r", encoding="utf-8", newline="") as source:
        fit_rows = list(csv.DictReader(source))
    with (REPORTS / "e6_diagnostic_metrics.csv").open("r", encoding="utf-8", newline="") as source:
        diagnostic_metrics = list(csv.DictReader(source))
    with (REPORTS / "e6_seed_stability_metrics.csv").open("r", encoding="utf-8", newline="") as source:
        seed_metrics = list(csv.DictReader(source))
    registry_counts = _update_registry(fit_rows, diagnostic_metrics, seed_metrics)
    summary["registry_coverage"] = registry_counts
    summary["runtime_environment"] = {
        "python_version": platform.python_version(),
        "platform": platform.system() + " " + platform.machine(),
    }
    summary["total_fit_attempts"] = registry_counts["attempt_count"]
    _write_json(REPORTS / "e6_summary.json", summary)
    final_code_hashes = {relative: _sha256_file(ROOT / relative) for relative in CODE_HASH_FILES}
    lock = _selection_lock(summary, rules, final_code_hashes, inputs)
    _write_json(REPORTS / "selection_lock.json", lock)
    _update_reports(summary, registry_counts, lock)
    print(json.dumps({
        "stage": "E6", "status": summary["status"], "paired_groups": summary["required_pair_groups"],
        "paired_rows": summary["paired_comparison_rows"], "diagnostic_fits": summary["diagnostic_fit_count"],
        "seed_refits": summary["seed_stability_refits"], "frozen_candidates": summary["e7_frozen_unique_conditions"],
        "registry": registry_counts, "test_targets": 0, "test_predictions": 0, "test_metrics": 0,
        "selection_lock_status": lock["lock_status"], "e7_authorized": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
