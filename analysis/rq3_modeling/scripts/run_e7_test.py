"""Run E7 only after a reviewed E6 selection lock has been supplied."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
REPORTS = ROOT / "reports"
OUTPUTS = ROOT / "outputs"
sys.path.insert(0, str(ROOT / "src"))

from e1_data import load_e1_records
from e1_pipeline import _verify_e0_gate
from e6_pipeline import fixed_candidate_fit_hash
from e7_data import load_test_features_only, sha256_file
from e7_gate import (
    require_cm_branch, reserve_once, resolve_report_artifact, validate_code_hash_file_set,
    validate_code_hash_refresh_b2_chain, validate_frozen_selection_coverage,
    validate_pre_target_abort_resume, validate_pre_target_fit_abort_resume,
    validate_pre_target_dependency_abort_resume, probe_frozen_model_dependencies,
)
from e7_pipeline import run_e7_once


LOCKED_CODE_FILES = (
    "configs/default.yaml", "configs/selection_rules.yaml", "configs/model_registry.yaml",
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _notebook_code_sha256(path: Path) -> str:
    notebook = _json(path)
    cells = [
        {"cell_type": cell.get("cell_type"), "source": "".join(cell.get("source", []))}
        for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"
    ]
    return hashlib.sha256(json.dumps(cells, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def _validate_pre_target_abort_resume(lock: dict, reviewed_lock_sha256: str) -> dict:
    amendment_path = REPORTS / "e7_pre_target_abort_amendment.json"
    if not amendment_path.is_file():
        raise RuntimeError("E7 resume requires the immutable pre-target abort amendment")
    amendment_sha256 = _sha256(amendment_path)
    if lock.get("e7_pre_target_abort_amendment_sha256") != amendment_sha256:
        raise RuntimeError("E7 pre-target abort amendment differs from the refreshed lock")
    amendment = _json(amendment_path)
    original_reservation_path = OUTPUTS / "e7_run_reserved.lock"
    if not original_reservation_path.is_file():
        raise RuntimeError("E7 resume requires the preserved original reservation")
    original_reservation_sha256 = _sha256(original_reservation_path)
    original_reservation = _json(original_reservation_path)
    source_lock_path = resolve_report_artifact(REPORTS, amendment.get("source_reviewed_lock_path", ""))
    if not source_lock_path.is_file():
        raise RuntimeError("E7 source reviewed-lock archive is missing")
    if lock.get("e7_pre_target_abort_source_lock_sha256") != amendment.get("source_reviewed_lock_sha256"):
        raise RuntimeError("E7 refreshed lock does not identify the source reviewed lock")
    source_lock = _json(source_lock_path)
    contract_amendment_path = REPORTS / "e6_b2_context_contract_amendment.json"
    if (not contract_amendment_path.is_file() or
        _sha256(contract_amendment_path) != lock.get("e6_b2_context_contract_amendment_sha256")):
        raise RuntimeError("E7 resume requires the exact locked B2 context-contract amendment")
    contract_amendment = _json(contract_amendment_path)
    contract_source_lock_path = resolve_report_artifact(
        REPORTS, contract_amendment.get("source_selection_lock_path", ""),
    )
    prior_candidates_path = resolve_report_artifact(
        REPORTS, contract_amendment.get("prior_frozen_candidates_path", ""),
    )
    if (not contract_source_lock_path.is_file() or
        _sha256(contract_source_lock_path) != contract_amendment.get("source_selection_lock_file_sha256") or
        not prior_candidates_path.is_file() or
        _sha256(prior_candidates_path) != contract_amendment.get("prior_frozen_candidates_sha256")):
        raise RuntimeError("E7 B2 contract-amendment source artifacts are missing or changed")
    contract_source_lock = _json(contract_source_lock_path)
    prior_candidate_rows = _read_csv(prior_candidates_path)
    current_candidate_rows = _read_csv(REPORTS / "e6_e7_frozen_candidates.csv")
    forbidden_paths = (
        OUTPUTS / "e7_test_access.lock", OUTPUTS / "e7_test_predictions.csv",
        OUTPUTS / "e7_run_retry1_reserved.lock",
        REPORTS / "e7_metrics.csv", REPORTS / "e7_per_class_metrics.csv",
        REPORTS / "e7_confusion_matrices.csv", REPORTS / "e7_paired_comparisons.csv",
        REPORTS / "e7_refit_log.csv", REPORTS / "e7_test_input_audit.csv",
        REPORTS / "e7_summary.json", REPORTS / "e7_run_authorization.json",
    )
    present = [path.name for path in forbidden_paths if path.exists()]
    validate_pre_target_abort_resume(
        amendment, original_reservation, source_lock, lock,
        amendment_sha256=amendment_sha256,
        locked_amendment_sha256=lock.get("e7_pre_target_abort_amendment_sha256", ""),
        reservation_sha256=original_reservation_sha256,
        recorded_reservation_sha256=amendment.get("preserved_original_reservation_sha256", ""),
        forbidden_artifacts=present,
        contract_source_lock=contract_source_lock,
        contract_amendment=contract_amendment,
        prior_candidate_rows=prior_candidate_rows,
        current_candidate_rows=current_candidate_rows,
    )
    if _sha256(source_lock_path) != amendment.get("source_reviewed_lock_file_sha256"):
        raise RuntimeError("E7 source reviewed-lock archive differs from the immutable amendment")
    if source_lock.get("lock_sha256") != reviewed_lock_sha256 and source_lock.get("lock_sha256") != amendment.get("source_reviewed_lock_sha256"):
        raise RuntimeError("E7 source reviewed-lock digest does not match the amendment")
    if reviewed_lock_sha256 != lock.get("lock_sha256"):
        raise RuntimeError("E7 resume lock digest differs from the supplied reviewed digest")
    return amendment


def _validate_pre_target_fit_abort_resume(lock: dict, reviewed_lock_sha256: str) -> dict:
    amendment_path = REPORTS / "e7_pre_target_fit_abort_amendment.json"
    if not amendment_path.is_file():
        raise RuntimeError("E7 fit-abort recovery requires the immutable attempt-2 amendment")
    amendment_sha256 = _sha256(amendment_path)
    if lock.get("e7_pre_target_fit_abort_amendment_sha256") != amendment_sha256:
        raise RuntimeError("E7 fit-abort amendment differs from the refreshed selection lock")
    amendment = _json(amendment_path)

    source_lock_path = resolve_report_artifact(REPORTS, amendment.get("source_selection_lock_path", ""))
    if (not source_lock_path.is_file() or
        _sha256(source_lock_path) != amendment.get("source_selection_lock_file_sha256") or
        lock.get("e7_pre_target_fit_abort_source_lock_path") != amendment.get("source_selection_lock_path") or
        lock.get("e7_pre_target_fit_abort_source_lock_file_sha256") != amendment.get("source_selection_lock_file_sha256")):
        raise RuntimeError("E7 fit-abort source lock archive is missing or changed")
    attempt_lock = _json(source_lock_path)

    original_reservation_path = OUTPUTS / "e7_run_reserved.lock"
    retry1_reservation_path = OUTPUTS / "e7_run_retry1_reserved.lock"
    authorization_path = REPORTS / "e7_run_authorization.json"
    preflight_path = REPORTS / "e7_preflight_tests.json"
    for path in (original_reservation_path, retry1_reservation_path, authorization_path, preflight_path):
        if not path.is_file():
            raise RuntimeError(f"E7 fit-abort recovery evidence is missing: {path.name}")
    original_reservation = _json(original_reservation_path)
    retry1_reservation = _json(retry1_reservation_path)
    authorization = _json(authorization_path)
    preflight_report = _json(preflight_path)
    forbidden_paths = (
        OUTPUTS / "e7_test_access.lock", OUTPUTS / "e7_test_predictions.csv",
        OUTPUTS / "e7_run_retry2_reserved.lock",
        REPORTS / "e7_run_retry2_authorization.json", REPORTS / "e7_test_input_audit.csv",
        REPORTS / "e7_refit_log.csv", REPORTS / "e7_metrics.csv",
        REPORTS / "e7_per_class_metrics.csv", REPORTS / "e7_confusion_matrices.csv",
        REPORTS / "e7_paired_comparisons.csv", REPORTS / "e7_summary.json",
    )
    present = [path.name for path in forbidden_paths if path.exists()]
    try:
        validate_pre_target_fit_abort_resume(
            amendment, lock, attempt_lock, original_reservation, retry1_reservation, authorization,
            amendment_sha256=amendment_sha256,
            locked_amendment_sha256=lock.get("e7_pre_target_fit_abort_amendment_sha256", ""),
            source_lock_file_sha256=_sha256(source_lock_path),
            recorded_source_lock_file_sha256=amendment.get("source_selection_lock_file_sha256", ""),
            original_reservation_sha256=_sha256(original_reservation_path),
            recorded_original_reservation_sha256=amendment.get("original_reservation_sha256", ""),
            retry1_reservation_sha256=_sha256(retry1_reservation_path),
            recorded_retry1_reservation_sha256=amendment.get("retry1_reservation_sha256", ""),
            authorization_sha256=_sha256(authorization_path),
            recorded_authorization_sha256=amendment.get("authorization_sha256", ""),
            preflight_report_sha256=_sha256(preflight_path),
            recorded_preflight_report_sha256=amendment.get("preflight_report_sha256", ""),
            preflight_report=preflight_report,
            forbidden_artifacts=present,
        )
    except ValueError as exc:
        raise RuntimeError(f"E7 fit-abort recovery evidence is inconsistent: {exc}") from exc
    if reviewed_lock_sha256 != lock.get("lock_sha256"):
        raise RuntimeError("E7 fit-abort recovery lock digest differs from the supplied reviewed digest")
    return amendment


def _validate_pre_target_dependency_abort_resume(lock: dict, reviewed_lock_sha256: str) -> dict:
    amendment_path = REPORTS / "e7_pre_target_dependency_abort_amendment.json"
    if not amendment_path.is_file():
        raise RuntimeError("E7 dependency-abort recovery requires the immutable attempt-3 amendment")
    amendment_sha256 = _sha256(amendment_path)
    if lock.get("e7_pre_target_dependency_abort_amendment_sha256") != amendment_sha256:
        raise RuntimeError("E7 dependency-abort amendment differs from the refreshed selection lock")
    amendment = _json(amendment_path)
    source_lock_path = resolve_report_artifact(REPORTS, amendment.get("source_selection_lock_path", ""))
    if (not source_lock_path.is_file() or
        _sha256(source_lock_path) != amendment.get("source_selection_lock_file_sha256") or
        lock.get("e7_pre_target_dependency_abort_source_lock_path") != amendment.get("source_selection_lock_path") or
        lock.get("e7_pre_target_dependency_abort_source_lock_file_sha256") != amendment.get("source_selection_lock_file_sha256")):
        raise RuntimeError("E7 dependency-abort source lock archive is missing or changed")
    attempt_lock = _json(source_lock_path)
    original_path = OUTPUTS / "e7_run_reserved.lock"
    retry1_path = OUTPUTS / "e7_run_retry1_reserved.lock"
    retry2_path = OUTPUTS / "e7_run_retry2_reserved.lock"
    auth1_path = REPORTS / "e7_run_authorization.json"
    auth2_path = REPORTS / "e7_run_retry2_authorization.json"
    preflight_path = REPORTS / "e7_preflight_tests.json"
    for path in (original_path, retry1_path, retry2_path, auth1_path, auth2_path, preflight_path):
        if not path.is_file():
            raise RuntimeError(f"E7 dependency-abort recovery evidence is missing: {path.name}")
    original, retry1, retry2 = (_json(path) for path in (original_path, retry1_path, retry2_path))
    auth1, auth2 = _json(auth1_path), _json(auth2_path)
    preflight = _json(preflight_path)
    forbidden_paths = (
        OUTPUTS / "e7_run_retry3_reserved.lock", OUTPUTS / "e7_test_access.lock",
        OUTPUTS / "e7_test_predictions.csv", REPORTS / "e7_run_retry3_authorization.json",
        REPORTS / "e7_test_input_audit.csv", REPORTS / "e7_refit_log.csv",
        REPORTS / "e7_metrics.csv", REPORTS / "e7_per_class_metrics.csv",
        REPORTS / "e7_confusion_matrices.csv", REPORTS / "e7_paired_comparisons.csv",
        REPORTS / "e7_summary.json",
    )
    present = [path.name for path in forbidden_paths if path.exists()]
    try:
        validate_pre_target_dependency_abort_resume(
            amendment, lock, attempt_lock, original, retry1, retry2, auth1, auth2,
            amendment_sha256=amendment_sha256,
            locked_amendment_sha256=lock.get("e7_pre_target_dependency_abort_amendment_sha256", ""),
            source_lock_file_sha256=_sha256(source_lock_path),
            recorded_source_lock_file_sha256=amendment.get("source_selection_lock_file_sha256", ""),
            original_reservation_sha256=_sha256(original_path),
            recorded_original_reservation_sha256=amendment.get("original_reservation_sha256", ""),
            retry1_reservation_sha256=_sha256(retry1_path),
            recorded_retry1_reservation_sha256=amendment.get("retry1_reservation_sha256", ""),
            retry2_reservation_sha256=_sha256(retry2_path),
            recorded_retry2_reservation_sha256=amendment.get("retry2_reservation_sha256", ""),
            authorization1_sha256=_sha256(auth1_path),
            recorded_authorization1_sha256=amendment.get("authorization1_sha256", ""),
            authorization2_sha256=_sha256(auth2_path),
            recorded_authorization2_sha256=amendment.get("authorization2_sha256", ""),
            preflight_report_sha256=_sha256(preflight_path),
            recorded_preflight_report_sha256=amendment.get("preflight_report_sha256", ""),
            preflight_report=preflight,
            forbidden_artifacts=present,
        )
    except ValueError as exc:
        raise RuntimeError(f"E7 dependency-abort recovery evidence is inconsistent: {exc}") from exc
    if reviewed_lock_sha256 != lock.get("lock_sha256"):
        raise RuntimeError("E7 dependency-abort recovery lock digest differs from the supplied reviewed digest")
    return amendment


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _verify_reviewed_lock(lock_path: Path, supplied_digest: str) -> dict:
    lock = _json(lock_path)
    try:
        validate_code_hash_file_set(lock.get("code_file_sha256", {}), LOCKED_CODE_FILES)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    stated = lock.get("lock_sha256", "")
    payload = dict(lock)
    payload["lock_sha256"] = ""
    actual = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if not stated or actual != stated or supplied_digest != stated:
        raise RuntimeError("E7 requires the exact E6 selection-lock digest independently reviewed by the caller")
    if lock.get("lock_status") != "FROZEN_PENDING_INDEPENDENT_REVIEW" or lock.get("e7_authorized") is not False:
        raise RuntimeError("E7 lock is not in the immutable reviewed-pending state")
    try:
        require_cm_branch(lock.get("git_branch", ""))
        require_cm_branch(_git("branch", "--show-current"))
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    frozen_path = REPORTS / "e6_e7_frozen_candidates.csv"
    if lock.get("frozen_candidates_sha256") != _sha256(frozen_path):
        raise RuntimeError("E7 frozen candidate table changed after the selection lock")
    with frozen_path.open("r", encoding="utf-8", newline="") as source:
        frozen = list(csv.DictReader(source))
    if lock.get("frozen_conditions") != frozen:
        raise RuntimeError("E7 lock candidate rows differ from the reviewed frozen CSV")
    try:
        validate_frozen_selection_coverage(
            frozen, lock.get("candidate_track_winners", []), lock.get("matched_pair_winners", []),
            targets=("zone_id", "outside"),
        )
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    for row in frozen:
        try:
            expected_fit_hash = fixed_candidate_fit_hash(
                row["stage"], row["model_id"], row["input_code"], row["target"],
            )
        except (KeyError, ValueError) as exc:
            raise RuntimeError(f"E7 frozen candidate has no supported fixed-fit contract: {row}") from exc
        if row.get("fit_config_hash") != expected_fit_hash:
            raise RuntimeError(f"E7 frozen candidate fit hash differs from the fixed contract: {row}")
    amendment_path = REPORTS / "e6_freeze_amendment.json"
    if lock.get("freeze_amendment_sha256") != _sha256(amendment_path):
        raise RuntimeError("E7 freeze-amendment evidence changed after the selection lock")
    amendment = _json(amendment_path)
    prior_frozen_path = resolve_report_artifact(REPORTS, amendment.get("prior_frozen_candidates_path", ""))
    if (not prior_frozen_path.is_file() or
        amendment.get("prior_frozen_candidates_sha256") != _sha256(prior_frozen_path) or
        amendment.get("archived_frozen_candidates_sha256") != _sha256(prior_frozen_path)):
        raise RuntimeError("E7 archived pre-amendment candidate evidence is missing or changed")
    code_refresh_digest = lock.get("code_hash_refresh_amendment_sha256")
    if code_refresh_digest:
        code_refresh_path = REPORTS / "e6_lock_hash_amendment.json"
        if _sha256(code_refresh_path) != code_refresh_digest:
            raise RuntimeError("E6 locked-code hash amendment changed after the lock")
        code_refresh = _json(code_refresh_path)
        prior_lock_path = resolve_report_artifact(REPORTS, code_refresh.get("prior_lock_path", ""))
        if (not prior_lock_path.is_file() or
            _sha256(prior_lock_path) != code_refresh.get("prior_lock_file_sha256") or
            code_refresh.get("prior_lock_payload_sha256") != lock.get("prior_lock_payload_sha256_before_code_hash_refresh") or
            code_refresh.get("candidate_rows_or_fit_config_hashes_changed") is not False or
            code_refresh.get("validation_scores_or_metrics_changed") is not False or
            code_refresh.get("test_labels_predictions_metrics_accessed") is not False):
            raise RuntimeError("E6 locked-code hash refresh amendment is incomplete or inconsistent")
        prior_code_path_value = code_refresh.get("prior_code_hash_refresh_amendment_path")
        prior_code_digest = code_refresh.get("prior_code_hash_refresh_amendment_sha256")
        if bool(prior_code_path_value) != bool(prior_code_digest):
            raise RuntimeError("E6 prior code-hash amendment link is incomplete")
        if prior_code_path_value:
            prior_code_path = resolve_report_artifact(REPORTS, prior_code_path_value)
            if not prior_code_path.is_file() or _sha256(prior_code_path) != prior_code_digest:
                raise RuntimeError("E6 prior code-hash amendment archive is missing or changed")
        prior_lock = _json(prior_lock_path)
        if prior_lock.get("lock_sha256") != code_refresh.get("prior_lock_payload_sha256"):
            raise RuntimeError("E6 archived pre-refresh lock digest does not match its amendment")
        if prior_lock.get("frozen_candidates_sha256") != code_refresh.get("frozen_candidates_sha256"):
            raise RuntimeError("E6 archived pre-refresh lock and code-hash amendment disagree on candidate identity")

        # A B2 context-contract amendment may have corrected only its two fixed
        # fit hashes after the original code-hash snapshot. Verify that exact
        # chain from the archived candidate rows before accepting either the
        # old refresh digest or a later metadata refresh that supersedes it.
        b2_digest = lock.get("e6_b2_context_contract_amendment_sha256")
        b2_path = REPORTS / "e6_b2_context_contract_amendment.json"
        if not b2_digest or _sha256(b2_path) != b2_digest:
            raise RuntimeError("E6 code-hash refresh requires the lock-bound B2 context amendment")
        b2_amendment = _json(b2_path)
        refresh_for_chain = code_refresh
        superseded_path_value = code_refresh.get("superseded_code_hash_refresh_amendment_path")
        if superseded_path_value:
            if code_refresh.get("frozen_candidates_sha256") != lock.get("frozen_candidates_sha256"):
                raise RuntimeError("E6 refreshed code-hash amendment has the wrong current candidate digest")
            superseded_path = resolve_report_artifact(REPORTS, superseded_path_value)
            superseded_digest = code_refresh.get("superseded_code_hash_refresh_amendment_sha256")
            if not superseded_path.is_file() or _sha256(superseded_path) != superseded_digest:
                raise RuntimeError("E6 superseded code-hash refresh evidence is missing or changed")
            refresh_for_chain = _json(superseded_path)
            if code_refresh.get("b2_context_contract_amendment_sha256") != b2_digest:
                raise RuntimeError("E6 refreshed code-hash amendment is not bound to the B2 correction")
        if refresh_for_chain.get("frozen_candidates_sha256") != lock.get("frozen_candidates_sha256"):
            abort_path = REPORTS / "e7_pre_target_abort_amendment.json"
            if not abort_path.is_file() or _sha256(abort_path) != lock.get("e7_pre_target_abort_amendment_sha256"):
                raise RuntimeError("E6 candidate digest chain requires the immutable pre-target amendment")
            abort_amendment = _json(abort_path)
            original_lock_path = resolve_report_artifact(REPORTS, abort_amendment.get("source_reviewed_lock_path", ""))
            contract_source_path = resolve_report_artifact(REPORTS, b2_amendment.get("source_selection_lock_path", ""))
            prior_candidates_path = resolve_report_artifact(REPORTS, b2_amendment.get("prior_frozen_candidates_path", ""))
            for path, expected in (
                (original_lock_path, abort_amendment.get("source_reviewed_lock_file_sha256")),
                (contract_source_path, b2_amendment.get("source_selection_lock_file_sha256")),
                (prior_candidates_path, b2_amendment.get("prior_frozen_candidates_sha256")),
            ):
                if not path.is_file() or _sha256(path) != expected:
                    raise RuntimeError("E6 B2 amendment chain contains missing or changed source evidence")
            original_lock = _json(original_lock_path)
            contract_source_lock = _json(contract_source_path)
            if (original_lock.get("lock_sha256") != abort_amendment.get("source_reviewed_lock_sha256") or
                contract_source_lock.get("lock_sha256") != b2_amendment.get("source_lock_sha256")):
                raise RuntimeError("E6 B2 amendment source lock payload digest mismatch")
            with prior_candidates_path.open("r", encoding="utf-8-sig", newline="") as source:
                prior_candidate_rows = list(csv.DictReader(source))
            try:
                validate_code_hash_refresh_b2_chain(
                    refresh_for_chain, lock, original_lock, contract_source_lock,
                    prior_candidate_rows, frozen, b2_amendment,
                )
            except ValueError as exc:
                raise RuntimeError(f"E6 B2 candidate hash amendment chain is invalid: {exc}") from exc
        elif refresh_for_chain.get("frozen_candidates_sha256") != lock.get("frozen_candidates_sha256"):
            raise RuntimeError("E6 code-hash refresh candidate digest differs from the current lock")
    e6_notebook_path = ROOT / "notebooks/06_exploratory_selection.ipynb"
    if lock.get("e6_selection_notebook_code_sha256") != _notebook_code_sha256(e6_notebook_path):
        raise RuntimeError("E6 selection notebook code changed after the selection lock")
    notebook_path = ROOT / "notebooks/07_final_test.ipynb"
    if lock.get("e7_test_notebook_code_sha256") != _notebook_code_sha256(notebook_path):
        raise RuntimeError("E7 final-test notebook code changed after the selection lock")
    for relative, expected in lock.get("code_file_sha256", {}).items():
        path = ROOT / relative
        if not path.is_file() or _sha256(path) != expected:
            raise RuntimeError(f"E7 locked code changed after independent review: {relative}")
    for relative, expected in lock.get("validation_input_sha256", {}).items():
        path = ROOT / relative
        if not path.is_file() or _sha256(path) != expected:
            raise RuntimeError(f"E7 Validation input changed after the lock: {relative}")
    amendment_digest = lock.get("e7_pre_target_abort_amendment_sha256")
    if amendment_digest:
        amendment_path = REPORTS / "e7_pre_target_abort_amendment.json"
        if _sha256(amendment_path) != amendment_digest:
            raise RuntimeError("E7 pre-target abort amendment changed after the refreshed lock")
        amendment = _json(amendment_path)
        if lock.get("e7_pre_target_abort_source_lock_sha256") != amendment.get("source_reviewed_lock_sha256"):
            raise RuntimeError("E7 refreshed lock does not match its source reviewed lock")
        source_lock_path = resolve_report_artifact(REPORTS, amendment.get("source_reviewed_lock_path", ""))
        if not source_lock_path.is_file() or _sha256(source_lock_path) != amendment.get("source_reviewed_lock_file_sha256"):
            raise RuntimeError("E7 pre-target abort source lock archive is missing or changed")
        if _json(source_lock_path).get("lock_sha256") != amendment.get("source_reviewed_lock_sha256"):
            raise RuntimeError("E7 archived source lock digest differs from its pre-target amendment")
    b2_amendment_digest = lock.get("e6_b2_context_contract_amendment_sha256")
    if not b2_amendment_digest or _sha256(REPORTS / "e6_b2_context_contract_amendment.json") != b2_amendment_digest:
        raise RuntimeError("E7 requires the lock-bound B2 context-contract amendment")
    fit_abort_digest = lock.get("e7_pre_target_fit_abort_amendment_sha256")
    fit_abort_path = REPORTS / "e7_pre_target_fit_abort_amendment.json"
    if not fit_abort_digest or not fit_abort_path.is_file() or _sha256(fit_abort_path) != fit_abort_digest:
        raise RuntimeError("E7 requires the lock-bound pre-target fit-abort amendment")
    dependency_abort_digest = lock.get("e7_pre_target_dependency_abort_amendment_sha256")
    dependency_abort_path = REPORTS / "e7_pre_target_dependency_abort_amendment.json"
    if (not dependency_abort_digest or not dependency_abort_path.is_file() or
        _sha256(dependency_abort_path) != dependency_abort_digest):
        raise RuntimeError("E7 requires the lock-bound pre-target dependency-abort amendment")
    return lock


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery-root", required=True)
    parser.add_argument("--split-directory", required=True)
    parser.add_argument("--reviewed-lock-sha256", required=True)
    parser.add_argument("--reviewer-note", required=True,
                        help="short identifier/note supplied after independent E6 lock review")
    parser.add_argument("--dry-run", action="store_true", help="verify E7 gate and hashes without opening Test features")
    parser.add_argument("--resume-pre-target-abort", action="store_true",
                        help="resume only after validating the immutable reviewed pre-target abort amendment")
    parser.add_argument("--resume-pre-target-fit-abort", action="store_true",
                        help="request the single amendment-bound follow-up after the recorded attempt-2 fit abort")
    parser.add_argument("--resume-pre-target-dependency-abort", action="store_true",
                        help="request the single amendment-bound follow-up after the recorded attempt-3 dependency abort")
    parser.add_argument("--python", default=sys.executable, help="interpreter used for required full project test preflight")
    args = parser.parse_args()
    if not args.reviewer_note.strip():
        raise ValueError("E7 requires a non-empty independent-review note")
    recovery_flags = (args.resume_pre_target_abort, args.resume_pre_target_fit_abort,
                      args.resume_pre_target_dependency_abort)
    if sum(bool(flag) for flag in recovery_flags) > 1:
        raise ValueError("choose only one pre-target recovery amendment")
    lock = _verify_reviewed_lock(REPORTS / "selection_lock.json", args.reviewed_lock_sha256)
    if _json(REPORTS / "e6_summary.json").get("status") != "PASSED":
        raise RuntimeError("E7 requires a passed E6 Validation summary")
    original_reservation_path = OUTPUTS / "e7_run_reserved.lock"
    retry1_reservation_path = OUTPUTS / "e7_run_retry1_reserved.lock"
    retry2_reservation_path = OUTPUTS / "e7_run_retry2_reserved.lock"
    retry3_reservation_path = OUTPUTS / "e7_run_retry3_reserved.lock"
    resume_any_pre_target = any(recovery_flags)
    if original_reservation_path.exists() and not resume_any_pre_target:
        raise RuntimeError("E7 has a preserved fail-closed reservation; --resume-pre-target-abort and its exact amendment are required")
    if resume_any_pre_target and not original_reservation_path.exists():
        raise RuntimeError("--resume-pre-target-abort requires the preserved original reservation")
    if args.resume_pre_target_abort and retry1_reservation_path.exists():
        raise RuntimeError("the single amended E7 retry has already been reserved; refusing another attempt")
    if args.resume_pre_target_fit_abort and not retry1_reservation_path.exists():
        raise RuntimeError("fit-abort recovery requires the preserved attempt-2 reservation")
    if args.resume_pre_target_fit_abort and retry2_reservation_path.exists():
        raise RuntimeError("the single fit-abort follow-up has already been reserved; refusing another attempt")
    if args.resume_pre_target_dependency_abort and not retry2_reservation_path.exists():
        raise RuntimeError("dependency-abort recovery requires the preserved attempt-3 reservation")
    if args.resume_pre_target_dependency_abort and retry3_reservation_path.exists():
        raise RuntimeError("the single dependency-abort follow-up has already been reserved; refusing another attempt")
    if not resume_any_pre_target and (retry1_reservation_path.exists() or retry2_reservation_path.exists() or retry3_reservation_path.exists()):
        raise RuntimeError("a prior E7 retry reservation exists; repeated Test evaluation is prohibited")
    if (OUTPUTS / "e7_test_access.lock").exists() or (OUTPUTS / "e7_test_predictions.csv").exists() or (REPORTS / "e7_metrics.csv").exists():
        raise RuntimeError("E7 has already begun or produced results; repeated Test evaluation is prohibited")
    resume_amendment = None
    fit_abort_amendment = None
    dependency_abort_amendment = None
    if args.resume_pre_target_abort:
        resume_amendment = _validate_pre_target_abort_resume(lock, args.reviewed_lock_sha256)
    if args.resume_pre_target_fit_abort:
        fit_abort_amendment = _validate_pre_target_fit_abort_resume(lock, args.reviewed_lock_sha256)
    if args.resume_pre_target_dependency_abort:
        dependency_abort_amendment = _validate_pre_target_dependency_abort_resume(lock, args.reviewed_lock_sha256)
    frozen = []
    with (REPORTS / "e6_e7_frozen_candidates.csv").open("r", encoding="utf-8", newline="") as stream:
        frozen = list(csv.DictReader(stream))
    # The lock's rows are checked byte-for-byte against the frozen CSV above.
    # Probe from those reviewed model IDs so an unrelated installed package set
    # cannot satisfy the E7 gate while a selected model family is unavailable.
    frozen_locked = lock.get("frozen_conditions", [])
    dependency_probe = None
    if args.dry_run:
        dependency_probe = probe_frozen_model_dependencies(frozen_locked)
    gate = _verify_e0_gate(Path(args.delivery_root), Path(args.split_directory), ROOT)
    audit = _json(REPORTS / "data_audit.json")
    expected_test_manifest = audit["split_evidence"]["split_hashes"]["test_manifest_v1.csv"]
    if _sha256(Path(args.split_directory) / "test_manifest_v1.csv") != expected_test_manifest:
        raise RuntimeError("E7 Test membership manifest differs from the E0 audited identity")
    if _sha256(Path(args.delivery_root) / "data/labels/labels_context.csv") != audit["files"]["labels_context"]["sha256"]:
        raise RuntimeError("E7 labels/context source differs from the E0 audited identity")
    if args.dry_run:
        print(json.dumps({"e7_gate": "PASSED_DRY_RUN", "lock_sha256": lock["lock_sha256"],
                          "test_features_opened": False, "test_targets_read": False,
                          "test_predictions": 0, "e0_gate_status": gate["audit_status"],
                          "pre_target_abort_resume_validated": resume_amendment is not None,
                          "pre_target_fit_abort_resume_validated": fit_abort_amendment is not None,
                          "pre_target_dependency_abort_resume_validated": dependency_abort_amendment is not None,
                          "model_dependency_probe": dependency_probe,
                          "retry_reservation_created": False}, indent=2))
        return

    preflight_command = [
        args.python, "-m", "pytest", str(ROOT / "tests"), "-q",
    ]
    result = subprocess.run(preflight_command, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    preflight = {
        "command": "python -m pytest analysis/rq3_modeling/tests -q",
        "return_code": result.returncode,
        "passed": result.returncode == 0,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "test_targets_opened": False,
    }
    (REPORTS / "e7_preflight_tests.json").write_text(json.dumps(preflight, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError("E7 blocked: the required full project test preflight did not pass")
    if _git("branch", "--show-current") != "cm":
        raise RuntimeError("E7 branch changed during preflight")

    # Import every frozen model-family dependency before the retry marker and
    # before any Test feature loader can read the delivery payload.
    dependency_probe = probe_frozen_model_dependencies(frozen_locked)

    if dependency_abort_amendment is not None:
        reserve_once(retry3_reservation_path, {
            "stage": "E7", "attempt": 4,
            "reviewed_selection_lock_sha256": lock["lock_sha256"],
            "source_attempt_lock_sha256": dependency_abort_amendment["attempt_lock_sha256"],
            "original_reservation_sha256": dependency_abort_amendment["original_reservation_sha256"],
            "retry1_reservation_sha256": dependency_abort_amendment["retry1_reservation_sha256"],
            "retry2_reservation_sha256": dependency_abort_amendment["retry2_reservation_sha256"],
            "dependency_abort_amendment_sha256": lock["e7_pre_target_dependency_abort_amendment_sha256"],
            "model_dependency_probe_sha256": dependency_probe["probe_sha256"],
            "preserved_authorization2_sha256": dependency_abort_amendment["authorization2_sha256"],
            "reviewer_note": args.reviewer_note.strip(),
            "reservation_status": "RESERVED_SINGLE_DEPENDENCY_ABORT_FOLLOWUP",
            "test_features_or_targets_opened": False,
        })
    elif fit_abort_amendment is not None:
        reserve_once(retry2_reservation_path, {
            "stage": "E7", "attempt": 3,
            "reviewed_selection_lock_sha256": lock["lock_sha256"],
            "source_attempt_lock_sha256": fit_abort_amendment["attempt_lock_sha256"],
            "original_reservation_sha256": fit_abort_amendment["original_reservation_sha256"],
            "retry1_reservation_sha256": fit_abort_amendment["retry1_reservation_sha256"],
            "fit_abort_amendment_sha256": lock["e7_pre_target_fit_abort_amendment_sha256"],
            "preserved_authorization_sha256": fit_abort_amendment["authorization_sha256"],
            "reviewer_note": args.reviewer_note.strip(),
            "reservation_status": "RESERVED_SINGLE_FIT_ABORT_FOLLOWUP",
            "test_features_or_targets_opened": False,
        })
    elif resume_amendment is not None:
        reserve_once(retry1_reservation_path, {
            "stage": "E7", "attempt": 2,
            "reviewed_selection_lock_sha256": lock["lock_sha256"],
            "source_reviewed_lock_sha256": resume_amendment["source_reviewed_lock_sha256"],
            "original_reservation_sha256": resume_amendment["preserved_original_reservation_sha256"],
            "pre_target_abort_amendment_sha256": lock["e7_pre_target_abort_amendment_sha256"],
            "reviewer_note": args.reviewer_note.strip(),
            "reservation_status": "RESERVED_SINGLE_AMENDED_RETRY",
            "test_features_or_targets_opened": False,
        })
    else:
        try:
            reserve_once(original_reservation_path, {
                "stage": "E7", "reviewed_selection_lock_sha256": lock["lock_sha256"],
                "reviewer_note": args.reviewer_note.strip(), "reservation_status": "RESERVED_FAIL_CLOSED",
                "test_features_or_targets_opened": False,
            })
        except FileExistsError as exc:
            raise RuntimeError("E7 has already been reserved; repeated Test evaluation is prohibited") from exc

    authorization_path = (
        REPORTS / "e7_run_retry3_authorization.json" if dependency_abort_amendment is not None else
        REPORTS / "e7_run_retry2_authorization.json" if fit_abort_amendment is not None else
        REPORTS / "e7_run_authorization.json"
    )
    if authorization_path.exists():
        raise RuntimeError("E7 attempt authorization artifact already exists; refusing to overwrite it")
    authorization_path.write_text(json.dumps({
        "stage": "E7", "reviewed_lock_sha256": lock["lock_sha256"],
        "reviewer_note": args.reviewer_note.strip(), "test_targets_read": False,
        "test_predictions_before_target_access": 0,
        "attempt": 4 if dependency_abort_amendment is not None else (3 if fit_abort_amendment is not None else (2 if resume_amendment is not None else 1)),
        "dependency_probe_sha256": dependency_probe["probe_sha256"],
        "dependency_abort_amendment_sha256": lock.get("e7_pre_target_dependency_abort_amendment_sha256") if dependency_abort_amendment is not None else None,
        "fit_abort_amendment_sha256": lock.get("e7_pre_target_fit_abort_amendment_sha256") if fit_abort_amendment is not None else None,
    }, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    e1_train_validation = load_e1_records(Path(args.delivery_root), Path(args.split_directory))
    e1_all, test_input_audit = load_test_features_only(
        Path(args.delivery_root), Path(args.split_directory), e1_train_validation,
    )
    config = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))["e7"]
    summary = run_e7_once(
        delivery_root=Path(args.delivery_root), split_directory=Path(args.split_directory),
        reports=REPORTS, output_directory=OUTPUTS,
        e1_train_validation=e1_train_validation, e1_all=e1_all, e7_input_audit=test_input_audit,
        frozen_candidates=frozen, matched_pair_winners=lock["matched_pair_winners"],
        test_access_marker=OUTPUTS / "e7_test_access.lock",
        bootstrap_replicates=int(config["game_cluster_bootstrap"]["replicates"]),
        bootstrap_seed=int(config["game_cluster_bootstrap"]["seed"]),
    )
    summary["reviewed_selection_lock_sha256"] = lock["lock_sha256"]
    summary["independent_review_note"] = args.reviewer_note.strip()
    summary["e0_gate_status"] = gate["audit_status"]
    (REPORTS / "e7_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
