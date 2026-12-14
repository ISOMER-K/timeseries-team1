"""Atomic one-time reservation for the frozen E7 Test evaluation."""

from __future__ import annotations

import json
import hashlib
import importlib
import os
from pathlib import Path
from typing import Mapping


def reserve_once(path: Path, payload: Mapping) -> None:
    """Atomically create a durable exclusive marker; existing reservations fail closed."""
    marker = Path(path)
    marker.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(marker, flags, 0o600)
    try:
        content = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        # Keep a failed reservation marker. It prevents an accidental second
        # Test attempt and requires explicit review/amendment to recover.
        raise


def validate_code_hash_file_set(actual_paths, required_paths) -> None:
    actual, required = set(actual_paths), set(required_paths)
    if actual != required:
        missing, extra = sorted(required - actual), sorted(actual - required)
        raise ValueError(f"E7 lock code hash list differs from required set; missing={missing}, extra={extra}")


def validate_frozen_selection_coverage(frozen_rows, track_winners, matched_pair_winners, targets) -> None:
    """Require baselines, every recorded track winner, and both members of each selected pair."""
    conditions = {}
    for row in frozen_rows:
        condition = tuple(str(row.get(key, "")) for key in ("stage", "model_id", "input_code", "target"))
        if not all(condition) or condition in conditions:
            raise ValueError("E7 frozen candidates require unique complete model conditions")
        if row.get("stage") not in {"E1", "E2", "E3", "E4", "E5"}:
            raise ValueError("E7 frozen candidates contain an unsupported stage")
        if not row.get("fit_config_hash"):
            raise ValueError("E7 every frozen candidate requires a deterministic fit_config_hash")
        conditions[condition] = row

    required = set()
    for target in targets:
        required.update({
            ("E1", "B1", "NONE", str(target)),
            ("E1", "B2", "C", str(target)),
        })
    for row in track_winners:
        required.add(tuple(str(row.get(key, "")) for key in ("stage", "model_id", "input_code", "target")))
    for pair in matched_pair_winners:
        stage, model, target = (str(pair.get(key, "")) for key in ("stage", "model_id", "target"))
        for input_key in ("left_input", "right_input"):
            required.add((stage, model, str(pair.get(input_key, "")), target))
    missing = sorted(required - set(conditions))
    if missing:
        raise ValueError(f"E7 frozen selection omits required baselines, track winners, or pair members: {missing}")
    for row in track_winners:
        key = tuple(str(row.get(field, "")) for field in ("stage", "model_id", "input_code", "target"))
        if row.get("fit_config_hash") != conditions[key].get("fit_config_hash"):
            raise ValueError(f"E7 track winner fit hash differs from its frozen condition: {key}")


def require_cm_branch(branch: str) -> None:
    if branch != "cm":
        raise ValueError("E7 must run on the required local cm branch")


def resolve_report_artifact(reports_directory: Path, recorded_path: str) -> Path:
    """Resolve lock paths stored as either reports-relative or report-local names."""
    relative = Path(recorded_path)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("report artifact path must be relative and remain inside reports")
    parts = relative.parts[1:] if relative.parts[0] == "reports" else relative.parts
    if not parts:
        raise ValueError("report artifact path must name a file relative to reports")
    return Path(reports_directory).joinpath(*parts)


def validate_pre_target_abort_resume(
    amendment, original_reservation, source_lock, current_lock, *,
    amendment_sha256, locked_amendment_sha256,
    reservation_sha256, recorded_reservation_sha256, forbidden_artifacts,
    contract_source_lock=None, contract_amendment=None,
    prior_candidate_rows=None, current_candidate_rows=None,
) -> None:
    """Allow one retry only for the exact, reviewed pre-target schema abort."""
    if not locked_amendment_sha256 or amendment_sha256 != locked_amendment_sha256:
        raise ValueError("pre-target abort amendment does not match the refreshed E6 lock")
    if reservation_sha256 != recorded_reservation_sha256:
        raise ValueError("preserved original E7 reservation hash differs from its amendment")
    if (amendment.get("amendment_kind") != "E7_PRETARGET_SCHEMA_ABORT" or
        amendment.get("attempt") != 1 or amendment.get("failure_stage") != "load_test_features_only.header_validation" or
        amendment.get("test_labels_data_rows_iterated") != 0 or amendment.get("labels_header_checked") is not True):
        raise ValueError("resume requires the recorded attempt-1 header-only E7 abort")
    source_digest = amendment.get("source_reviewed_lock_sha256")
    if (original_reservation.get("reservation_status") != "RESERVED_FAIL_CLOSED" or
        original_reservation.get("reviewed_selection_lock_sha256") != source_digest or
        source_lock.get("lock_sha256") != source_digest or
        current_lock.get("e7_pre_target_abort_source_lock_sha256") != source_digest):
        raise ValueError("pre-target abort amendment does not match the original reviewed lock and reservation")
    selection_fields = ("candidate_track_winners", "matched_pair_winners", "validation_input_sha256",
                        "selection_rules_sha256", "default_config_sha256")
    for field in selection_fields:
        if current_lock.get(field) != source_lock.get(field):
            raise ValueError(f"refreshed E7 lock changed frozen selection evidence: {field}")
    if (current_lock.get("frozen_candidates_sha256") != source_lock.get("frozen_candidates_sha256") or
        current_lock.get("frozen_conditions") != source_lock.get("frozen_conditions")):
        if contract_source_lock is None or contract_amendment is None or prior_candidate_rows is None or current_candidate_rows is None:
            raise ValueError("changed frozen rows require the locked B2 context-contract amendment")
        validate_b2_context_contract_amendment(
            source_lock, contract_source_lock, current_lock,
            prior_candidate_rows, current_candidate_rows, contract_amendment,
        )
    if original_reservation.get("test_features_or_targets_opened") is not False:
        raise ValueError("original reservation does not record the pre-feature-access state")
    counts = amendment.get("counts", {})
    required_counts = {
        "attempts", "test_labels_data_rows_iterated", "test_context_rows_loaded", "test_context_cells_parsed",
        "test_target_cells_parsed", "test_target_values_parsed", "test_event_rows_loaded", "pose_arrays_opened",
        "candidate_fits", "candidate_predictions", "pair_predictions", "candidate_metrics", "pair_metrics",
    }
    if set(counts) != required_counts or any(value != 0 for key, value in counts.items() if key != "attempts"):
        raise ValueError("pre-target abort amendment must record explicit zero data/model outputs")
    if counts.get("attempts") != 1:
        raise ValueError("pre-target abort amendment must account for exactly one attempt")
    if any(amendment.get(key) is not False for key in (
        "target_columns_accessed", "target_access_marker_created", "test_access_marker_exists",
        "test_prediction_file_exists", "metrics_file_exists", "authorization_file_exists", "summary_file_exists",
    )):
        raise ValueError("pre-target abort amendment must record absent Test output/access artifacts")
    if forbidden_artifacts:
        raise ValueError(f"cannot resume after E7 output/access artifacts exist: {sorted(forbidden_artifacts)}")


def validate_pre_target_fit_abort_resume(
    amendment, current_lock, attempt_lock, original_reservation, retry_reservation, authorization, *,
    amendment_sha256, locked_amendment_sha256,
    source_lock_file_sha256, recorded_source_lock_file_sha256,
    original_reservation_sha256, recorded_original_reservation_sha256,
    retry1_reservation_sha256, recorded_retry1_reservation_sha256,
    authorization_sha256, recorded_authorization_sha256,
    preflight_report_sha256, recorded_preflight_report_sha256,
    preflight_report, forbidden_artifacts,
) -> None:
    """Allow one reviewed retry after the exact pre-target E4 fit-contract abort."""
    if amendment.get("amendment_kind") != "E7_PRETARGET_FIT_CONTRACT_ABORT" or amendment.get("attempt") != 2:
        raise ValueError("fit-abort recovery requires the immutable attempt-2 amendment")
    if (not locked_amendment_sha256 or amendment_sha256 != locked_amendment_sha256 or
        current_lock.get("e7_pre_target_fit_abort_amendment_sha256") != amendment_sha256):
        raise ValueError("fit-abort amendment does not match the current E6 lock")
    if (amendment.get("attempt_lock_sha256") != attempt_lock.get("lock_sha256") or
        amendment.get("source_selection_lock_sha256") != attempt_lock.get("lock_sha256") or
        amendment.get("source_selection_lock_file_sha256") != source_lock_file_sha256 or
        source_lock_file_sha256 != recorded_source_lock_file_sha256 or
        current_lock.get("e7_pre_target_fit_abort_source_lock_sha256") != attempt_lock.get("lock_sha256") or
        current_lock.get("e7_pre_target_fit_abort_source_lock_file_sha256") != source_lock_file_sha256 or
        current_lock.get("e7_pre_target_fit_abort_source_lock_path") != amendment.get("source_selection_lock_path")):
        raise ValueError("fit-abort amendment source lock identity or file hash differs")
    if (current_lock.get("e7_authorized") is not False or
        current_lock.get("lock_status") != "FROZEN_PENDING_INDEPENDENT_REVIEW" or
        amendment.get("pre_target_abort_amendment_sha256") != current_lock.get("e7_pre_target_abort_amendment_sha256")):
        raise ValueError("fit-abort amendment requires the same still-gated selection lock and header-abort record")

    stable_fields = (
        "frozen_candidates_sha256", "frozen_conditions", "candidate_track_winners",
        "matched_pair_winners", "validation_input_sha256", "selection_rules_sha256", "default_config_sha256",
        "e7_pre_target_abort_amendment_sha256",
    )
    if attempt_lock.get("lock_sha256") != amendment.get("attempt_lock_sha256"):
        raise ValueError("fit-abort amendment does not match the source attempt lock")
    for field in stable_fields:
        if current_lock.get(field) != attempt_lock.get(field):
            raise ValueError(f"fit-abort lock refresh changed frozen evidence: {field}")

    if (original_reservation_sha256 != recorded_original_reservation_sha256 or
        amendment.get("original_reservation_sha256") != original_reservation_sha256 or
        original_reservation.get("reservation_status") != "RESERVED_FAIL_CLOSED" or
        original_reservation.get("reviewed_selection_lock_sha256") != amendment.get("initial_reviewed_lock_sha256")):
        raise ValueError("preserved original E7 reservation does not match the fit-abort amendment")
    if original_reservation.get("test_features_or_targets_opened") is not False:
        raise ValueError("original reservation was not created before feature access")
    if (retry1_reservation_sha256 != recorded_retry1_reservation_sha256 or
        amendment.get("retry1_reservation_sha256") != retry1_reservation_sha256 or
        retry_reservation.get("reservation_status") != "RESERVED_SINGLE_AMENDED_RETRY" or
        retry_reservation.get("attempt") != 2 or
        retry_reservation.get("reviewed_selection_lock_sha256") != attempt_lock.get("lock_sha256") or
        retry_reservation.get("original_reservation_sha256") != original_reservation_sha256 or
        retry_reservation.get("pre_target_abort_amendment_sha256") != amendment.get("pre_target_abort_amendment_sha256") or
        retry_reservation.get("reviewer_note") != amendment.get("reviewer_note") or
        retry_reservation.get("test_features_or_targets_opened") is not False):
        raise ValueError("preserved attempt-2 reservation does not match the fit-abort amendment")
    if (authorization_sha256 != recorded_authorization_sha256 or
        amendment.get("authorization_sha256") != authorization_sha256 or
        authorization.get("reviewed_lock_sha256") != attempt_lock.get("lock_sha256") or
        authorization.get("stage") != "E7" or
        authorization.get("test_targets_read") is not False or
        authorization.get("test_predictions_before_target_access") != 0 or
        authorization.get("reviewer_note") != amendment.get("reviewer_note")):
        raise ValueError("preserved E7 authorization does not match the fit-abort amendment")
    if (preflight_report_sha256 != recorded_preflight_report_sha256 or
        amendment.get("preflight_report_sha256") != preflight_report_sha256 or
        preflight_report.get("passed") is not True or preflight_report.get("return_code") != 0 or
        preflight_report.get("test_targets_opened") is not False):
        raise ValueError("fit-abort amendment requires the recorded passing, target-free preflight")

    expected_cohorts = [
        {"input": "E1 allowlisted context", "source_files": ["data/labels/labels_context.csv"],
         "pitch_count": 333, "game_count": 13,
         "feature_fields": ["balls", "strikes", "outs_when_up", "inning", "stand", "p_throws", "inning_topbot"],
         "targets_read": False},
        {"input": "E2 detected-FS scalar representation rebuilt from prefix data",
         "source_files": ["data/runs/gerrit_cole_v2/s4_events.csv",
                          "data/runs/gerrit_cole_v2/clean/<video_id>.npz"],
         "pitch_count": 321, "game_count": 13, "targets_read": False},
        {"input": "E3/E4/E5 detected-FS geometry and realtime prefix representations",
         "source_files": ["data/runs/gerrit_cole_v2/s4_events.csv",
                          "data/runs/gerrit_cole_v2/clean/<video_id>.npz"],
         "pitch_count": 321, "game_count": 13, "targets_read": False},
    ]
    expected_conditions = [
        {"stage": "E1", "model_id": "B1", "input_code": "NONE", "target": "zone_id"},
        {"stage": "E1", "model_id": "B2", "input_code": "C", "target": "zone_id"},
        {"stage": "E2", "model_id": "T05", "input_code": "C+U+T_geometry", "target": "zone_id"},
        {"stage": "E3", "model_id": "Q04", "input_code": "D+", "target": "zone_id"},
        {"stage": "E4", "model_id": "Q08", "input_code": "R_time", "target": "zone_id"},
    ]
    expected_failure = (
        "E7 E4 estimator/seed/budget differs from the frozen fit contract: "
        "settings={'learning_rate': {'actual': None, 'expected': 0.001}}, contract={}, model_parameter_count=5277"
    )
    if (amendment.get("failure_stage") != "validate_frozen_candidate_refit_settings.E4" or
        amendment.get("exception_type") != "ValueError" or
        amendment.get("failure_message") != expected_failure or
        amendment.get("failure_condition") != expected_conditions[-1]):
        raise ValueError("fit-abort amendment does not match the recorded E4 fixed-contract failure")
    if amendment.get("test_features_opened") is not True:
        raise ValueError("fit-abort amendment must report that Test feature inputs were opened")
    if (amendment.get("opened_test_feature_cohorts") != expected_cohorts or
        amendment.get("in_memory_targetless_conditions") != expected_conditions):
        raise ValueError("fit-abort amendment cohorts or in-memory conditions differ")
    frozen_keys = {
        tuple(str(row.get(key, "")) for key in ("stage", "model_id", "input_code", "target"))
        for row in attempt_lock.get("frozen_conditions", [])
    }
    if any(tuple(condition[key] for key in ("stage", "model_id", "input_code", "target")) not in frozen_keys
           for condition in expected_conditions):
        raise ValueError("fit-abort amendment in-memory conditions are not all in the frozen selection")
    if (amendment.get("test_targets_read") is not False or
        amendment.get("test_target_access_marker_created") is not False or
        amendment.get("retry_reservation_was_pre_feature_snapshot") is not True or
        amendment.get("persisted_test_predictions") is not False or
        amendment.get("persisted_test_refit_log") is not False or
        amendment.get("persisted_test_metrics") is not False or
        amendment.get("persisted_test_paired_metrics") is not False or
        amendment.get("test_numbers_or_scores_viewed") is not False):
        raise ValueError("fit-abort amendment must certify no Test targets, scores, or persisted results")
    expected_counts = {
        "test_target_rows_iterated": 0, "test_target_cells_parsed": 0, "test_target_values_read": 0,
        "persisted_test_predictions": 0, "persisted_test_refit_log_rows": 0,
        "persisted_test_metric_rows": 0, "persisted_test_paired_metric_rows": 0,
        "target_access_markers": 0, "persisted_test_input_audit_rows": 0,
        "persisted_test_summaries": 0, "in_memory_targetless_conditions": 5,
    }
    if amendment.get("counts") != expected_counts:
        raise ValueError("fit-abort amendment must record exact zero outputs and target reads")
    if forbidden_artifacts:
        raise ValueError(f"fit-abort recovery is blocked by output/access artifacts: {sorted(forbidden_artifacts)}")


def validate_pre_target_dependency_abort_resume(
    amendment, current_lock, attempt_lock, original_reservation, retry1_reservation, retry2_reservation,
    authorization1, authorization2, *, amendment_sha256, locked_amendment_sha256,
    source_lock_file_sha256, recorded_source_lock_file_sha256,
    original_reservation_sha256, recorded_original_reservation_sha256,
    retry1_reservation_sha256, recorded_retry1_reservation_sha256,
    retry2_reservation_sha256, recorded_retry2_reservation_sha256,
    authorization1_sha256, recorded_authorization1_sha256,
    authorization2_sha256, recorded_authorization2_sha256,
    preflight_report_sha256, recorded_preflight_report_sha256,
    preflight_report, forbidden_artifacts,
) -> None:
    """Allow one more retry after the exact pre-target missing-CatBoost abort."""
    if amendment.get("amendment_kind") != "E7_PRETARGET_DEPENDENCY_ABORT" or amendment.get("attempt") != 3:
        raise ValueError("dependency-abort recovery requires the immutable attempt-3 amendment")
    if (amendment_sha256 != locked_amendment_sha256 or
        current_lock.get("e7_pre_target_dependency_abort_amendment_sha256") != amendment_sha256):
        raise ValueError("dependency-abort amendment does not match the current E6 lock")
    if (attempt_lock.get("lock_sha256") != amendment.get("attempt_lock_sha256") or
        amendment.get("source_selection_lock_sha256") != attempt_lock.get("lock_sha256") or
        source_lock_file_sha256 != recorded_source_lock_file_sha256 or
        amendment.get("source_selection_lock_file_sha256") != source_lock_file_sha256 or
        current_lock.get("e7_pre_target_dependency_abort_source_lock_sha256") != attempt_lock.get("lock_sha256") or
        current_lock.get("e7_pre_target_dependency_abort_source_lock_file_sha256") != source_lock_file_sha256 or
        current_lock.get("e7_pre_target_dependency_abort_source_lock_path") != amendment.get("source_selection_lock_path")):
        raise ValueError("dependency-abort source lock identity or file hash differs")
    if (current_lock.get("e7_authorized") is not False or
        current_lock.get("lock_status") != "FROZEN_PENDING_INDEPENDENT_REVIEW" or
        current_lock.get("e7_pre_target_fit_abort_amendment_sha256") != amendment.get("fit_abort_amendment_sha256") or
        current_lock.get("e7_pre_target_abort_amendment_sha256") != amendment.get("header_abort_amendment_sha256")):
        raise ValueError("dependency-abort amendment requires the same still-gated abort/selection chain")

    stable_fields = (
        "frozen_candidates_sha256", "frozen_conditions", "candidate_track_winners",
        "matched_pair_winners", "validation_input_sha256", "selection_rules_sha256", "default_config_sha256",
        "e7_pre_target_abort_amendment_sha256", "e7_pre_target_fit_abort_amendment_sha256",
    )
    for field in stable_fields:
        if current_lock.get(field) != attempt_lock.get(field):
            raise ValueError(f"dependency-abort lock refresh changed frozen evidence: {field}")

    expected_hashes = (
        (original_reservation_sha256, recorded_original_reservation_sha256, amendment.get("original_reservation_sha256")),
        (retry1_reservation_sha256, recorded_retry1_reservation_sha256, amendment.get("retry1_reservation_sha256")),
        (retry2_reservation_sha256, recorded_retry2_reservation_sha256, amendment.get("retry2_reservation_sha256")),
        (authorization1_sha256, recorded_authorization1_sha256, amendment.get("authorization1_sha256")),
        (authorization2_sha256, recorded_authorization2_sha256, amendment.get("authorization2_sha256")),
        (preflight_report_sha256, recorded_preflight_report_sha256, amendment.get("preflight_report_sha256")),
    )
    if any(not actual or actual != recorded or actual != amended for actual, recorded, amended in expected_hashes):
        raise ValueError("dependency-abort amendment does not match one of the preserved hashes")
    if (original_reservation.get("reservation_status") != "RESERVED_FAIL_CLOSED" or
        original_reservation.get("reviewed_selection_lock_sha256") != amendment.get("initial_reviewed_lock_sha256") or
        original_reservation.get("test_features_or_targets_opened") is not False):
        raise ValueError("original E7 reservation differs from dependency-abort evidence")
    if (retry1_reservation.get("reservation_status") != "RESERVED_SINGLE_AMENDED_RETRY" or
        retry1_reservation.get("attempt") != 2 or
        retry1_reservation.get("reviewed_selection_lock_sha256") != amendment.get("initial_attempt_lock_sha256") or
        retry1_reservation.get("test_features_or_targets_opened") is not False):
        raise ValueError("attempt-2 E7 reservation differs from dependency-abort evidence")
    if (retry2_reservation.get("reservation_status") != "RESERVED_SINGLE_FIT_ABORT_FOLLOWUP" or
        retry2_reservation.get("attempt") != 3 or
        retry2_reservation.get("reviewed_selection_lock_sha256") != attempt_lock.get("lock_sha256") or
        retry2_reservation.get("fit_abort_amendment_sha256") != amendment.get("fit_abort_amendment_sha256") or
        retry2_reservation.get("test_features_or_targets_opened") is not False):
        raise ValueError("attempt-3 E7 reservation differs from dependency-abort evidence")
    for authorization, expected_lock in ((authorization1, amendment.get("initial_attempt_lock_sha256")),
                                         (authorization2, attempt_lock.get("lock_sha256"))):
        if (authorization.get("stage") != "E7" or authorization.get("reviewed_lock_sha256") != expected_lock or
            authorization.get("test_targets_read") is not False or
            authorization.get("test_predictions_before_target_access") != 0):
            raise ValueError("preserved E7 authorization shows an unexpected lock or target access")
    if authorization1.get("reviewer_note") != authorization2.get("reviewer_note") or \
       amendment.get("reviewer_note") != authorization2.get("reviewer_note"):
        raise ValueError("preserved E7 authorization notes differ from the amendment")
    if (preflight_report.get("passed") is not True or preflight_report.get("return_code") != 0 or
        preflight_report.get("test_targets_opened") is not False):
        raise ValueError("dependency-abort amendment requires the recorded passing target-free preflight")

    expected_cohorts = [
        {"input": "E1 allowlisted context", "source_files": ["data/labels/labels_context.csv"],
         "pitch_count": 333, "game_count": 13,
         "feature_fields": ["balls", "strikes", "outs_when_up", "inning", "stand", "p_throws", "inning_topbot"],
         "targets_read": False},
        {"input": "E2 detected-FS scalar representation rebuilt from prefix data",
         "source_files": ["data/runs/gerrit_cole_v2/s4_events.csv",
                          "data/runs/gerrit_cole_v2/clean/<video_id>.npz"],
         "pitch_count": 321, "game_count": 13, "targets_read": False},
        {"input": "E3/E4/E5 detected-FS geometry and realtime prefix representations",
         "source_files": ["data/runs/gerrit_cole_v2/s4_events.csv",
                          "data/runs/gerrit_cole_v2/clean/<video_id>.npz"],
         "pitch_count": 321, "game_count": 13, "targets_read": False},
    ]
    expected_conditions = [
        {key: str(row.get(key, "")) for key in ("stage", "model_id", "input_code", "target")}
        for row in attempt_lock.get("frozen_conditions", [])[:13]
    ]
    failed_row = (attempt_lock.get("frozen_conditions") or [])[13:14]
    failed_condition = (
        {key: str(failed_row[0].get(key, "")) for key in ("stage", "model_id", "input_code", "target")}
        if failed_row else {}
    )
    if (len(expected_conditions) != 13 or
        amendment.get("opened_test_feature_cohorts") != expected_cohorts or
        amendment.get("in_memory_targetless_conditions") != expected_conditions or
        amendment.get("failure_condition") != failed_condition or
        failed_condition != {"stage": "E2", "model_id": "T13", "input_code": "C+U+T_geometry", "target": "outside"}):
        raise ValueError("dependency-abort cohorts or first-13 frozen conditions differ")
    if (amendment.get("test_features_opened") is not True or
        amendment.get("failure_module") != "catboost" or
        amendment.get("exception_type") != "ModuleNotFoundError" or
        amendment.get("failure_message") != "No module named 'catboost'" or
        amendment.get("failure_stage") != "E2._model_spec.T13"):
        raise ValueError("dependency-abort amendment differs from the exact missing-CatBoost failure")
    if (amendment.get("test_targets_read") is not False or
        amendment.get("test_target_access_marker_created") is not False or
        amendment.get("persisted_test_predictions") is not False or
        amendment.get("persisted_test_refit_log") is not False or
        amendment.get("persisted_test_metrics") is not False or
        amendment.get("persisted_test_paired_metrics") is not False or
        amendment.get("test_labels_or_performance_scores_viewed") is not False):
        raise ValueError("dependency-abort amendment must certify no Test targets, scores, or persisted results")
    expected_counts = {
        "in_memory_targetless_conditions": 13,
        "test_target_rows_iterated": 0, "test_target_cells_parsed": 0, "test_target_values_read": 0,
        "persisted_test_predictions": 0, "persisted_test_refit_log_rows": 0,
        "persisted_test_metric_rows": 0, "persisted_test_paired_metric_rows": 0,
        "target_access_markers": 0, "persisted_test_input_audit_rows": 0,
        "persisted_test_summaries": 0,
    }
    if amendment.get("counts") != expected_counts:
        raise ValueError("dependency-abort amendment must record exact zero outputs and target reads")
    if forbidden_artifacts:
        raise ValueError(f"dependency-abort recovery is blocked by output/access artifacts: {sorted(forbidden_artifacts)}")


def required_frozen_dependency_modules(frozen_candidates):
    """Map frozen model conditions to the Python modules they require at refit time."""
    modules = set()
    for row in frozen_candidates:
        stage, model = str(row.get("stage", "")), str(row.get("model_id", ""))
        if stage == "E1":
            continue
        if stage == "E2":
            modules.add("sklearn")
            optional = {"T11": "lightgbm", "T12": "xgboost", "T13": "catboost"}
            if model in optional:
                modules.add(optional[model])
            elif model not in {"T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T14"}:
                raise ValueError(f"unsupported E2 dependency mapping: {model}")
        elif stage == "E3":
            if model == "Q01":
                modules.add("numba")
            elif model == "Q02":
                modules.add("sklearn")
            elif model in {"Q03", "Q04"}:
                modules.update(("aeon", "sklearn"))
            elif model in {f"Q{i:02d}" for i in range(5, 11)}:
                modules.add("torch")
            else:
                raise ValueError(f"unsupported E3 dependency mapping: {model}")
        elif stage in {"E4", "E5"}:
            if model not in {"Q05", "Q06", "Q07", "Q08", "Q09", "Q10", "Q11"}:
                raise ValueError(f"unsupported {stage} dependency mapping: {model}")
            modules.add("torch")
        else:
            raise ValueError(f"unsupported frozen model stage for dependency probe: {stage}")
    return tuple(sorted(modules))


def probe_frozen_model_dependencies(frozen_candidates, *, module_importer=None):
    """Import every required model family package before E7 reserves or loads Test features."""
    importer = importlib.import_module if module_importer is None else module_importer
    versions = []
    for module_name in required_frozen_dependency_modules(frozen_candidates):
        try:
            module = importer(module_name)
        except Exception as exc:
            raise RuntimeError(
                f"frozen model dependency import failed before E7 reservation: {type(exc).__name__}: {exc}"
            ) from exc
        versions.append({"module": module_name, "version": str(getattr(module, "__version__", "unknown"))})
    payload = {"status": "PASSED", "modules": versions}
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    payload["probe_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def validate_b2_context_contract_amendment(
    original_lock, contract_source_lock, current_lock, prior_rows, current_rows, amendment,
) -> None:
    """Permit only the documented two B2 fit-hash corrections to frozen candidates."""
    if amendment.get("amendment_kind") != "E6_B2_CONTEXT_SCHEMA_CONTRACT_CORRECTION":
        raise ValueError("B2 contract amendment has an unsupported type")
    if (amendment.get("original_reviewed_lock_sha256") != original_lock.get("lock_sha256") or
        amendment.get("source_lock_sha256") != contract_source_lock.get("lock_sha256")):
        raise ValueError("B2 contract amendment source locks do not match archived locks")
    if (amendment.get("validation_predictions_or_metrics_changed") is not False or
        amendment.get("fit_attempts_incremented") is not False or
        amendment.get("test_rows_or_targets_accessed") is not False):
        raise ValueError("B2 contract amendment must preserve outcomes and keep Test closed")

    stable_fields = ("validation_input_sha256", "selection_rules_sha256", "default_config_sha256",
                     "candidate_track_winners", "matched_pair_winners")
    for field in stable_fields:
        if (original_lock.get(field) != contract_source_lock.get(field) or
            current_lock.get(field) != contract_source_lock.get(field)):
            raise ValueError(f"B2 contract correction changed frozen selection evidence: {field}")

    def keyed(rows):
        output = {}
        for row in rows:
            key = tuple(row.get(name, "") for name in ("stage", "model_id", "input_code", "target"))
            if key in output:
                raise ValueError("B2 contract amendment candidate rows are not unique")
            output[key] = dict(row)
        return output

    prior, current = keyed(prior_rows), keyed(current_rows)
    source_conditions = keyed(contract_source_lock.get("frozen_conditions", []))
    original_conditions = keyed(original_lock.get("frozen_conditions", []))
    current_conditions = keyed(current_lock.get("frozen_conditions", []))
    if not (set(prior) == set(current) == set(source_conditions) == set(original_conditions) == set(current_conditions)):
        raise ValueError("B2 contract correction changed frozen condition identities")
    if prior != source_conditions or prior != original_conditions or current != current_conditions:
        raise ValueError("B2 contract amendment candidate tables differ from their lock snapshots")

    b2_keys = {key for key in prior if key[:3] == ("E1", "B2", "C")}
    old_hashes = {
        tuple(row.get(name, "") for name in ("stage", "model_id", "input_code", "target")): row.get("fit_config_hash")
        for row in amendment.get("prior_b2_fit_hashes", [])
    }
    new_hashes = {
        tuple(row.get(name, "") for name in ("stage", "model_id", "input_code", "target")): row.get("fit_config_hash")
        for row in amendment.get("corrected_b2_fit_hashes", [])
    }
    if set(old_hashes) != b2_keys or set(new_hashes) != b2_keys:
        raise ValueError("B2 contract amendment must enumerate both B2 target hashes")
    for key in prior:
        if key in b2_keys:
            if prior[key].get("fit_config_hash") != old_hashes[key] or current[key].get("fit_config_hash") != new_hashes[key]:
                raise ValueError(f"B2 fit hash differs from its amendment: {key}")
            if any(prior[key].get(field) != current[key].get(field)
                   for field in set(prior[key]) | set(current[key]) if field != "fit_config_hash"):
                raise ValueError(f"B2 amendment changes more than the fit hash: {key}")
        elif prior[key] != current[key]:
            raise ValueError(f"B2 amendment changed a non-B2 frozen candidate: {key}")
    if (contract_source_lock.get("frozen_candidates_sha256") != amendment.get("prior_frozen_candidates_sha256") or
        current_lock.get("frozen_candidates_sha256") != amendment.get("corrected_frozen_candidates_sha256")):
        raise ValueError("B2 contract amendment frozen CSV hashes do not match the locks")


def validate_code_hash_refresh_b2_chain(
    code_refresh_amendment, current_lock, original_lock, contract_source_lock,
    prior_rows, current_rows, b2_amendment,
) -> None:
    """Validate a code-hash refresh whose frozen CSV changed only under the B2 amendment."""
    if (code_refresh_amendment.get("candidate_rows_or_fit_config_hashes_changed") is not False or
        code_refresh_amendment.get("validation_scores_or_metrics_changed") is not False or
        code_refresh_amendment.get("test_labels_predictions_metrics_accessed") is not False):
        raise ValueError("code-hash refresh amendment must record unchanged outcomes and closed Test access")
    if code_refresh_amendment.get("frozen_candidates_sha256") != b2_amendment.get("prior_frozen_candidates_sha256"):
        raise ValueError("code-hash refresh does not identify the B2 pre-correction candidate hash")
    if current_lock.get("frozen_candidates_sha256") != b2_amendment.get("corrected_frozen_candidates_sha256"):
        raise ValueError("current lock does not identify the B2 corrected candidate hash")
    if (code_refresh_amendment.get("frozen_candidate_count") != len(prior_rows) or
        len(prior_rows) != len(current_rows)):
        raise ValueError("code-hash refresh candidate count differs from the B2 amendment chain")
    validate_b2_context_contract_amendment(
        original_lock, contract_source_lock, current_lock, prior_rows, current_rows, b2_amendment,
    )
