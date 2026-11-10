"""Recover frozen E7 metrics from the existing targetless predictions.

The default command is a no-label preflight. Scoring is available only with
``--execute-recovery`` and a scoped authorization created after that
preflight has been reviewed. This script never imports the E7 runner or a
fit/predict implementation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from baselines import classification_metrics
from e6_analysis import TARGET_LABELS, paired_game_bootstrap
from targets import encode_inside_outside, encode_zone


EXPECTED_PREDICTION_SHA256 = "312338106d64fbed5bb4f1dac5e8b33f6210404312ba767459bedcd9bec8d995"
EXPECTED_PREDICTION_ROWS = 7_110
EXPECTED_CONDITION_COUNT = 22
EXPECTED_FULL_TEST_COUNT = 333
EXPECTED_FS_PREFIX_COUNT = 321
EXPECTED_TEST_GAMES = 13
RECOVERY_AUTHORIZATION_TYPE = "E7_EXISTING_PREDICTION_RECOVERY"
RECOVERY_TARGET_SCOPE = (
    "labels_context.csv rows joined by pitch_uid for the exact 333 pitches in the "
    "hash-verified E7 prediction artifact; read game_pk, zone_source_raw, zone_id, field_status"
)
RECOVERY_AUTHORIZATION_NAME = "e7_recovery_authorization.json"
RECOVERY_ACCESS_MARKER_NAME = "e7_recovery_access.lock"
NO_TRUTH_COLUMNS = {
    "y_true", "true_label", "true_zone_id", "true_outside", "actual_label", "ground_truth", "truth",
    "zone_id", "outside", "zone_source_raw", "field_status",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _condition(row: Mapping) -> tuple[str, str, str, str]:
    return tuple(str(row.get(field, "")) for field in ("stage", "model_id", "input_code", "target"))


def _as_records(records: Iterable[Mapping] | Mapping[str, Mapping]) -> list[dict]:
    if isinstance(records, Mapping):
        return [dict(value, pitch_uid=str(key)) for key, value in records.items()]
    return [dict(row) for row in records]


def _read_csv_dicts(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), [dict(row) for row in reader]


def validate_prediction_fields(fields: Sequence[str]) -> None:
    names = set(fields)
    if len(names) != len(fields):
        raise ValueError("E7 prediction artifact contains duplicate columns")
    required = {
        "stage", "model_id", "input_code", "target", "pitch_uid", "game_pk",
        "predicted_label", "probabilities_available",
    }
    if not required.issubset(names):
        raise ValueError("E7 prediction artifact lacks required identity/prediction fields")
    truth_columns = NO_TRUTH_COLUMNS.intersection(names)
    if truth_columns:
        raise ValueError("E7 prediction artifact contains target/truth columns: " + ", ".join(sorted(truth_columns)))
    probability_columns = {f"probability_{label}" for labels in TARGET_LABELS.values() for label in labels}
    if not probability_columns.issubset(names):
        raise ValueError("E7 prediction artifact lacks fixed-label probability columns")


def _read_test_identity_from_prediction_rows(rows: Sequence[Mapping]) -> dict[str, dict[str, str]]:
    identity: dict[str, dict[str, str]] = {}
    for row in rows:
        pitch = str(row.get("pitch_uid", ""))
        game = str(row.get("game_pk", ""))
        if not pitch or not game:
            raise ValueError("E7 predictions require nonempty pitch_uid and game_pk")
        previous = identity.setdefault(pitch, {"pitch_uid": pitch, "game_pk": game})
        if previous["game_pk"] != game:
            raise ValueError(f"E7 predictions map pitch_uid {pitch!r} to multiple game_pk values")
    return identity


def _parse_probabilities(row: Mapping, labels: Sequence[int]) -> tuple[int, np.ndarray | None]:
    target = str(row.get("target", ""))
    fixed_labels = TARGET_LABELS.get(target)
    if fixed_labels is None:
        raise ValueError(f"unsupported E7 target: {target!r}")
    try:
        prediction = int(row["predicted_label"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("E7 prediction row has an invalid predicted_label") from exc
    if prediction not in fixed_labels:
        raise ValueError(f"E7 prediction is outside the fixed {target} label order")
    flag = str(row.get("probabilities_available", "")).strip().lower()
    if flag not in {"true", "false", "1", "0", "yes", "no"}:
        raise ValueError("E7 prediction row has an invalid probabilities_available flag")
    available = flag in {"true", "1", "yes"}
    values = [row.get(f"probability_{label}", "") for label in labels]
    if not available:
        if any(value not in (None, "") for value in values):
            raise ValueError("E7 prediction has probability values but marks them unavailable")
        return prediction, None
    if any(value in (None, "") for value in values):
        raise ValueError("E7 prediction probability vector is incomplete for its fixed labels")
    try:
        probabilities = np.asarray([float(value) for value in values], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("E7 prediction probability vector is not numeric") from exc
    if (not np.isfinite(probabilities).all() or np.any(probabilities < 0) or
            not np.isclose(probabilities.sum(), 1.0, atol=1e-6)):
        raise ValueError("E7 prediction probability vector is malformed")
    return prediction, probabilities


def validate_prediction_rows(
    prediction_rows: Sequence[Mapping],
    frozen_candidates: Sequence[Mapping],
    full_test_records: Iterable[Mapping] | Mapping[str, Mapping] | None = None,
    *,
    expected_prediction_rows: int = EXPECTED_PREDICTION_ROWS,
    expected_prediction_sha256: str | None = EXPECTED_PREDICTION_SHA256,
    prediction_sha256: str | None = None,
    expected_full_count: int = EXPECTED_FULL_TEST_COUNT,
    expected_fs_count: int = EXPECTED_FS_PREFIX_COUNT,
    expected_test_games: int | None = EXPECTED_TEST_GAMES,
) -> dict:
    """Validate targetless prediction identities, frozen conditions and cohorts."""
    if expected_prediction_sha256 and prediction_sha256 and prediction_sha256 != expected_prediction_sha256:
        raise ValueError("E7 prediction SHA-256 differs from the approved artifact")
    if len(prediction_rows) != expected_prediction_rows:
        raise ValueError(
            f"E7 prediction row count differs from the approved artifact: {len(prediction_rows)}"
        )
    frozen_keys = [_condition(row) for row in frozen_candidates]
    if len(frozen_keys) != len(set(frozen_keys)):
        raise ValueError("frozen candidate table contains duplicate conditions")
    frozen = set(frozen_keys)
    if len(frozen) != EXPECTED_CONDITION_COUNT and expected_prediction_rows == EXPECTED_PREDICTION_ROWS:
        raise ValueError("frozen candidate table does not contain exactly 22 conditions")
    seen_rows: set[tuple[str, str, str, str, str]] = set()
    grouped: dict[tuple[str, str, str, str], list[dict]] = {}
    identity: dict[str, str] = {}
    probabilities_by_condition: dict[tuple[str, str, str, str], set[bool]] = {}
    for raw in prediction_rows:
        row = dict(raw)
        condition = _condition(row)
        if condition not in frozen:
            raise ValueError(f"E7 prediction has an unfrozen condition: {condition}")
        target = condition[3]
        if target not in TARGET_LABELS:
            raise ValueError(f"unsupported E7 prediction target: {target!r}")
        pitch, game = str(row.get("pitch_uid", "")), str(row.get("game_pk", ""))
        if not pitch or not game:
            raise ValueError("E7 predictions require nonempty pitch_uid and game_pk")
        key = (*condition, pitch)
        if key in seen_rows:
            raise ValueError("E7 predictions contain duplicate condition/pitch rows")
        seen_rows.add(key)
        if pitch in identity and identity[pitch] != game:
            raise ValueError(f"E7 predictions map pitch_uid {pitch!r} to multiple game_pk values")
        identity[pitch] = game
        labels = TARGET_LABELS[target]
        prediction, probabilities = _parse_probabilities(row, labels)
        row["pitch_uid"], row["game_pk"] = pitch, game
        row["predicted_label"] = prediction
        row["probabilities"] = probabilities
        row["probabilities_available"] = probabilities is not None
        grouped.setdefault(condition, []).append(row)
        probabilities_by_condition.setdefault(condition, set()).add(probabilities is not None)
    actual = set(grouped)
    if actual != frozen:
        raise ValueError("E7 prediction conditions do not match the frozen candidate table exactly")
    if any(len(availability) != 1 for availability in probabilities_by_condition.values()):
        raise ValueError("E7 condition mixes rows with and without probabilities")

    test_records = _as_records(full_test_records) if full_test_records is not None else [
        {"pitch_uid": pitch, "game_pk": game} for pitch, game in identity.items()
    ]
    manifest_identity: dict[str, str] = {}
    for row in test_records:
        pitch, game = str(row.get("pitch_uid", "")), str(row.get("game_pk", ""))
        if not pitch or not game or pitch in manifest_identity:
            raise ValueError("approved E7 Test identity requires unique nonempty pitch/game rows")
        manifest_identity[pitch] = game

    e1_conditions = [condition for condition in sorted(frozen) if condition[0] == "E1"]
    fs_conditions = [condition for condition in sorted(frozen) if condition[0] != "E1"]
    if len(e1_conditions) != 4 or len(fs_conditions) != 18:
        raise ValueError("frozen conditions must contain four E1 context and eighteen FS-prefix conditions")
    full_ids: set[str] | None = None
    fs_ids: set[str] | None = None
    condition_counts: dict[str, int] = {}
    for condition in sorted(frozen):
        rows = grouped[condition]
        expected_count = expected_full_count if condition[0] == "E1" else expected_fs_count
        if len(rows) != expected_count:
            raise ValueError(f"E7 condition {condition} has {len(rows)} rows; expected {expected_count}")
        condition_counts["E1" if condition[0] == "E1" else "FS"] = expected_count
        condition_ids = {row["pitch_uid"] for row in rows}
        if condition[0] == "E1":
            if full_ids is None:
                full_ids = condition_ids
            elif condition_ids != full_ids:
                raise ValueError("E1 context conditions do not share the same full Test pitch set")
        else:
            if fs_ids is None:
                fs_ids = condition_ids
            elif condition_ids != fs_ids:
                raise ValueError("FS-prefix conditions do not share the same 321-pitch set")
    if full_ids is None or fs_ids is None or len(full_ids) != expected_full_count or len(fs_ids) != expected_fs_count:
        raise ValueError("E7 full-Test or shared FS-prefix cohort size is invalid")
    if fs_ids - full_ids:
        raise ValueError("FS-prefix prediction IDs fall outside the full Test prediction set")
    if set(manifest_identity) != full_ids:
        raise ValueError("E1 context prediction IDs differ from the approved 333-row Test identity")
    if manifest_identity != {pitch: identity[pitch] for pitch in manifest_identity}:
        raise ValueError("E7 prediction game_pk values differ from the approved Test identity mapping")
    games = {manifest_identity[pitch] for pitch in full_ids}
    fs_games = {manifest_identity[pitch] for pitch in fs_ids}
    if expected_test_games is not None and len(games) != expected_test_games:
        raise ValueError(f"E7 Test prediction identity has {len(games)} games; expected {expected_test_games}")
    if expected_test_games is not None and len(fs_games) != expected_test_games:
        raise ValueError(f"E7 FS-prefix identity has {len(fs_games)} games; expected {expected_test_games}")
    if len(identity) != len(full_ids):
        raise ValueError("E7 predictions contain pitch identities outside the frozen Test cohort")

    return {
        "rows": [row for condition in sorted(grouped) for row in sorted(grouped[condition], key=lambda item: item["pitch_uid"])],
        "by_condition": grouped,
        "full_test_identity": {pitch: manifest_identity[pitch] for pitch in sorted(full_ids)},
        "full_test_ids": sorted(full_ids),
        "fs_prefix_ids": sorted(fs_ids),
        "full_test_games": sorted(games),
        "fs_prefix_games": sorted(fs_games),
        "condition_counts": condition_counts,
    }


def resolve_recovery_pairs(
    frozen_candidates: Sequence[Mapping], matched_pair_winners: Sequence[Mapping],
) -> list[dict]:
    """Use the corrected E7 frozen resolver; this does not import the E7 runner."""
    from e7_pipeline import resolve_frozen_matched_pairs

    return resolve_frozen_matched_pairs(frozen_candidates, matched_pair_winners)


def join_recovery_targets(
    full_test_records: Iterable[Mapping] | Mapping[str, Mapping],
    target_rows: Iterable[Mapping],
) -> dict[str, dict[str, int]]:
    """Join authorized target rows to the exact full Test IDs by pitch_uid."""
    identity = _as_records(full_test_records)
    expected = {str(row["pitch_uid"]): str(row["game_pk"]) for row in identity}
    if len(expected) != len(identity) or len(expected) != EXPECTED_FULL_TEST_COUNT:
        raise ValueError("recovery target join requires the approved 333-pitch Test identity")
    targets: dict[str, dict[str, int]] = {}
    for row in target_rows:
        pitch = str(row.get("pitch_uid", ""))
        if pitch not in expected:
            raise ValueError(f"recovery target row is outside the approved Test identity: {pitch!r}")
        if pitch in targets:
            raise ValueError(f"duplicate recovery target pitch_uid: {pitch!r}")
        if str(row.get("game_pk", "")) != expected[pitch]:
            raise ValueError(f"recovery target game_pk differs for pitch_uid {pitch!r}")
        if row.get("field_status") != "observed":
            raise ValueError(f"recovery target is not marked observed for pitch_uid {pitch!r}")
        try:
            raw_zone = int(row["zone_source_raw"])
            stored_zone = int(row["zone_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"recovery target zone fields are invalid for pitch_uid {pitch!r}") from exc
        encoded_zone = encode_zone(raw_zone)
        if stored_zone != encoded_zone:
            raise ValueError(f"recovery target zone_id is inconsistent for pitch_uid {pitch!r}")
        targets[pitch] = {
            "zone_id": encoded_zone,
            "outside": encode_inside_outside(raw_zone),
        }
    if set(targets) != set(expected):
        missing = sorted(set(expected) - set(targets))
        extra = sorted(set(targets) - set(expected))
        raise ValueError(f"recovery target IDs do not match the 333-pitch Test identity: missing={len(missing)}, extra={len(extra)}")
    return targets


def read_recovery_targets(delivery_root: Path, full_test_identity: Mapping[str, str]) -> dict[str, dict[str, int]]:
    """Read only Test target fields, and only for the authorized pitch IDs."""
    path = Path(delivery_root) / "data/labels/labels_context.csv"
    wanted = {str(pitch): str(game) for pitch, game in full_test_identity.items()}
    rows: list[dict[str, str]] = []
    found: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header is None:
            raise ValueError("labels_context.csv has no header")
        positions = {name: index for index, name in enumerate(header)}
        required = {"pitch_uid", "game_pk", "zone_source_raw", "zone_id", "field_status"}
        if not required.issubset(positions):
            raise ValueError("labels_context.csv lacks fixed E7 recovery target fields")
        for row in reader:
            pitch = row[positions["pitch_uid"]]
            if pitch not in wanted:
                continue
            if pitch in found:
                raise ValueError(f"labels_context.csv has duplicate authorized Test pitch_uid {pitch!r}")
            found.add(pitch)
            rows.append({
                "pitch_uid": pitch,
                "game_pk": row[positions["game_pk"]],
                "zone_source_raw": row[positions["zone_source_raw"]],
                "zone_id": row[positions["zone_id"]],
                "field_status": row[positions["field_status"]],
            })
    if found != set(wanted):
        raise ValueError(f"labels_context.csv Test target coverage differs: missing={len(set(wanted)-found)}")
    return join_recovery_targets(
        [{"pitch_uid": pitch, "game_pk": game} for pitch, game in wanted.items()], rows,
    )


def expected_authorization(preflight: Mapping) -> dict:
    """Return the exact scoped record root must write after reviewing preflight."""
    return {
        "authorization_type": RECOVERY_AUTHORIZATION_TYPE,
        "recovery_scoring_authorized": True,
        "target_scope": RECOVERY_TARGET_SCOPE,
        "authorized_target_rows": EXPECTED_FULL_TEST_COUNT,
        "fit_refit_predict_permitted": False,
        "retry_permitted": False,
        "preflight_sha256": preflight["preflight_sha256"],
        "prediction_sha256": preflight["prediction_sha256"],
        "selection_lock_file_sha256": preflight["selection_lock_file_sha256"],
        "frozen_candidates_sha256": preflight["frozen_candidates_sha256"],
        "test_pitch_game_map_sha256": preflight["full_test_pitch_game_map_sha256"],
        "fs_prefix_pitch_ids_sha256": preflight["fs_prefix_pitch_ids_sha256"],
    }


def execute_authorized_recovery(
    *, authorization_path: Path, expected_authorization: Mapping,
    target_loader: Callable[[], object],
) -> object:
    """Fail closed on a missing or stale authorization before loading targets."""
    path = Path(authorization_path)
    try:
        authorization = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("scoped E7 recovery authorization is missing or malformed") from exc
    if not isinstance(authorization, dict):
        raise RuntimeError("scoped E7 recovery authorization must be a JSON object")
    for field, expected in expected_authorization.items():
        if authorization.get(field) != expected:
            raise RuntimeError(f"scoped E7 recovery authorization does not match preflight: {field}")
    return target_loader()


def _read_identity_lock(reports: Path) -> tuple[dict, list[dict], dict, dict[str, object]]:
    lock_path = reports / "selection_lock.json"
    candidates_path = reports / "e6_e7_frozen_candidates.csv"
    amendment_path = reports / "e7_post_target_failure_amendment.json"
    access_marker_path = ROOT / "outputs/e7_test_access.lock"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    candidate_fields, candidates = _read_csv_dicts(candidates_path)
    if not {"stage", "model_id", "input_code", "target"}.issubset(candidate_fields):
        raise ValueError("frozen candidate table lacks condition identity fields")
    amendment = json.loads(amendment_path.read_text(encoding="utf-8"))
    lock_file_hash = _verify_selection_lock_hashes(lock_path, lock, amendment)
    if amendment.get("rescore_permitted") is not False or amendment.get("rerun_permitted") is not False:
        raise ValueError("original E7 post-target failure amendment was altered")
    if amendment.get("prediction_artifact_sha256") != EXPECTED_PREDICTION_SHA256:
        raise ValueError("original E7 failure amendment does not bind the approved prediction hash")
    if amendment.get("prediction_rows") != EXPECTED_PREDICTION_ROWS:
        raise ValueError("original E7 failure amendment does not bind 7,110 predictions")
    if amendment.get("prediction_conditions") != EXPECTED_CONDITION_COUNT:
        raise ValueError("original E7 failure amendment does not bind 22 conditions")
    if amendment.get("test_target_rows_accessed_once") != EXPECTED_FULL_TEST_COUNT:
        raise ValueError("original E7 access amendment does not bind the approved 333 target rows")
    if amendment.get("prediction_artifact_has_truth_column") is not False:
        raise ValueError("original E7 prediction artifact was recorded as containing target values")
    candidate_hash = sha256_file(candidates_path)
    if lock.get("frozen_candidates_sha256") != candidate_hash or amendment.get("frozen_candidates_sha256") != candidate_hash:
        raise ValueError("frozen candidate hash differs from the original selection lock or amendment")
    if len(candidates) != EXPECTED_CONDITION_COUNT:
        raise ValueError("frozen candidate table does not contain exactly 22 conditions")
    frozen_conditions = {_condition(row) for row in candidates}
    lock_conditions = {_condition(row) for row in lock.get("frozen_conditions", [])}
    if frozen_conditions != lock_conditions:
        raise ValueError("selection lock frozen conditions differ from the frozen candidate table")
    resolved_pairs = resolve_recovery_pairs(candidates, lock.get("matched_pair_winners", []))
    expected_pairs = {(pair, target) for pair in ("P05", "P06", "P07") for target in TARGET_LABELS}
    if {(row["comparison_id"], row["target"]) for row in resolved_pairs} != expected_pairs:
        raise ValueError("frozen matched-pair winners do not resolve exactly P05/P06/P07 × both targets")
    if not access_marker_path.is_file() or sha256_file(access_marker_path) != amendment.get("target_access_marker_sha256"):
        raise ValueError("original E7 target-access marker does not match the immutable amendment")
    access_marker = json.loads(access_marker_path.read_text(encoding="utf-8"))
    if (access_marker.get("stage") != "E7" or
            access_marker.get("prediction_sha256") != EXPECTED_PREDICTION_SHA256 or
            access_marker.get("target_access_started_after_predictions") is not True):
        raise ValueError("original E7 target-access marker does not bind the frozen predictions")
    return lock, candidates, amendment, {
        "selection_lock_file_sha256": lock_file_hash,
        "frozen_candidates_sha256": candidate_hash,
        "failure_amendment_sha256": sha256_file(amendment_path),
        "original_target_access_marker_sha256": sha256_file(access_marker_path),
    }


def _verify_selection_lock_hashes(lock_path: Path, lock: Mapping, amendment: Mapping) -> str:
    """Bind the current lock bytes and its frozen payload to the original amendment."""
    current_file_hash = sha256_file(lock_path)
    if (current_file_hash != amendment.get("reviewed_lock_file_sha256") or
            current_file_hash != amendment.get("selection_lock_current_file_sha256")):
        raise ValueError("selection_lock.json file hash differs from the immutable E7 failure amendment")
    if lock.get("lock_sha256") != amendment.get("reviewed_lock_payload_sha256"):
        raise ValueError("selection lock payload hash differs from the immutable E7 failure amendment")
    return current_file_hash


def resolve_delivery_root(delivery_root: Path | str | None, environment_value: str | None = None) -> Path:
    raw = str(delivery_root).strip() if delivery_root is not None else str(environment_value or "").strip()
    if not raw:
        raise RuntimeError("TIMESERIES_RQ3_DELIVERY or --delivery-root is required for authorized target access")
    return Path(raw)


def run_preflight(
    *,
    rq3_root: Path = ROOT,
    expected_prediction_sha256: str = EXPECTED_PREDICTION_SHA256,
    expected_prediction_rows: int = EXPECTED_PREDICTION_ROWS,
    expected_full_count: int = EXPECTED_FULL_TEST_COUNT,
    expected_fs_count: int = EXPECTED_FS_PREFIX_COUNT,
    expected_test_games: int | None = EXPECTED_TEST_GAMES,
) -> tuple[dict, dict]:
    """Verify frozen targetless predictions and return safe-to-share evidence."""
    root = Path(rq3_root)
    reports = root / "reports"
    predictions_path = root / "outputs/e7_test_predictions.csv"
    recovery_dir = reports / "e7_recovery"
    access_marker = recovery_dir / RECOVERY_ACCESS_MARKER_NAME
    if access_marker.exists():
        raise RuntimeError("E7 recovery target access already started; retries are prohibited")
    if not predictions_path.is_file():
        raise FileNotFoundError("frozen E7 prediction artifact is missing")
    prediction_sha = sha256_file(predictions_path)
    if prediction_sha != expected_prediction_sha256:
        raise ValueError("E7 prediction artifact SHA-256 differs from the approved hash")
    lock, frozen_candidates, amendment, hashes = _read_identity_lock(reports)
    fields, prediction_rows = _read_csv_dicts(predictions_path)
    validate_prediction_fields(fields)
    if len(prediction_rows) != expected_prediction_rows:
        raise ValueError(f"E7 prediction artifact has {len(prediction_rows)} rows; expected {expected_prediction_rows}")
    validated = validate_prediction_rows(
        prediction_rows, frozen_candidates, expected_prediction_rows=expected_prediction_rows,
        expected_prediction_sha256=expected_prediction_sha256, prediction_sha256=prediction_sha,
        expected_full_count=expected_full_count, expected_fs_count=expected_fs_count,
        expected_test_games=expected_test_games,
    )
    lock_fingerprint = lock.get("lock_sha256")
    resolved_pairs = resolve_recovery_pairs(frozen_candidates, lock.get("matched_pair_winners", []))
    pair_rows = [{
        "comparison_id": row["comparison_id"], "target": row["target"], "stage": row["stage"],
        "model_id": row["model_id"], "left_input": row["left_input"], "right_input": row["right_input"],
        "left_candidate": _condition(row["left_candidate"]),
        "right_candidate": _condition(row["right_candidate"]),
    } for row in resolved_pairs]
    id_map_sha = _canonical_sha256(validated["full_test_identity"])
    fs_ids_sha = _canonical_sha256(validated["fs_prefix_ids"])
    evidence: dict[str, object] = {
        "preflight_status": "PASSED_NO_LABEL_PREFLIGHT",
        "prediction_path": "outputs/e7_test_predictions.csv",
        "prediction_sha256": prediction_sha,
        "prediction_rows": len(prediction_rows),
        "prediction_conditions": len(validated["by_condition"]),
        "truth_columns_present": False,
        "full_test_pitch_count": len(validated["full_test_ids"]),
        "full_test_game_count": len(validated["full_test_games"]),
        "test_identity_source": (
            "identical IDs/game_pk mappings from the four frozen E1 prediction conditions plus the "
            "immutable prior access record; Test manifest directory unavailable"
        ),
        "fs_prefix_pitch_count": len(validated["fs_prefix_ids"]),
        "fs_prefix_game_count": len(validated["fs_prefix_games"]),
        "full_test_pitch_game_map_sha256": id_map_sha,
        "fs_prefix_pitch_ids_sha256": fs_ids_sha,
        "condition_rows": {"E1_context": expected_full_count, "other_frozen_conditions": expected_fs_count},
        "condition_count": {"E1_context": sum(1 for condition in validated["by_condition"] if condition[0] == "E1"),
                            "other_frozen_conditions": sum(1 for condition in validated["by_condition"] if condition[0] != "E1")},
        "resolved_matched_pairs": pair_rows,
        **hashes,
        "selection_lock_payload_sha256": str(lock_fingerprint or ""),
        "original_rescore_permitted": amendment["rescore_permitted"],
        "original_test_target_rows_accessed_once": amendment["test_target_rows_accessed_once"],
        "target_labels_opened": False,
        "fit_or_refit_performed": False,
        "new_predictions_created": False,
        "recovery_access_marker_exists": False,
    }
    evidence["preflight_sha256"] = _canonical_sha256(evidence)
    return evidence, validated


def _write_once_access_marker(path: Path, evidence: Mapping, authorization_sha256: str) -> str:
    marker_data = {
        "recovery_type": RECOVERY_AUTHORIZATION_TYPE,
        "target_access_started": True,
        "target_rows_authorized": EXPECTED_FULL_TEST_COUNT,
        "prediction_sha256": evidence["prediction_sha256"],
        "preflight_sha256": evidence["preflight_sha256"],
        "authorization_sha256": authorization_sha256,
        "fit_refit_predict_performed": False,
        "retry_permitted": False,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(marker_data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError("E7 recovery target access already started; retries are prohibited") from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise
    return sha256_file(path)


def _metric_rows(
    validated: Mapping, targets: Mapping[str, Mapping[str, int]],
) -> tuple[list[dict], list[dict], dict[tuple[str, str, str, str], dict]]:
    rows_by_condition = validated["by_condition"]
    fs_ids = set(validated["fs_prefix_ids"])
    metric_rows: list[dict] = []
    confusion_rows: list[dict] = []
    normalized_by_condition: dict[tuple[str, str, str, str], dict] = {}
    for condition in sorted(rows_by_condition):
        stage, model_id, input_code, target = condition
        labels = TARGET_LABELS[target]
        original_rows = rows_by_condition[condition]
        scopes = [("full_test_333", None)] if stage == "E1" else []
        scopes.append(("fs_prefix_321", fs_ids))
        for cohort, selected_ids in scopes:
            selected = [row for row in original_rows if selected_ids is None or row["pitch_uid"] in selected_ids]
            if not selected:
                raise ValueError(f"E7 recovery cohort is empty: {condition}/{cohort}")
            true = np.asarray([targets[row["pitch_uid"]][target] for row in selected], dtype=np.int64)
            predicted = np.asarray([row["predicted_label"] for row in selected], dtype=np.int64)
            probabilities_available = all(row["probabilities_available"] for row in selected)
            probabilities = (
                np.stack([row["probabilities"] for row in selected]) if probabilities_available else None
            )
            metrics = classification_metrics(
                true, predicted, probabilities, labels=labels,
                probabilities_available=probabilities_available,
            )
            identity = {"stage": stage, "model_id": model_id, "input_code": input_code,
                        "target": target, "cohort": cohort, "n_pitches": len(selected),
                        "n_games": len({row["game_pk"] for row in selected})}
            metric = identity | {
                "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                "balanced_accuracy": metrics["balanced_accuracy"], "log_loss": metrics["log_loss"],
                "probabilities_available": probabilities_available,
            }
            for item in metrics["per_class"]:
                metric[f"class_support_{item['class_id']}"] = item["support"]
                metric[f"class_recall_{item['class_id']}"] = item["recall"]
            metric_rows.append(metric)
            matrix = metrics["confusion"]
            for index, true_class in enumerate(labels):
                confusion = identity | {
                    "true_class_id": true_class,
                    "true_class_support": int(matrix[index].sum()),
                }
                confusion.update({f"predicted_{predicted_class}": int(matrix[index, column])
                                  for column, predicted_class in enumerate(labels)})
                confusion_rows.append(confusion)
        normalized_by_condition[condition] = {
            row["pitch_uid"]: {
                "stage": stage, "model_id": model_id, "input_code": input_code, "target": target,
                "pitch_uid": row["pitch_uid"], "game_pk": row["game_pk"],
                "y_true": targets[row["pitch_uid"]][target], "y_pred": row["predicted_label"],
                "probabilities": row["probabilities"],
                "probabilities_available": row["probabilities_available"], "split": "test",
            }
            for row in original_rows
        }
    return metric_rows, confusion_rows, normalized_by_condition


def _paired_rows(
    validated: Mapping, pairs: Sequence[Mapping], normalized_by_condition: Mapping,
    *, replicates: int = 10_000,
) -> list[dict]:
    fs_ids = set(validated["fs_prefix_ids"])
    output = []
    for pair in pairs:
        left_condition = _condition(pair["left_candidate"])
        right_condition = _condition(pair["right_candidate"])
        left_by_id, right_by_id = normalized_by_condition[left_condition], normalized_by_condition[right_condition]
        if set(left_by_id) != fs_ids or set(right_by_id) != fs_ids or set(left_by_id) != set(right_by_id):
            raise ValueError(f"{pair['comparison_id']}/{pair['target']} pair does not use identical FS-prefix IDs")
        for pitch in fs_ids:
            if left_by_id[pitch]["game_pk"] != right_by_id[pitch]["game_pk"]:
                raise ValueError(f"{pair['comparison_id']}/{pair['target']} pair game_pk differs for {pitch}")
        result = paired_game_bootstrap(
            [left_by_id[pitch] for pitch in sorted(fs_ids)],
            [right_by_id[pitch] for pitch in sorted(fs_ids)],
            target=pair["target"], replicates=replicates, seed=20261110,
        )
        output.append({
            "comparison_id": pair["comparison_id"], "stage": pair["stage"],
            "model_id": pair["model_id"], "target": pair["target"],
            "left_input": pair["left_input"], "right_input": pair["right_input"],
            "cohort": "fs_prefix_321", "n_common_pitches": result["n_common_pitches"],
            "n_test_games": result["n_validation_games"],
            "left_macro_f1": result["left_macro_f1"], "right_macro_f1": result["right_macro_f1"],
            "delta_macro_f1_right_minus_left": result["delta_macro_f1_right_minus_left"],
            "bootstrap_macro_f1_ci_low": result["bootstrap_macro_f1_ci_low"],
            "bootstrap_macro_f1_ci_high": result["bootstrap_macro_f1_ci_high"],
            "bootstrap_macro_f1_fraction_positive": result["bootstrap_macro_f1_fraction_positive"],
            "left_log_loss": result["left_log_loss"], "right_log_loss": result["right_log_loss"],
            "delta_log_loss_right_minus_left": result["delta_log_loss_right_minus_left"],
            "bootstrap_log_loss_ci_low": result.get("bootstrap_log_loss_ci_low"),
            "bootstrap_log_loss_ci_high": result.get("bootstrap_log_loss_ci_high"),
            "probabilities_available_both": result["probabilities_available_both"],
            "bootstrap_replicates": result["bootstrap_replicates"],
            "bootstrap_seed": result["bootstrap_seed"],
            "inference_claim": (
                "descriptive whole-game bootstrap on the shared 321-pitch Test FS-prefix cohort; "
                "technical recovery from existing predictions, post-selection, no multiplicity adjustment"
            ),
        })
    if len(output) != 6:
        raise ValueError("E7 recovery requires six frozen P05/P06/P07 target comparisons")
    return output


def _write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    if not rows:
        raise ValueError(f"cannot write an empty recovery report: {path}")
    fields = list(rows[0])
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Mapping) -> None:
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _finalize_audit_hashes(audit: dict, artifact_paths: Sequence[Path]) -> dict:
    audit["output_sha256"] = {Path(path).name: sha256_file(path) for path in artifact_paths}
    audit["audit_payload_sha256_excluding_digest"] = _canonical_sha256(audit)
    return audit


def _write_readme(path: Path) -> None:
    path.write_text("""# E7 existing-prediction recovery\n\nThis is a one-time technical recovery using the already persisted, targetless E7 prediction values. It does not refit a model, create predictions, or represent an independent evaluation. The immutable `e7_post_target_failure_amendment.json` remains unchanged and continues to record `rescore_permitted=false`; the scoped recovery authorization and access marker are separate records.\n\n## Cohorts\n\n- `full_test_333`: the four E1 B1/B2 context conditions scored on all 333 approved pitch IDs.\n- `fs_prefix_321`: all 22 frozen conditions scored on the identical 321 pitch IDs with FS-prefix predictions. This includes the four E1 context conditions restricted to the same FS-prefix IDs for direct comparison.\n- P05/P06/P07 comparisons use the identical 321 pitch IDs and corresponding 13 games on both sides, with whole-game bootstrap resampling.\n\n## Files\n\n- `e7_metrics.csv`: 26 condition/cohort rows, fixed-label accuracy, macro-F1, balanced accuracy, log loss when probabilities exist, class support and recall columns.\n- `e7_confusion_matrices.csv`: fixed-order confusion matrices, including classes with zero support.\n- `e7_paired_comparisons.csv`: six frozen P05/P06/P07 comparisons.\n- `recovery_audit.json`: hashes, access status, cohort counts and recovery-only provenance.\n- `e7_recovery_access.lock`: exclusive one-time access marker created immediately before target rows are read. Its presence blocks every later recovery execution.\n- `e7_recovery_authorization.json`: separately created scoped authorization; this file is an input and is never generated by the recovery CLI.\n\nThe authorization must set `authorization_type=E7_EXISTING_PREDICTION_RECOVERY`, `recovery_scoring_authorized=true`, `authorized_target_rows=333`, `fit_refit_predict_permitted=false`, and `retry_permitted=false`, and must copy the preflight, prediction, selection-lock, frozen-candidate, pitch/game-map and FS-prefix hashes printed by the safe default preflight. The audit's `output_sha256` hashes the report CSVs and this README; `audit_payload_sha256_excluding_digest` is the canonical JSON digest of the audit fields and output hashes before that digest field is added.\n""", encoding="utf-8")


def run_authorized_recovery(
    rq3_root: Path = ROOT, *, delivery_root: Path | None = None, replicates: int = 10_000,
) -> dict:
    root = Path(rq3_root)
    evidence, validated = run_preflight(rq3_root=root)
    reports = root / "reports"
    recovery_dir = reports / "e7_recovery"
    authorization_path = recovery_dir / RECOVERY_AUTHORIZATION_NAME
    access_marker_path = recovery_dir / RECOVERY_ACCESS_MARKER_NAME
    authorization_expectations = expected_authorization(evidence)
    lock, candidates, amendment, hashes = _read_identity_lock(reports)
    pair_definitions = resolve_recovery_pairs(candidates, lock.get("matched_pair_winners", []))
    authorization_hash: str | None = None
    marker_hash: str | None = None
    resolved_delivery_root = resolve_delivery_root(
        delivery_root, os.environ.get("TIMESERIES_RQ3_DELIVERY", ""),
    )

    def target_loader() -> dict[str, dict[str, int]]:
        nonlocal authorization_hash, marker_hash
        if access_marker_path.exists():
            raise RuntimeError("E7 recovery target access already started; retries are prohibited")
        authorization_hash = sha256_file(authorization_path)
        current_prediction_hash = sha256_file(root / "outputs/e7_test_predictions.csv")
        if current_prediction_hash != evidence["prediction_sha256"]:
            raise RuntimeError("E7 predictions changed after no-label preflight; target access blocked")
        marker_hash = _write_once_access_marker(
            access_marker_path, evidence, authorization_hash,
        )
        return read_recovery_targets(resolved_delivery_root, validated["full_test_identity"])

    if access_marker_path.exists():
        raise RuntimeError("E7 recovery target access already started; retries are prohibited")
    # Gate is evaluated before the callback can write the access marker or open labels_context.csv.
    targets = execute_authorized_recovery(
        authorization_path=authorization_path,
        expected_authorization=authorization_expectations,
        target_loader=target_loader,
    )
    metric_rows, confusion_rows, normalized = _metric_rows(validated, targets)
    paired_rows = _paired_rows(validated, pair_definitions, normalized, replicates=replicates)
    if len(metric_rows) != 26:
        raise ValueError(f"E7 recovery produced {len(metric_rows)} metric rows; expected 26")
    if sum(row["cohort"] == "full_test_333" for row in metric_rows) != 4:
        raise ValueError("E7 recovery full-Test cohort must contain four E1 context metrics")
    if sum(row["cohort"] == "fs_prefix_321" for row in metric_rows) != 22:
        raise ValueError("E7 recovery FS-prefix cohort must contain 22 frozen-condition metrics")
    if any(row["n_common_pitches"] != EXPECTED_FS_PREFIX_COUNT or row["n_test_games"] != EXPECTED_TEST_GAMES for row in paired_rows):
        raise ValueError("E7 recovery paired comparisons do not use the shared 321-pitch/13-game cohort")

    recovery_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = recovery_dir / "e7_metrics.csv"
    confusion_path = recovery_dir / "e7_confusion_matrices.csv"
    paired_path = recovery_dir / "e7_paired_comparisons.csv"
    audit_path = recovery_dir / "recovery_audit.json"
    readme_path = recovery_dir / "README.md"
    _write_csv(metrics_path, metric_rows)
    _write_csv(confusion_path, confusion_rows)
    _write_csv(paired_path, paired_rows)
    _write_readme(readme_path)
    audit = {
        "recovery_status": "COMPLETED_EXISTING_PREDICTION_TECHNICAL_RECOVERY",
        "recovery_type": RECOVERY_AUTHORIZATION_TYPE,
        "independent_evaluation": False,
        "original_failure_preserved": True,
        "original_rescore_permitted": amendment["rescore_permitted"],
        "target_access_rows": EXPECTED_FULL_TEST_COUNT,
        "target_access_columns_read": ["pitch_uid", "game_pk", "zone_source_raw", "zone_id", "field_status"],
        "source_outside_column_read": False,
        "fit_refit_performed": False,
        "new_predictions_created": False,
        "retries_permitted": False,
        "prediction_sha256": evidence["prediction_sha256"],
        **hashes,
        "recovery_authorization_sha256": authorization_hash,
        "recovery_access_marker_sha256": marker_hash,
        "preflight_sha256": evidence["preflight_sha256"],
        "preflight_counts": {
            "prediction_rows": evidence["prediction_rows"], "conditions": evidence["prediction_conditions"],
            "full_test_pitches": evidence["full_test_pitch_count"],
            "full_test_games": evidence["full_test_game_count"],
            "fs_prefix_pitches": evidence["fs_prefix_pitch_count"],
            "fs_prefix_games": evidence["fs_prefix_game_count"],
        },
        "cohort_rows": {"full_test_333": 4, "fs_prefix_321": 22},
        "paired_comparison_rows": len(paired_rows),
        "paired_pitch_count": EXPECTED_FS_PREFIX_COUNT,
        "paired_game_count": EXPECTED_TEST_GAMES,
        "bootstrap_replicates": replicates,
        "bootstrap_seed": 20261110,
    }
    _finalize_audit_hashes(audit, (metrics_path, confusion_path, paired_path, readme_path))
    _write_json(audit_path, audit)
    print({"recovery_status": audit["recovery_status"], "metrics_rows": len(metric_rows),
           "confusion_matrix_rows": len(confusion_rows), "paired_rows": len(paired_rows),
           "target_rows_accessed": audit["target_access_rows"], "fit_refit_predict_performed": False})
    return audit


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute-recovery", action="store_true",
        help="read the 333 target rows and score the frozen existing predictions; requires scoped authorization",
    )
    parser.add_argument("--delivery-root", help="delivery root (defaults to TIMESERIES_RQ3_DELIVERY when executing)")
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    args = parser.parse_args(argv)
    if args.bootstrap_replicates < 100:
        parser.error("--bootstrap-replicates must be at least 100")
    if args.execute_recovery:
        run_authorized_recovery(delivery_root=args.delivery_root, replicates=args.bootstrap_replicates)
        return
    evidence, _validated = run_preflight()
    print(json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
