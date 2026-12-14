"""E7-only Test feature loading and post-prediction target access."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from e1_data import (
    CONTEXT_ALLOWLIST,
    CONTEXT_CATEGORICAL,
    CONTEXT_NUMERIC,
    E1Data,
    EVENTS_REL,
    LABELS_REL,
    _manifest_rows,
    _read_allowed_labels,
    _read_event_durations,
)
from e2_data import EVENT_REL, RUN_REL, _number, _read_events, _sha256
from e3_data import build_prefix_geometry_sequence
from e7_gate import reserve_once
from prefix_data import ROLE_JOINTS
from targets import encode_inside_outside, encode_zone


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_test_features_only(
    delivery_root: Path,
    split_directory: Path,
    train_validation: E1Data,
) -> tuple[E1Data, dict]:
    """Load approved Test membership/context/event metadata without target columns."""
    if train_validation.test_target_values_parsed != 0:
        raise ValueError("E7 feature loading requires target values to remain unopened")
    split_dir = Path(split_directory)
    test_path = split_dir / "test_manifest_v1.csv"
    train_rows, train_by_id = _manifest_rows(split_dir)
    # _manifest_rows intentionally reads only Train/Validation. Read Test identity
    # fields by named positions and never access zone/label/support columns here.
    test_records = []
    seen_pitches, seen_videos = set(), set()
    with test_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        headers = next(reader, None)
        if headers is None:
            raise ValueError("test_manifest_v1.csv has no header")
        positions = {name: index for index, name in enumerate(headers)}
        required = {"split", "pitch_uid", "video_id", "game_pk"}
        if not required.issubset(positions):
            raise ValueError("Test manifest is missing required membership columns")
        for row in reader:
            split, pitch, video, game = (row[positions[name]] for name in ("split", "pitch_uid", "video_id", "game_pk"))
            if split != "test" or not pitch or not video or not game:
                raise ValueError("Test manifest contains invalid membership fields")
            if pitch in seen_pitches or video in seen_videos or pitch in train_by_id:
                raise ValueError("Test manifest has duplicate or cross-split pitch/video IDs")
            seen_pitches.add(pitch)
            seen_videos.add(video)
            test_records.append({"split": "test", "pitch_uid": pitch, "video_id": video, "game_pk": game})
    if len(test_records) != 333 or len({row["game_pk"] for row in test_records}) != 13:
        raise ValueError("E7 Test membership differs from the approved 333-pitch/13-game split")
    train_games = {row["game_pk"] for row in train_rows}
    test_games = {row["game_pk"] for row in test_records}
    if train_games & test_games:
        raise ValueError("E7 Test and Train/Validation games overlap")

    test_by_id = {row["pitch_uid"]: row for row in test_records}
    labels_path = Path(delivery_root) / LABELS_REL
    context_fields = tuple(train_validation.context_features)
    missing_context_fields = tuple(train_validation.missing_context_features)
    if (not context_fields or not set(context_fields).issubset(CONTEXT_ALLOWLIST) or
        set(context_fields) & set(missing_context_fields) or
        set(context_fields) | set(missing_context_fields) != set(CONTEXT_ALLOWLIST)):
        raise ValueError("E7 requires the complete observed Train/Validation context schema from E1")
    with labels_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        headers = next(reader, None)
        if headers is None:
            raise ValueError("labels_context.csv has no header")
        positions = {name: index for index, name in enumerate(headers)}
        required = {"pitch_uid", "video_id", "game_pk", *context_fields}
        if not required.issubset(positions):
            missing = sorted(required - set(positions))
            raise ValueError(f"labels_context.csv lacks E7 observed Train/Validation context fields: {missing}")
        found = set()
        for row in reader:
            pitch = row[positions["pitch_uid"]]
            if pitch not in test_by_id:
                continue
            if pitch in found:
                raise ValueError("labels_context.csv has duplicate Test context rows")
            found.add(pitch)
            record = test_by_id[pitch]
            if row[positions["video_id"]] != record["video_id"] or row[positions["game_pk"]] != record["game_pk"]:
                raise ValueError("Test context identity differs from the approved manifest")
            context = {name: row[positions[name]] for name in context_fields}
            record["context"] = context
            record["numeric_context"] = {name: context[name] for name in CONTEXT_NUMERIC if name in context}
            record["categorical_context"] = {name: context[name] for name in CONTEXT_CATEGORICAL if name in context}
    if found != set(test_by_id):
        raise ValueError("Test pre-pitch context rows do not cover the fixed Test manifest")
    _event_rows, _duration_rows = _read_event_durations(Path(delivery_root) / EVENTS_REL, test_by_id)
    combined = E1Data(
        records=tuple(train_validation.records) + tuple(test_records),
        context_features=train_validation.context_features,
        missing_context_features=train_validation.missing_context_features,
        event_rows_found=train_validation.event_rows_found + _event_rows,
        duration_rows=train_validation.duration_rows + _duration_rows,
        test_target_values_parsed=0,
    )
    return combined, {
        "test_manifest_sha256": sha256_file(test_path),
        "test_feature_rows": len(test_records),
        "test_games": len(test_games),
        "test_targets_parsed": 0,
        "test_context_fields": list(context_fields),
        "test_context_missing_fields": list(missing_context_fields),
        "test_context_schema_source": "fixed E1 Train/Validation available feature schema",
        "test_labels_context_sha256": sha256_file(labels_path),
        "target_columns_accessed": False,
    }


def build_e7_sequence_records(delivery_root: Path, e2_records: Iterable[Mapping]) -> tuple[list[dict], list[dict]]:
    """Build exact PKH-to-FS E3/E4/E5 records for Train+Validation and Test."""
    rows = [dict(row) for row in e2_records if row.get("duration_sec") is not None]
    wanted = {str(row["pitch_uid"]) for row in rows}
    run_root = Path(delivery_root) / RUN_REL
    events = _read_events(run_root / EVENT_REL.name, wanted)
    built, audit_rows = [], []
    for base in rows:
        pitch = str(base["pitch_uid"])
        event = events[pitch]
        if event["video_id"] != base["video_id"] or event["game_id"] != str(base["game_pk"]):
            raise ValueError("E7 event membership differs from approved split identity")
        pkh = _number(event["pkh_idx"], field="pkh_idx", pitch_uid=pitch)
        fs = _number(event["fs_idx"], field="fs_idx", pitch_uid=pitch)
        pkh_frame = _number(event["pkh_frame"], field="pkh_frame", pitch_uid=pitch)
        fs_frame = _number(event["fs_frame"], field="fs_frame", pitch_uid=pitch)
        t_pkh = _number(event["t_pkh"], field="t_pkh", pitch_uid=pitch)
        t_fs = _number(event["t_fs"], field="t_fs", pitch_uid=pitch)
        onset = _number(event["onset_idx"], field="onset_idx", pitch_uid=pitch)
        if None in (pkh, fs, pkh_frame, fs_frame, t_pkh, t_fs):
            raise ValueError("E7 requires source PKH/FS event mapping for every eligible pitch")
        if any(int(value) != value for value in (pkh, fs, pkh_frame, fs_frame)):
            raise ValueError("E7 source PKH/FS indices and frames must be integer-valued")
        duration = float(t_fs - t_pkh)
        if duration <= 0 or abs(duration - float(base["duration_sec"])) > 1e-8:
            raise ValueError("E7 event duration differs from the audited source mapping")
        clean_path = run_root / "clean" / f"{base['video_id']}.npz"
        with np.load(clean_path, allow_pickle=False) as clean:
            raw, scores = clean["xy_raw"], clean["sc"]
            times, frames = clean["timestamps_sec"], clean["frame_indices"]
            method = str(clean["resample_method"].item())
            joints = tuple(clean["joint_names"].astype(str).tolist())
            throws, fps = str(clean["throws"].item()), float(clean["fps"].item())
        if method != "decimate_2" or joints != ROLE_JOINTS or throws != "R":
            raise ValueError("E7 raw-prefix provenance/schema differs from the audited contract")
        if not 0 <= int(pkh) < int(fs) < len(raw) or int(frames[int(pkh)]) != int(pkh_frame) or int(frames[int(fs)]) != int(fs_frame):
            raise ValueError("E7 event frames do not map to FS-cropped xy_raw indices")
        if abs(float(times[int(pkh)]) - float(t_pkh)) > 0.5 / fps + 1e-4 or abs(float(times[int(fs)]) - float(t_fs)) > 0.5 / fps + 1e-4:
            raise ValueError("E7 original event timestamps differ from clean-prefix timestamps")
        sequence = build_prefix_geometry_sequence(
            raw, scores, times, frames,
            metadata=base, event_pkh_idx=int(pkh), fs_idx=int(fs),
            event_onset_idx=None if onset is None else int(onset), duration_sec=duration,
            fps=fps, resample_method=method, joint_names=joints, throws=throws,
            expected_fs_frame=int(fs_frame), expected_fs_time_sec=float(t_fs),
            source_pkh_time_sec=float(t_pkh),
        )
        built.append(base | sequence)
        audit_rows.append({
            "split": base["split"], "pitch_uid": pitch, "game_pk": str(base["game_pk"]),
            "clean_npz_sha256": _sha256(clean_path), "pkh_idx": int(pkh), "fs_idx": int(fs),
            "pkh_frame": int(pkh_frame), "fs_frame": int(fs_frame), "duration_sec": duration,
            "prefix_length": int(sequence["prefix_length"]), "normalization_source": sequence["prefix_scale_source"],
        })
    return built, audit_rows


def read_test_targets_after_predictions(
    delivery_root: Path,
    test_records: Iterable[Mapping],
    predictions_path: Path,
    expected_predictions_sha256: str,
    access_marker_path: Path,
) -> tuple[dict[str, dict], dict]:
    """Read Test targets only after a persisted, hash-verified prediction artifact exists."""
    prediction_path = Path(predictions_path)
    if not prediction_path.is_file() or sha256_file(prediction_path) != expected_predictions_sha256:
        raise RuntimeError("E7 cannot open Test targets before the prediction artifact is persisted and hash-verified")
    test_rows = [dict(row) for row in test_records]
    records = {str(row["pitch_uid"]): row for row in test_rows}
    if len(records) != len(test_rows):
        raise ValueError("E7 Test sequence contains duplicate pitch IDs")
    prediction_ids = set()
    condition_pitch_ids = set()
    with prediction_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"stage", "model_id", "input_code", "target", "pitch_uid", "game_pk", "predicted_label"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames) or "y_true" in reader.fieldnames:
            raise ValueError("E7 prediction artifact has missing fields or contains Test target values")
        for row in reader:
            pitch = row["pitch_uid"]
            if pitch not in records or row["game_pk"] != str(records[pitch]["game_pk"]):
                raise ValueError("E7 prediction artifact contains a pitch/game outside the approved Test manifest")
            condition_key = (row["stage"], row["model_id"], row["input_code"], row["target"], pitch)
            if condition_key in condition_pitch_ids:
                raise ValueError("E7 prediction artifact contains duplicate condition/pitch predictions")
            condition_pitch_ids.add(condition_key)
            prediction_ids.add(pitch)
    if prediction_ids != set(records):
        raise ValueError("E7 must persist at least one prediction for every fixed Test pitch before reading targets")
    marker = Path(access_marker_path)
    try:
        reserve_once(marker, {
        "stage": "E7", "prediction_sha256": expected_predictions_sha256,
        "target_access_started_after_predictions": True,
        })
    except FileExistsError as exc:
        raise RuntimeError("E7 Test target access marker already exists; repeated label access is prohibited") from exc
    path = Path(delivery_root) / LABELS_REL
    wanted = set(records)
    targets = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        headers = next(reader, None)
        if headers is None:
            raise ValueError("labels_context.csv has no header")
        positions = {name: index for index, name in enumerate(headers)}
        required = {"pitch_uid", "video_id", "game_pk", "zone_source_raw", "zone_id", "field_status"}
        if not required.issubset(positions):
            raise ValueError("labels_context.csv lacks the fixed Test target fields")
        for row in reader:
            pitch = row[positions["pitch_uid"]]
            if pitch not in wanted:
                continue
            if pitch in targets:
                raise ValueError("labels_context.csv has duplicate Test target rows")
            record = records[pitch]
            if row[positions["video_id"]] != record["video_id"] or row[positions["game_pk"]] != str(record["game_pk"]):
                raise ValueError("Test target identity differs from the approved manifest")
            if row[positions["field_status"]] != "observed":
                raise ValueError("E7 Test target is not marked observed")
            raw_zone, zone = int(row[positions["zone_source_raw"]]), int(row[positions["zone_id"]])
            encoded = encode_zone(raw_zone)
            if zone != encoded:
                raise ValueError("E7 Test target zone mapping is inconsistent")
            targets[pitch] = {"zone_id": encoded, "outside": encode_inside_outside(raw_zone)}
    if set(targets) != wanted:
        raise ValueError("E7 Test targets do not cover the fixed 333-pitch manifest")
    return targets, {
        "test_targets_parsed_after_prediction_sha256": expected_predictions_sha256,
        "test_target_count": len(targets),
        "test_target_values_parsed": len(targets),
        "test_class_support_computed": True,
    }
