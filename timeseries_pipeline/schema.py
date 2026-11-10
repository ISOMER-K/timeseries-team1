"""Read-only input schema and keypoint validation.

The contract preserves unknown metadata fields and does not infer a game key.
Legacy sources can pass metadata validation while being blocked later at the
game-split gate when pitch_uid/game_pk are absent.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import date
from pathlib import Path


REQUIRED_COLUMNS = ("video_id", "pitcher", "date", "keypoint_file", "fps")
COCO17 = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
TARGET_COLUMNS = ("zone_num", "zone_id", "zone_source_raw", "zone_source", "target_zone_class", "target_zone_lr", "zone")
SAFE_SOURCE_COLUMNS = set(REQUIRED_COLUMNS) | {
    "pitch", "pitch_type", "season", "pitch_uid", "game_pk", "pitcher_id", "pitcher_mlbam_id",
    "status", "throwing_hand", "throwing_arm", "source_fps", "original_frame_count",
    "source_frame_count", "raw_frame_count", "processed_frame_count", "frame_step",
    "timestamp_source", "time_base_num", "time_base_den", "width", "height", "camera_view",
    "camera_view_source", "segment_start_frame", "segment_end_frame", "segment_duration_seconds",
    "segment_valid_ratio", "segment_quality_score", "segment_competing_quality_score",
    "scene_cut_count", "pose_quality_status", "pose_valid_ratio", "pose_valid_keypoint_ratio",
    "pose_confident_frame_ratio", "throwing_arm_missing_ratio",
    "group_key", "group_key_source", "identity_method", "identity_evidence_json",
    "balls", "strikes", "outs_when_up", "inning", "on_1b", "on_2b", "on_3b",
    "home_score", "away_score", "bat_score", "fld_score", "stand", "p_throws",
    "inning_topbot", "at_bat_number", "pitch_number", "batter_mlbam_id",
}


class InputSchemaError(ValueError):
    """Input manifest or pose file violates the documented contract."""


def resolve_manifest(source: str | Path) -> tuple[Path, Path]:
    path = Path(source).expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() != ".csv":
            raise InputSchemaError("input must be a manifest CSV or a directory containing one")
        return path, path.parent
    if not path.is_dir():
        raise InputSchemaError(f"input does not exist: {path}")
    candidates = [path / name for name in ("manifest.csv", "clip_manifest.csv") if (path / name).is_file()]
    if len(candidates) != 1:
        raise InputSchemaError("input directory must contain exactly one of manifest.csv or clip_manifest.csv")
    return candidates[0], path


def _nonempty(row: dict[str, str], field: str, row_number: int) -> str:
    value = (row.get(field) or "").strip()
    if not value:
        raise InputSchemaError(f"row {row_number}: {field} must not be empty")
    return value


def _normalize_joint_name(value: object) -> str:
    name = str(value).strip().lower().replace(" ", "_")
    if name.startswith("l_"):
        return "left_" + name[2:]
    if name.startswith("r_"):
        return "right_" + name[2:]
    return name


def validate_pose(path: Path) -> dict:
    try:
        import numpy as np
    except ImportError as exc:
        raise InputSchemaError("numpy is required to validate keypoint NPZ inputs") from exc
    try:
        with np.load(path, allow_pickle=False) as archive:
            required = {"keypoints_xy", "keypoint_scores", "timestamps_sec", "frame_indices", "keypoint_names"}
            missing = sorted(required - set(archive.files))
            if missing:
                raise InputSchemaError(f"{path.name}: missing NPZ arrays {missing}")
            xy = archive["keypoints_xy"]
            scores = archive["keypoint_scores"]
            times = archive["timestamps_sec"]
            indices = archive["frame_indices"]
            names = archive["keypoint_names"]
            if xy.ndim != 3 or xy.shape[1:] != (17, 2) or xy.shape[0] < 1:
                raise InputSchemaError(f"{path.name}: keypoints_xy must have shape (T>=1, 17, 2), got {xy.shape}")
            n = xy.shape[0]
            if scores.shape != (n, 17) or times.shape != (n,) or indices.shape != (n,) or names.shape != (17,):
                raise InputSchemaError(f"{path.name}: keypoint arrays do not share the required frame/joint dimensions")
            if not all(np.issubdtype(a.dtype, np.number) for a in (xy, scores, times, indices)):
                raise InputSchemaError(f"{path.name}: coordinates, scores, timestamps, and frame indices must be numeric")
            # NaN is the established missing-marker representation in the
            # preprocessing pipeline; preserve it for downstream masks and
            # interpolation. Infinite coordinates/confidences are malformed.
            for name, values in (("keypoints_xy", xy), ("keypoint_scores", scores)):
                if np.isinf(values).any():
                    raise InputSchemaError(f"{path.name}: {name} contains infinite values")
            if not np.isfinite(times).all() or (n > 1 and not (np.diff(times) > 0).all()):
                raise InputSchemaError(f"{path.name}: timestamps_sec must be finite and strictly increasing")
            if not np.isfinite(indices).all() or (n > 1 and not (np.diff(indices) > 0).all()):
                raise InputSchemaError(f"{path.name}: frame_indices must be finite and strictly increasing")
            joint_names = [_normalize_joint_name(value) for value in names.tolist()]
            if joint_names != list(COCO17):
                raise InputSchemaError(f"{path.name}: keypoint_names must use the documented COCO-17 joint order")
            return {"frames": int(n), "joints": 17, "timestamp_start": float(times[0]),
                    "timestamp_end": float(times[-1])}
    except InputSchemaError:
        raise
    except (OSError, ValueError, KeyError) as exc:
        raise InputSchemaError(f"cannot read keypoint file {path}: {exc}") from exc


def _cohort_match(row: dict[str, str], cohort: dict, season: int, pitch_type: str) -> bool:
    if cohort["player_name"] is not None and row["pitcher"] != cohort["player_name"]:
        return False
    if cohort["player_id"] is not None:
        player_id = (row.get("pitcher_mlbam_id") or row.get("pitcher_id") or "").strip()
        if not player_id or player_id != str(cohort["player_id"]):
            return False
    if cohort["seasons"] is not None and season not in cohort["seasons"]:
        return False
    if cohort["pitch_types"] is not None and pitch_type not in cohort["pitch_types"]:
        return False
    return True


def inspect_manifest(source: str | Path, cohort: dict, *, validate_npz_files: bool = True) -> dict:
    manifest, root = resolve_manifest(source)
    try:
        with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            fields = next(reader, [])
            missing = [key for key in REQUIRED_COLUMNS if key not in fields]
            if missing:
                raise InputSchemaError(f"manifest missing required columns: {missing}")
            if "pitch" not in fields and "pitch_type" not in fields:
                raise InputSchemaError("manifest must include pitch or pitch_type")
            positions = {name: index for index, name in enumerate(fields)}
            rows: list[dict[str, str]] = []
            seen_video: set[str] = set()
            selected: list[dict[str, str]] = []
            pose_info: dict[str, dict] = {}
            for row_number, values in enumerate(reader, start=2):
                if len(values) != len(fields):
                    raise InputSchemaError(f"row {row_number}: field count does not match manifest header")
                # Only access allow-listed metadata cells here. Target columns are
                # deliberately not indexed during general input validation.
                row = {key: (values[index] or "").strip() for key, index in positions.items()
                       if key in SAFE_SOURCE_COLUMNS}
                video_id = _nonempty(row, "video_id", row_number)
                if video_id in seen_video:
                    raise InputSchemaError(f"row {row_number}: duplicate video_id {video_id}")
                seen_video.add(video_id)
                pitcher = _nonempty(row, "pitcher", row_number)
                date_text = _nonempty(row, "date", row_number)
                try:
                    parsed_date = date.fromisoformat(date_text[:10])
                except ValueError as exc:
                    raise InputSchemaError(f"row {row_number}: date must start with YYYY-MM-DD") from exc
                pitch = (row.get("pitch") or row.get("pitch_type") or "").strip().upper()
                if not pitch:
                    raise InputSchemaError(f"row {row_number}: pitch/pitch_type must not be empty")
                if row.get("pitch") and row.get("pitch_type") and row["pitch"].strip().upper() != row["pitch_type"].strip().upper():
                    raise InputSchemaError(f"row {row_number}: pitch conflicts with pitch_type")
                try:
                    fps = float(_nonempty(row, "fps", row_number))
                except ValueError as exc:
                    raise InputSchemaError(f"row {row_number}: fps must be numeric") from exc
                if not math.isfinite(fps) or fps <= 0:
                    raise InputSchemaError(f"row {row_number}: fps must be finite and positive")
                season_text = row.get("season", "")
                if season_text:
                    try:
                        season = int(season_text)
                    except ValueError as exc:
                        raise InputSchemaError(f"row {row_number}: season must be an integer") from exc
                    if season != parsed_date.year:
                        raise InputSchemaError(f"row {row_number}: season conflicts with date year")
                    season_source = "manifest"
                else:
                    season = parsed_date.year
                    season_source = "date_year_inferred"
                row["season"] = str(season)
                row["pitch_type"] = pitch
                row["season_source"] = season_source
                rows.append(row)
                if not _cohort_match(row, cohort, season, pitch):
                    continue
                keypoint_file = _nonempty(row, "keypoint_file", row_number)
                pose_path = Path(keypoint_file)
                if not pose_path.is_absolute():
                    pose_path = root / pose_path
                pose_path = pose_path.resolve()
                if not pose_path.is_file():
                    raise InputSchemaError(f"row {row_number}: keypoint file not found: {pose_path}")
                if validate_npz_files:
                    pose_info[video_id] = validate_pose(pose_path)
                else:
                    pose_info[video_id] = {"validated": False}
                row["_resolved_keypoint_file"] = str(pose_path)
                row["_row_number"] = str(row_number)
                selected.append(row)
    except OSError as exc:
        raise InputSchemaError(f"cannot read manifest {manifest}: {exc}") from exc
    if not rows:
        raise InputSchemaError("manifest contains no rows")
    if not selected:
        raise InputSchemaError("cohort filters select no rows")

    input_pitch_id_count = sum(bool(row.get("pitch_uid")) for row in selected)
    input_game_count = sum(bool(row.get("game_pk")) for row in selected)
    identity_issues: list[str] = []
    pitch_games: dict[str, set[str]] = {}
    verified_game_rows = 0
    evidence_failures: list[str] = []
    for row in selected:
        pitch_uid = row.get("pitch_uid", "")
        game_pk = row.get("game_pk", "")
        if pitch_uid and game_pk:
            pitch_games.setdefault(pitch_uid, set()).add(game_pk)
        source = row.get("group_key_source", "").strip().lower()
        method = row.get("identity_method", "").strip()
        evidence = row.get("identity_evidence_json", "").strip()
        try:
            evidence_value = json.loads(evidence) if evidence else None
        except ValueError:
            evidence_value = None
        if game_pk and source == "game_pk" and method and isinstance(evidence_value, (dict, list)) and bool(evidence_value):
            verified_game_rows += 1
        else:
            evidence_failures.append(pitch_uid or row.get("video_id", "unknown"))
    conflicts = sorted(key for key, games in pitch_games.items() if len(games) > 1)
    if conflicts:
        identity_issues.append(f"pitch_uid maps to multiple game_pk values: {conflicts[:5]}")
    if evidence_failures:
        identity_issues.append("game_pk provenance requires group_key_source='game_pk', identity_method, and non-empty identity_evidence_json; first rows: "
                                + str(evidence_failures[:5]))

    input_hashes = {"manifest": _sha256(manifest)}
    for row in selected:
        input_hashes[f"keypoint:{row['video_id']}"] = _sha256(Path(row["_resolved_keypoint_file"]))
    return {
        "manifest_path": str(manifest), "input_root": str(root), "fields": fields,
        "rows_in_manifest": len(rows), "rows_selected": len(selected),
        "selected_rows": selected, "all_rows": rows, "pose_info": pose_info,
        "input_hashes": input_hashes,
        "group_identity": {
            "pitch_uid_column_present": "pitch_uid" in fields,
            "game_pk_column_present": "game_pk" in fields,
            "selected_rows_with_pitch_uid": input_pitch_id_count,
            "selected_rows_with_game_pk": input_game_count,
            "selected_rows_with_game_pk_provenance": verified_game_rows,
            "selected_rows": len(selected), "issues": identity_issues,
        },
    }


def read_split_ids(path: str | Path) -> dict[str, str]:
    result: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        if not {"pitch_uid", "game_pk"} <= fields:
            raise InputSchemaError(f"split ID manifest {path} requires pitch_uid and game_pk")
        for row in reader:
            pitch_uid = (row.get("pitch_uid") or "").strip()
            game_pk = (row.get("game_pk") or "").strip()
            if not pitch_uid or not game_pk or pitch_uid in result:
                raise InputSchemaError(f"split ID manifest {path} has empty or duplicate pitch_uid/game_pk")
            result[pitch_uid] = game_pk
    return result


def extract_scoped_zone_targets(source: str | Path, requested: dict[str, str]) -> dict:
    """Read zone target cells only for pitch IDs in the already-frozen split scope."""
    manifest, _ = resolve_manifest(source)
    aggregated: dict[str, dict[str, set[str] | set[str]]] = {}
    selected_assets: dict[str, set[str]] = {}
    try:
        with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            fields = next(reader, [])
            positions = {name: index for index, name in enumerate(fields)}
            required = {"pitch_uid", "game_pk", "video_id"}
            if not required <= set(positions):
                raise InputSchemaError(f"target source requires columns {sorted(required)}")
            target_fields = [name for name in TARGET_COLUMNS if name in positions]
            if not target_fields:
                raise InputSchemaError("target source has no recognized zone label column")
            status_fields = [name for name in ("field_status", "target_status", "zone_status") if name in positions]
            value_fields = target_fields + status_fields
            for values in reader:
                if len(values) != len(fields):
                    raise InputSchemaError("target source contains a row whose field count differs from the header")
                # Identity is checked first. Rows outside this stage's split have
                # their label columns left untouched and unparsed by this code.
                pitch_uid = (values[positions["pitch_uid"]] or "").strip()
                if pitch_uid not in requested:
                    continue
                game_pk = (values[positions["game_pk"]] or "").strip()
                video_id = (values[positions["video_id"]] or "").strip()
                if game_pk != requested[pitch_uid] or not video_id:
                    raise InputSchemaError(f"target identity mismatch for pitch_uid {pitch_uid}")
                bucket = aggregated.setdefault(pitch_uid, {field: set() for field in value_fields})
                selected_assets.setdefault(pitch_uid, set()).add(video_id)
                for field in value_fields:
                    value = (values[positions[field]] or "").strip()
                    if value:
                        bucket[field].add(value)
    except OSError as exc:
        raise InputSchemaError(f"cannot read scoped target data from {manifest}: {exc}") from exc
    missing = sorted(set(requested) - set(aggregated))
    if missing:
        raise InputSchemaError(f"no target source rows found for scoped pitch IDs: {missing[:5]}")
    records = []
    for pitch_uid in sorted(requested):
        values = aggregated[pitch_uid]
        conflicts = {field: sorted(items) for field, items in values.items() if len(items) > 1}
        if conflicts:
            raise InputSchemaError(f"multiple video assets disagree on target values for {pitch_uid}: {conflicts}")
        record = {"pitch_uid": pitch_uid, "game_pk": requested[pitch_uid],
                  "source_video_ids_json": json.dumps(sorted(selected_assets[pitch_uid]))}
        for field in value_fields:
            record[field] = next(iter(values[field]), "")
        records.append(record)
    return {"fields": ["pitch_uid", "game_pk", "source_video_ids_json", *value_fields],
            "records": records, "target_fields": target_fields,
            "missing_target_values": sum(not any(record.get(field) for field in target_fields) for record in records),
            "pitch_count": len(records), "asset_count": sum(len(values) for values in selected_assets.values())}


def write_scoped_targets(path: str | Path, payload: dict) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=payload["fields"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(payload["records"])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
