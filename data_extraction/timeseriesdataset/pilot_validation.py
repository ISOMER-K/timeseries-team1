"""Helpers for a bounded, reproducible MLB 2D-pose validation pilot.

This module only handles pilot selection, source verification, QC annotations,
and viewer/report inputs. It does not load inference models or initiate network
requests. Video downloads and model inference remain explicit operations in the
existing extraction pipeline.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


MAX_PILOT_VIDEOS = 20
_FASTBALL = {"FF", "FA", "FC", "SI", "FT"}
_BREAKING = {"CU", "CS", "KC", "SL", "ST", "SV", "SC"}
_OFFSPEED = {"CH", "EP", "FS", "FO", "KN"}
_COCO_JOINTS = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}


def _present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    try:
        return not bool(np.asarray(value).size == 0 or np.asarray(value).ndim == 0 and np.asarray(value).item() is None)
    except (TypeError, ValueError):
        return True


def _pitch_family(value: Any) -> str:
    code = str(value or "").strip().upper()
    if code in _FASTBALL:
        return "fastball"
    if code in _BREAKING:
        return "breaking"
    if code in _OFFSPEED:
        return "offspeed"
    return "unknown"


def _allocate_family_quotas(limit: int) -> dict[str, int]:
    weights = (("fastball", 0.35), ("breaking", 0.35), ("offspeed", 0.30))
    quotas = {name: int(math.floor(limit * weight)) for name, weight in weights}
    remainder = limit - sum(quotas.values())
    order = sorted(weights, key=lambda item: (-(limit * item[1] - quotas[item[0]]), item[0]))
    for name, _ in order[:remainder]:
        quotas[name] += 1
    return quotas


def select_pilot_videos(
    pitches: Iterable[Mapping[str, Any]],
    video_assets: Iterable[Mapping[str, Any]],
    *,
    limit: int = MAX_PILOT_VIDEOS,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Select at most 20 videos with deterministic hand/type/player/game spread.

    The selector prefers distinct pitchers and games, balances known R/L hands,
    and spreads fastball/breaking/offspeed pitch families. Unavailable metadata
    remains unknown; it is never imputed. Rows without a video ID or HTTP(S)
    source URL are not extraction candidates.
    """
    limit = int(limit)
    if limit < 0 or limit > MAX_PILOT_VIDEOS:
        raise ValueError(f"Pilot limit must be between 0 and {MAX_PILOT_VIDEOS}.")
    if limit == 0:
        return []

    pitches_by_uid: dict[str, dict[str, Any]] = {}
    for source in pitches:
        row = dict(source)
        uid = str(row.get("pitch_uid") or "").strip()
        if uid:
            pitches_by_uid.setdefault(uid, row)

    candidates: dict[str, dict[str, Any]] = {}
    for source_asset in video_assets:
        asset = dict(source_asset)
        asset_id = str(asset.get("video_asset_id") or "").strip()
        url = str(asset.get("source_url") or asset.get("resolved_url") or "").strip()
        uid = str(asset.get("pitch_uid") or "").strip()
        parsed_scheme = url.partition(":")[0].casefold()
        if not asset_id or not uid or parsed_scheme not in {"http", "https"} or uid not in pitches_by_uid:
            continue
        pitch = pitches_by_uid[uid]
        pitch_type = pitch.get("pitch_type_normalized") or pitch.get("pitch_type_raw")
        candidate = {**pitch, **asset}
        candidate["pitch_uid"] = uid
        candidate["source_url"] = url
        candidate["pitcher_hand"] = str(pitch.get("p_throws") or "unknown").upper()
        candidate["pitch_type"] = str(pitch_type or "unknown").upper()
        candidate["pitch_family"] = _pitch_family(pitch_type)
        # Conflicting duplicate video IDs are removed instead of guessed.
        existing = candidates.get(asset_id)
        if existing is not None and (
            existing.get("pitch_uid") != uid or existing.get("source_url") != url
        ):
            candidates.pop(asset_id, None)
            continue
        if asset_id not in candidates:
            candidates[asset_id] = candidate

    rows = sorted(candidates.values(), key=lambda row: str(row["video_asset_id"]))
    target_hands = {"R": (limit + 1) // 2, "L": limit // 2}
    target_families = _allocate_family_quotas(limit)
    selected: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    used_pitchers: set[str] = set()
    used_games: set[str] = set()
    used_types: set[str] = set()
    used_seasons: set[str] = set()

    while len(selected) < min(limit, len(rows)):
        remaining = [row for row in rows if row not in selected]
        if not remaining:
            break
        hand_eligible = [
            row for row in remaining
            if row["pitcher_hand"] in target_hands
            and counts[f"hand:{row['pitcher_hand']}"] < target_hands[row["pitcher_hand"]]
        ]
        if hand_eligible:
            eligible = hand_eligible
        else:
            eligible = remaining
        family_eligible = [
            row for row in eligible
            if row["pitch_family"] in target_families
            and counts[f"family:{row['pitch_family']}"] < target_families[row["pitch_family"]]
        ]
        joint_eligible = [
            row for row in family_eligible
            if row["pitcher_hand"] in target_hands
            and counts[f"hand:{row['pitcher_hand']}"] < target_hands[row["pitcher_hand"]]
        ]
        if joint_eligible:
            eligible = joint_eligible
        elif family_eligible:
            eligible = family_eligible
        elif hand_eligible:
            eligible = hand_eligible

        def rank(row: Mapping[str, Any]) -> tuple[int, str]:
            hand = str(row["pitcher_hand"])
            family = str(row["pitch_family"])
            pitcher = str(row.get("pitcher_mlbam_id") or "")
            game = str(row.get("game_pk") or "")
            pitch_type = str(row["pitch_type"])
            season = str(row.get("season") or "")
            score = 0
            score += 20 if pitcher and pitcher not in used_pitchers else 0
            score += 12 if game and game not in used_games else 0
            score += 5 if pitch_type != "unknown" and pitch_type not in used_types else 0
            score += 3 if season and season not in used_seasons else 0
            score += 2 if counts[f"hand:{hand}"] < target_hands.get(hand, 0) else 0
            score += 2 if counts[f"family:{family}"] < target_families.get(family, 0) else 0
            tie = hashlib.sha256(f"{seed}|{row['video_asset_id']}".encode("utf-8")).hexdigest()
            return score, tie

        chosen = max(eligible, key=rank)
        selected.append(chosen)
        counts[f"hand:{chosen['pitcher_hand']}"] += 1
        counts[f"family:{chosen['pitch_family']}"] += 1
        if chosen.get("pitcher_mlbam_id"):
            used_pitchers.add(str(chosen["pitcher_mlbam_id"]))
        if chosen.get("game_pk"):
            used_games.add(str(chosen["game_pk"]))
        if chosen["pitch_type"] != "unknown":
            used_types.add(str(chosen["pitch_type"]))
        if chosen.get("season"):
            used_seasons.add(str(chosen["season"]))
    return selected


def inspect_cached_video(
    row: Mapping[str, Any],
    *,
    video_id: str,
    cache_path: str | Path,
) -> dict[str, Any]:
    """Verify sidecar SHA-256 and decode source timing through EOF."""
    from .raw_dataset_support import SourceVideoReader, source_file_provenance

    path = Path(cache_path)
    sidecar_path = path.with_suffix(".json")
    base = {
        "video_asset_id": row.get("video_asset_id"),
        "video_id": str(video_id),
        "pitch_uid": row.get("pitch_uid"),
        "game_pk": row.get("game_pk"),
        "pitcher_mlbam_id": row.get("pitcher_mlbam_id"),
        "pitcher_hand": row.get("pitcher_hand") or row.get("p_throws") or "unknown",
        "pitch_type": row.get("pitch_type") or row.get("pitch_type_normalized") or "unknown",
        "season": row.get("season"),
        "source_url": row.get("source_url") or row.get("resolved_url"),
        "cache_path": str(path),
        "download_completed_at_utc": None,
        "sha256": None,
        "file_bytes": None,
        "duration_seconds": None,
        "fps": None,
        "width_px": None,
        "height_px": None,
        "frame_count_declared": None,
        "frame_count_decoded": None,
        "pts_first": None,
        "pts_last": None,
        "time_base_num": None,
        "time_base_den": None,
        "pts_valid": False,
        "sidecar_sha256_valid": False,
        "status": "cache_missing",
        "error": None,
    }
    if not path.is_file() or not sidecar_path.is_file():
        base["error"] = "MP4 or provenance sidecar is missing."
        return base

    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        observed = source_file_provenance(path, resolved_url=sidecar.get("resolved_video_url", ""))
        sidecar_hash = str(sidecar.get("video_sha256") or "")
        if not sidecar_hash or observed["video_sha256"] != sidecar_hash:
            base.update({
                "sha256": observed["video_sha256"],
                "file_bytes": observed["video_bytes"],
                "status": "hash_mismatch",
                "error": "Sidecar SHA-256 does not match the cached MP4.",
            })
            return base
        completed = datetime.fromtimestamp(sidecar_path.stat().st_mtime, tz=timezone.utc)
        base.update({
            "download_completed_at_utc": completed.isoformat().replace("+00:00", "Z"),
            "sha256": observed["video_sha256"],
            "file_bytes": observed["video_bytes"],
            "sidecar_sha256_valid": True,
        })
        pts: list[int] = []
        times: list[float] = []
        with SourceVideoReader(path) as reader:
            metadata = dict(reader.metadata)
            for frame in reader.iter_frames():
                pts.append(int(frame["pts"]))
                times.append(float(frame["timestamp_sec"]))
            if not pts:
                raise ValueError("Video decoded no source frames.")
            if any(right <= left for left, right in zip(pts, pts[1:])):
                raise ValueError("Source PTS is not strictly increasing.")
        deltas = np.diff(np.asarray(times, dtype=np.float64))
        positive = deltas[np.isfinite(deltas) & (deltas > 0)]
        frame_duration = float(np.median(positive)) if len(positive) else 0.0
        base.update({
            "duration_seconds": max(0.0, times[-1] - times[0]) + frame_duration,
            "fps": metadata.get("fps"),
            "width_px": metadata.get("width"),
            "height_px": metadata.get("height"),
            "frame_count_declared": metadata.get("declared_frame_count"),
            "frame_count_decoded": len(pts),
            "pts_first": pts[0],
            "pts_last": pts[-1],
            "time_base_num": metadata.get("time_base_num"),
            "time_base_den": metadata.get("time_base_den"),
            "pts_valid": True,
            "codec_name": metadata.get("codec_name"),
            "decode_backend": metadata.get("decoder_backend"),
            "status": "verified",
        })
        return base
    except Exception as exc:
        base["status"] = "decode_failed"
        base["error"] = f"{type(exc).__name__}: {exc}"
        return base


def _scalar(payload: Mapping[str, Any], name: str, default: Any = None) -> Any:
    if name not in payload:
        return default
    value = np.asarray(payload[name])
    if value.ndim == 0:
        result = value.item()
        if isinstance(result, np.generic):
            result = result.item()
        if isinstance(result, float) and not math.isfinite(result):
            return None
        return result
    return value.tolist()


def _reason_list(value: Any) -> list[str]:
    if value is None:
        return []
    values = np.asarray(value).reshape(-1).tolist()
    return [str(item) for item in values if str(item).strip() and str(item).casefold() not in {"none", "nan"}]


def _is_true(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value or "").strip().casefold() in {"true", "1", "yes"}


def _pose_metrics(raw: Mapping[str, Any]) -> dict[str, Any]:
    xy = np.asarray(raw.get("keypoints_xy", np.empty((0, 17, 2))), dtype=np.float64)
    scores = np.asarray(raw.get("keypoint_scores", np.empty((0, 17))), dtype=np.float64)
    if xy.ndim != 3 or xy.shape[1:] != (17, 2) or scores.shape != xy.shape[:2] or not len(xy):
        return {"raw_frame_count": int(len(xy)) if xy.ndim else 0, "pose_metrics_available": False}
    threshold = float(_scalar(raw, "keypoint_confidence_threshold", 0.30) or 0.30)
    finite = np.isfinite(xy).all(axis=2) & np.isfinite(scores)
    visible = finite & (scores >= threshold)
    resolution = np.asarray(raw.get("resolution", [0, 0]), dtype=np.float64).reshape(-1)
    out_of_bounds_ratio = None
    if resolution.size >= 2 and resolution[0] > 0 and resolution[1] > 0:
        in_bounds = (xy[:, :, 0] >= 0) & (xy[:, :, 0] < resolution[0]) & (xy[:, :, 1] >= 0) & (xy[:, :, 1] < resolution[1])
        measured = finite
        out_of_bounds_ratio = float((measured & ~in_bounds).sum() / max(int(measured.sum()), 1))
        visible &= in_bounds

    def joint_ratio(index: int) -> float:
        return float(visible[:, index].mean())

    def chain_ratio(indices: Sequence[int]) -> float:
        return float(visible[:, list(indices)].all(axis=1).mean())

    return {
        "raw_frame_count": int(len(xy)),
        "pose_metrics_available": True,
        "mean_keypoint_confidence": float(np.mean(scores[finite])) if finite.any() else None,
        "pose_valid_keypoint_ratio": float(visible.mean()),
        "left_shoulder_valid_ratio": joint_ratio(5),
        "right_shoulder_valid_ratio": joint_ratio(6),
        "left_elbow_valid_ratio": joint_ratio(7),
        "right_elbow_valid_ratio": joint_ratio(8),
        "left_wrist_valid_ratio": joint_ratio(9),
        "right_wrist_valid_ratio": joint_ratio(10),
        "left_hip_valid_ratio": joint_ratio(11),
        "right_hip_valid_ratio": joint_ratio(12),
        "left_knee_valid_ratio": joint_ratio(13),
        "right_knee_valid_ratio": joint_ratio(14),
        "left_ankle_valid_ratio": joint_ratio(15),
        "right_ankle_valid_ratio": joint_ratio(16),
        "left_arm_triplet_valid_ratio": chain_ratio((5, 7, 9)),
        "right_arm_triplet_valid_ratio": chain_ratio((6, 8, 10)),
        "left_lower_body_triplet_valid_ratio": chain_ratio((11, 13, 15)),
        "right_lower_body_triplet_valid_ratio": chain_ratio((12, 14, 16)),
        "out_of_bounds_joint_ratio": out_of_bounds_ratio,
    }


def build_annotation_rows(
    pilot_rows: Iterable[Mapping[str, Any]],
    *,
    extraction_rows: Iterable[Mapping[str, Any]] = (),
    raw_payloads: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Create review-ready rows without inventing a human label or reviewer."""
    extraction_by_id = {str(row.get("video_id")): dict(row) for row in extraction_rows if row.get("video_id")}
    raw_payloads = raw_payloads or {}
    annotations = []
    for item in pilot_rows:
        row = dict(item)
        video_id = str(row.get("video_id") or "")
        extraction = extraction_by_id.get(video_id, {})
        raw = raw_payloads.get(video_id)
        reasons: list[str] = []
        metrics: dict[str, Any] = {"raw_frame_count": 0, "pose_metrics_available": False}
        if raw is None:
            reasons.append("pose_artifact_missing")
        else:
            metrics = _pose_metrics(raw)
            reasons.extend(_reason_list(raw.get("review_reasons")))
            if bool(_scalar(raw, "segment_review_required", False)):
                reasons.append("segment_selection_requires_review")
        raw_pts = np.asarray(raw.get("pts", [])) if raw is not None else np.asarray([])
        raw_pts_monotonic = bool(
            raw_pts.ndim == 1
            and raw_pts.size > 0
            and np.issubdtype(raw_pts.dtype, np.number)
            and np.isfinite(raw_pts).all()
            and (raw_pts.size < 2 or np.all(np.diff(raw_pts) > 0))
        )
        cache_pts_verified = _is_true(row.get("pts_valid")) and _is_true(row.get("sidecar_sha256_valid"))
        extraction_succeeded = extraction.get("status") in {"success", "complete", "checkpoint_reused"}
        extraction_succeeded = extraction_succeeded or _is_true(extraction.get("extraction_complete"))
        if not extraction_succeeded:
            reasons.append("extraction_not_confirmed_successful")
        reasons.extend((
            "manual_pitcher_identity_review_pending",
            "manual_left_right_joint_review_pending",
            "manual_camera_cut_and_pitch_coverage_review_pending",
        ))
        annotation = {
            "annotation_version": "pilot_qc_annotation_v2",
            "video_asset_id": row.get("video_asset_id"),
            "video_id": video_id or None,
            "pitch_uid": row.get("pitch_uid"),
            "game_pk": row.get("game_pk"),
            "pitcher_mlbam_id": row.get("pitcher_mlbam_id"),
            "pitcher_hand": row.get("pitcher_hand") or row.get("p_throws") or "unknown",
            "pitch_type": row.get("pitch_type") or row.get("pitch_type_normalized") or "unknown",
            "season": row.get("season"),
            "camera_view": row.get("camera_view") or "unknown",
            "pitcher_selection_correct": None,
            "pose_belongs_to_selected_person": None,
            "playback_sync_correct": None,
            "pitcher_track_continuous": None,
            "left_right_joint_mapping_correct": None,
            "shot_boundary_correct": None,
            "pitch_coverage_complete": None,
            "critical_joint_localization_acceptable": None,
            "evaluation_split": "development",
            "tracking_risk": "unknown",
            "pose_quality": "unknown",
            "keypoint_ground_truth": [],
            "qc_status": "review",
            "review_status": "unreviewed",
            "reviewer": None,
            "review_timestamp_utc": None,
            "review_notes": None,
            "automated_review_reasons": sorted(set(reasons)),
            "source_fps": _scalar(raw, "original_fps") if raw is not None else None,
            "source_frame_count": _scalar(raw, "original_frame_count") if raw is not None else None,
            "source_pts_verified": bool(raw_pts_monotonic and cache_pts_verified),
            "pose_quality_status": _scalar(raw, "pose_quality_status") if raw is not None else "unavailable",
            "segment_start_frame": _scalar(raw, "segment_start_frame") if raw is not None else None,
            "segment_end_frame": _scalar(raw, "segment_end_frame") if raw is not None else None,
            "scene_cut_count": _scalar(raw, "scene_cut_count") if raw is not None else None,
            **metrics,
        }
        annotations.append(annotation)
    return annotations


def compare_pose_payloads(
    legacy: Mapping[str, Any],
    optimized: Mapping[str, Any],
    *,
    atol: float = 1e-3,
    confidence_threshold: float = 0.30,
    coordinate_tolerance_px: float = 1.0,
) -> dict[str, Any]:
    """Compare raw outputs and confidence-filtered pitcher-body pose parity.

    Strict raw-array equality is retained to expose every stored-value change.
    The additional usable-pose metric only counts COCO-17 shoulders, elbows,
    wrists, hips, knees and ankles that are confident and in-frame in both
    runs; low-confidence/out-of-frame coordinates remain preserved but do not
    dominate a measure of pose agreement suitable for analysis.
    """
    exact_fields = (
        "frame_indices", "pts", "time_base_num", "time_base_den",
        "segment_start_frame", "segment_end_frame", "original_frame_count",
    )
    exact = {}
    for name in exact_fields:
        if name not in legacy and name not in optimized:
            continue
        exact[name] = name in legacy and name in optimized and np.array_equal(
            np.asarray(legacy[name]), np.asarray(optimized[name]), equal_nan=True
        )
    float_fields = ("keypoints_xy", "keypoint_scores", "pitcher_boxes_xyxy", "detector_confidence")
    errors = {}
    floats_equal = True
    for name in float_fields:
        if name not in legacy and name not in optimized:
            continue
        if name not in legacy or name not in optimized:
            errors[name] = {"equal_within_tolerance": False, "max_abs_error": None}
            floats_equal = False
            continue
        first = np.asarray(legacy[name], dtype=np.float64)
        second = np.asarray(optimized[name], dtype=np.float64)
        same_shape = first.shape == second.shape
        finite = np.isfinite(first) & np.isfinite(second) if same_shape else np.asarray([], dtype=bool)
        max_error = float(np.max(np.abs(first[finite] - second[finite]))) if same_shape and finite.any() else (0.0 if same_shape and np.array_equal(np.isnan(first), np.isnan(second)) else None)
        equal = bool(same_shape and np.allclose(first, second, rtol=0.0, atol=float(atol), equal_nan=True))
        errors[name] = {"equal_within_tolerance": equal, "max_abs_error": max_error, "shape_equal": same_shape}
        floats_equal &= equal
    usable = {
        "confidence_threshold": float(confidence_threshold),
        "coordinate_tolerance_px": float(coordinate_tolerance_px),
        "eligible_joint_count": 0,
        "total_body_joint_positions": 0,
        "confidence_threshold_disagreement_count": 0,
        "median_coordinate_error_px": None,
        "p95_coordinate_error_px": None,
        "p99_coordinate_error_px": None,
        "max_coordinate_error_px": None,
        "within_tolerance_ratio": None,
    }
    try:
        first_xy = np.asarray(legacy["keypoints_xy"], dtype=np.float64)
        second_xy = np.asarray(optimized["keypoints_xy"], dtype=np.float64)
        first_scores = np.asarray(legacy["keypoint_scores"], dtype=np.float64)
        second_scores = np.asarray(optimized["keypoint_scores"], dtype=np.float64)
        first_resolution = np.asarray(legacy["resolution"], dtype=np.float64).reshape(-1)
        second_resolution = np.asarray(optimized["resolution"], dtype=np.float64).reshape(-1)
        valid_shapes = (
            first_xy.shape == second_xy.shape
            and first_xy.ndim == 3
            and first_xy.shape[1:] == (17, 2)
            and first_scores.shape == second_scores.shape == first_xy.shape[:2]
            and first_resolution.size >= 2
            and second_resolution.size >= 2
            and np.array_equal(first_resolution[:2], second_resolution[:2])
            and np.all(first_resolution[:2] > 0)
        )
        if valid_shapes:
            width, height = first_resolution[:2]
            body = np.asarray((5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16))
            first_body_scores = first_scores[:, body]
            second_body_scores = second_scores[:, body]
            finite_scores = np.isfinite(first_body_scores) & np.isfinite(second_body_scores)
            first_confident = first_body_scores >= float(confidence_threshold)
            second_confident = second_body_scores >= float(confidence_threshold)
            first_body_xy = first_xy[:, body, :]
            second_body_xy = second_xy[:, body, :]
            first_in_frame = (
                np.isfinite(first_body_xy).all(axis=2)
                & (first_body_xy[:, :, 0] >= 0)
                & (first_body_xy[:, :, 0] < width)
                & (first_body_xy[:, :, 1] >= 0)
                & (first_body_xy[:, :, 1] < height)
            )
            second_in_frame = (
                np.isfinite(second_body_xy).all(axis=2)
                & (second_body_xy[:, :, 0] >= 0)
                & (second_body_xy[:, :, 0] < width)
                & (second_body_xy[:, :, 1] >= 0)
                & (second_body_xy[:, :, 1] < height)
            )
            eligible = finite_scores & first_confident & second_confident & first_in_frame & second_in_frame
            distance = np.linalg.norm(first_body_xy - second_body_xy, axis=2)
            observed = distance[eligible]
            usable.update({
                "eligible_joint_count": int(eligible.sum()),
                "total_body_joint_positions": int(eligible.size),
                "confidence_threshold_disagreement_count": int((finite_scores & (first_confident != second_confident)).sum()),
            })
            if observed.size:
                usable.update({
                    "median_coordinate_error_px": float(np.median(observed)),
                    "p95_coordinate_error_px": float(np.percentile(observed, 95)),
                    "p99_coordinate_error_px": float(np.percentile(observed, 99)),
                    "max_coordinate_error_px": float(np.max(observed)),
                    "within_tolerance_ratio": float(np.mean(observed <= float(coordinate_tolerance_px))),
                })
    except (KeyError, TypeError, ValueError):
        pass
    return {
        "exact_fields": exact,
        "float_fields": errors,
        "usable_body_joint_parity": usable,
        "max_abs_keypoint_error": errors.get("keypoints_xy", {}).get("max_abs_error"),
        "equivalent": all(exact.values()) and floats_equal,
        "tolerance": float(atol),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def source_time_origin_from_detection_payload(payload: Mapping[str, Any]) -> float | None:
    """Return the full source timeline timestamp for decoded source frame zero."""
    try:
        frame_indices = np.asarray(payload["frame_indices"])
        timestamps = np.asarray(payload["timestamps_sec"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None
    if frame_indices.ndim != 1 or timestamps.ndim != 1 or frame_indices.shape != timestamps.shape:
        return None
    frame_zero = np.flatnonzero(frame_indices == 0)
    if len(frame_zero) != 1:
        return None
    value = float(timestamps[int(frame_zero[0])])
    return value if math.isfinite(value) else None


def nearest_pose_frame_index(
    timestamps_sec: Sequence[float],
    frame_indices: Sequence[int],
    target_sec: float,
    *,
    nominal_fps: float | None,
    tolerance_sec: float | None = None,
) -> int | None:
    """Return a nearby pose row only when it represents the displayed source time.

    The small bounded tolerance absorbs browser/JSON timestamp rounding. It is
    intentionally much smaller than a full frame interval, so an internal
    missing-frame gap cannot carry the previous skeleton forward.
    """
    times = np.asarray(timestamps_sec, dtype=np.float64)
    frames = np.asarray(frame_indices)
    if (
        times.ndim != 1
        or frames.ndim != 1
        or times.size == 0
        or times.shape != frames.shape
        or not np.issubdtype(frames.dtype, np.number)
        or not np.isfinite(frames).all()
        or not np.isfinite(times).all()
        or not math.isfinite(float(target_sec))
        or (times.size > 1 and not np.all(np.diff(times) > 0))
        or (frames.size > 1 and not np.all(np.diff(frames.astype(np.float64)) > 0))
    ):
        return None
    if tolerance_sec is None:
        fps = float(nominal_fps) if nominal_fps is not None else 0.0
        tolerance_sec = min(0.012, 0.5 / fps) if math.isfinite(fps) and fps > 0 else 0.012
    tolerance_sec = float(tolerance_sec)
    if not math.isfinite(tolerance_sec) or tolerance_sec < 0:
        return None
    insertion = int(np.searchsorted(times, float(target_sec), side="left"))
    candidates = [idx for idx in (insertion - 1, insertion) if 0 <= idx < len(times)]
    best = min(candidates, key=lambda idx: abs(float(times[idx]) - float(target_sec)))
    if abs(float(times[best]) - float(target_sec)) > tolerance_sec:
        return None
    return best


def write_parquet(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> Path:
    """Atomically write a pilot Parquet artifact via a sibling temporary file."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist([_json_safe(dict(row)) for row in rows])
    temporary = destination.with_name(destination.name + ".part")
    pq.write_table(table, temporary)
    os.replace(temporary, destination)
    return destination


def render_qc_viewer(path: str | Path, clips: Sequence[Mapping[str, Any]]) -> Path:
    """Write an offline, synchronized original-video and COCO-17 overlay viewer."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        _json_safe(list(clips)), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    html = _QC_VIEWER_HTML.replace("__DATA__", payload)
    temporary = destination.with_name(destination.name + ".part")
    temporary.write_text(html, encoding="utf-8")
    os.replace(temporary, destination)
    return destination


_QC_VIEWER_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MLB 2D Pose Pilot QC</title><style>
:root{color-scheme:dark;font:15px system-ui,sans-serif;background:#111827;color:#e5e7eb}body{margin:0;padding:20px;max-width:1500px;margin-inline:auto}h1{font-size:1.4rem}button,select,input{font:inherit;color:inherit;background:#1f2937;border:1px solid #4b5563;border-radius:6px;padding:7px}button{cursor:pointer}.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0}.layout{display:grid;grid-template-columns:repeat(2,minmax(300px,1fr));gap:12px}.panel{background:#1f2937;padding:12px;border-radius:8px}.media{position:relative;background:#030712;min-height:220px;display:grid;place-items:center}.media video,.media canvas{width:100%;max-height:70vh;object-fit:contain}.media canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.timeline{width:min(100%,900px)}.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:6px}.meta div{padding:6px;background:#111827;border-radius:5px}.status{font-weight:700}.ok{color:#86efac}.warn{color:#fcd34d}.form{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px}.form label{display:grid;gap:4px}.cut{color:#fca5a5}.small{font-size:.85rem;color:#cbd5e1}#jointTable{max-height:180px;overflow:auto}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #374151;text-align:left;padding:4px}.bar{height:7px;background:#374151;position:relative;border-radius:5px;min-width:180px}.marker{position:absolute;background:#f87171;width:3px;height:100%}.segment{position:absolute;background:#22c55e55;height:100%}
</style></head><body>
<h1>MLB 2D Pose Pilot — Synchronized QC</h1><p class="small">Overlay visibility is confidence-filtered for display only. Raw COCO-17 coordinates, confidence, frame indices and PTS remain unchanged. Camera view, pitcher identity and left/right mapping require a human review.</p>
<div class="row"><label>Clip <select id="clipSelect"></select></label><button id="prev">Previous</button><button id="next">Next</button><span id="clipStatus" class="status warn"></span></div>
<div class="layout"><section class="panel"><h2>Original video</h2><div class="media"><video id="video" controls playsinline preload="metadata"></video></div></section><section class="panel"><h2>Pose overlay</h2><div class="media"><canvas id="overlay"></canvas></div></section></div>
<section class="panel"><div class="row"><button id="play">Play / Pause</button><input id="frame" class="timeline" type="range" min="0" max="0" value="0"><span id="frameReadout"></span></div><div class="row"><label><input id="showPose" type="checkbox" checked> Skeleton</label><label><input id="showBox" type="checkbox" checked> RT-DETR box</label><label><input id="showAllDetections" type="checkbox"> All detector boxes</label><label><input id="showJointMask" type="checkbox"> Selector joint-valid mask</label><label><input id="showLabels" type="checkbox"> Joint labels</label><label>Min visible confidence <input id="threshold" type="range" min="0" max="1" step="0.05" value="0.30"> <span id="thresholdValue">0.30</span></label></div><div class="meta" id="metrics"></div><p>Shot boundaries and selected pitch segment: <span id="cuts" class="cut"></span></p><div class="bar" id="timelineBar"><div class="segment" id="segmentMarker"></div></div><h3>COCO-17 keypoint_confidence</h3><div id="jointTable"></div></section>
<section class="panel"><h2>Human QC annotation</h2><p class="small">A clip remains <b>unreviewed</b> until reviewer and all required visual judgments are entered. Confidence alone does not verify identity or correct left/right joints.</p><div class="form">
<label>Reviewer<input id="reviewer" autocomplete="name" placeholder="Enter reviewer"></label>
<label>Evaluation split<select id="evaluation_split"><option value="development">development / tuning</option><option value="held_out">independent held-out</option></select></label>
<label>Camera view<select id="camera_view"><option value="">Choose after viewing</option><option>center_field</option><option>behind_home_plate</option><option>side</option><option>closeup</option><option>unknown</option></select></label>
<label>Video and Pose synchronized at displayed frames?<select id="playback_sync_correct"><option value="">Unreviewed</option><option value="yes">Yes</option><option value="no">No</option><option value="unclear">Unclear</option></select></label>
<label>Selected person is the catalog pitcher<select id="pitcher_selection_correct"><option value="">Unreviewed</option><option value="yes">Yes</option><option value="no">No</option><option value="unclear">Unclear</option></select></label>
<label>Pose belongs to selected person<select id="pose_belongs_to_selected_person"><option value="">Unreviewed</option><option value="yes">Yes</option><option value="no">No</option><option value="unclear">Unclear</option></select></label>
<label>Pitcher track remains on same person throughout?<select id="pitcher_track_continuous"><option value="">Unreviewed</option><option value="yes">Yes</option><option value="no">No</option><option value="unclear">Unclear</option></select></label>
<label>Left/right joints mapped correctly<select id="left_right_joint_mapping_correct"><option value="">Unreviewed</option><option value="yes">Yes</option><option value="no">No</option><option value="unclear">Unclear</option></select></label>
<label>Critical joint locations visually acceptable?<select id="critical_joint_localization_acceptable"><option value="">Unreviewed</option><option value="yes">Yes</option><option value="no">No</option><option value="unclear">Unclear</option></select></label>
<label>Camera cut boundaries correct<select id="shot_boundary_correct"><option value="">Unreviewed</option><option value="yes">Yes</option><option value="no">No</option><option value="unclear">Unclear</option></select></label>
<label>Pitch action fully covered<select id="pitch_coverage_complete"><option value="">Unreviewed</option><option value="yes">Yes</option><option value="no">No</option><option value="unclear">Unclear</option></select></label>
<label>Tracking risk<select id="tracking_risk"><option value="unknown">unknown</option><option>low</option><option>medium</option><option>high</option></select></label>
<label>Pose quality<select id="pose_quality"><option value="unknown">unknown</option><option>usable</option><option>review</option><option>unusable</option></select></label>
<label>QC status<select id="qc_status"><option value="review">review</option><option>pass</option><option>reject</option></select></label>
<label>Review notes<input id="review_notes" placeholder="Observed errors, occlusion, swaps, cut issues"></label>
</div><div class="row"><label><input id="groundTruthMode" type="checkbox"> Landmark reference mode: click a joint on the original video</label><label>Sample phase<select id="gtPhase"><option value="pre_release">pre-release</option><option value="release_vicinity">release vicinity</option><option value="follow_through">follow-through</option><option value="challenge">challenge / occlusion</option></select></label><label>COCO-17 joint<select id="gtJoint"></select></label><label>Visibility<select id="gtVisibility"><option value="2">visible</option><option value="1">labeled, occluded</option></select></label><button id="gtMarkAbsent">Mark joint not visible</button><span id="groundTruthStatus" class="small">No reference points</span></div><div class="row"><button id="download_annotation">Download annotation JSON</button><span id="annotationStatus" class="small">Unreviewed</span></div><p class="small">Reference joints are manually clicked in original-video pixel coordinates at the selected source frame. A score-ready clip needs full COCO-17 visibility labels at pre-release, release-vicinity and follow-through frames. Scores are calculated separately; COCO detector confidence is not ground truth.</p></section>
<script>
const clips = __DATA__;
const names=['nose','left_eye','right_eye','left_ear','right_ear','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist','left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle'];
const edges=[[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
const $=id=>document.getElementById(id); let clipIndex=0,framePosition=0,lastDrawn=-1,groundTruthMode=false,annotationFormClipIndex=null,presentedFrameTime=null;
const video=$('video'),canvas=$('overlay'),ctx=canvas.getContext('2d');
function currentClip(){return clips[clipIndex]||{}}
// Seeking updates currentTime before the decoder presents its target frame.
// Keep rendering and manual landmarks tied to the last compositor timestamp.
function presentedMediaTime(){
  if(video.seeking||video.readyState<2)return null;
  return typeof video.requestVideoFrameCallback==='function'?presentedFrameTime:video.currentTime;
}
function invalidatePresentedFrame(){
  presentedFrameTime=null;framePosition=null;lastDrawn=-1;
  ctx.clearRect(0,0,canvas.width,canvas.height);showMetrics(null);
}
function sourceTimeOrigin(c){const value=c.source_time_origin_sec;if(typeof value==='number'&&Number.isFinite(value))return value;const frames=c.frame_indices||[],ts=c.timestamps_sec||[];return frames[0]===0&&Number.isFinite(ts[0])?ts[0]:null;}
function selectClip(index){if(!clips.length)return;if(annotationFormClipIndex===clipIndex)saveAnnotationDraft();clipIndex=(index+clips.length)%clips.length;framePosition=null;lastDrawn=-1;const c=currentClip();$('clipSelect').value=String(clipIndex);video.pause();invalidatePresentedFrame();video.src=c.video_src||'';video.load();const origin=sourceTimeOrigin(c);$('clipStatus').textContent=`${c.video_asset_id||''} · ${c.pitcher||'unknown'} · ${c.pitcher_hand||'unknown'} · ${c.pitch_type||'unknown'} · ${c.season||'unknown'}${origin===null?' · sync origin unknown':''}`;$('frame').max=Math.max(0,(c.frame_indices||[]).length-1);$('frame').value='0';$('segmentMarker').style.left=`${100*(c.segment_start_frame||0)/Math.max(1,(c.source_frame_count||c.frame_indices?.length||1))}%`;$('segmentMarker').style.width=`${100*((c.segment_end_frame??0)-(c.segment_start_frame||0)+1)/Math.max(1,(c.source_frame_count||c.frame_indices?.length||1))}%`;setAnnotationForm(c.annotation||{});showMetrics(null);draw();}
const MAX_POSE_SYNC_DELTA_SEC=0.012;
function nearestFrame(displayedMediaTime=presentedMediaTime()){const c=currentClip(),ts=c.timestamps_sec||[],frames=c.frame_indices||[];const origin=sourceTimeOrigin(c);if(!ts.length||frames.length!==ts.length||!ts.every((value,index)=>Number.isFinite(value)&&(index===0||value>ts[index-1]))||!frames.every((value,index)=>Number.isInteger(value)&&(index===0||value>frames[index-1]))||origin===null||!Number.isFinite(displayedMediaTime))return null;const target=origin+displayedMediaTime;if(target<ts[0]||target>ts[ts.length-1])return null;let lo=0,hi=ts.length;while(lo<hi){const mid=(lo+hi)>>1;if(ts[mid]<target)lo=mid+1;else hi=mid}const candidates=[lo-1,lo].filter(i=>i>=0&&i<ts.length);if(!candidates.length)return null;const best=candidates.reduce((a,b)=>Math.abs(ts[a]-target)<=Math.abs(ts[b]-target)?a:b);const fps=Number(c.fps),tolerance=Math.min(MAX_POSE_SYNC_DELTA_SEC,Number.isFinite(fps)&&fps>0?0.5/fps:MAX_POSE_SYNC_DELTA_SEC);if(Math.abs(ts[best]-target)>tolerance)return null;const sourceFrame=frames[best];if(Number.isFinite(c.segment_start_frame)&&sourceFrame<c.segment_start_frame)return null;if(Number.isFinite(c.segment_end_frame)&&sourceFrame>c.segment_end_frame)return null;return best;}
function draw(displayedMediaTime=presentedMediaTime()){
  const c=currentClip();if(!video.videoWidth||!video.videoHeight||!canvas.clientWidth)return;
  const w=video.videoWidth,h=video.videoHeight;if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
  ctx.clearRect(0,0,w,h);ctx.drawImage(video,0,0,w,h);const p=nearestFrame(displayedMediaTime);framePosition=p;
  if(p===null){const origin=sourceTimeOrigin(c);$('frameReadout').textContent=origin===null?'pose unavailable: source PTS origin unknown':`pose unavailable at source t=${(origin+(displayedMediaTime||0)).toFixed(4)} s · no pose within sync tolerance`;if(lastDrawn!==null){lastDrawn=null;showMetrics(null)}return;}
  const xy=(c.keypoints_xy||[])[p]||[],scores=(c.keypoint_scores||[])[p]||[],box=(c.pitcher_boxes_xyxy||[])[p]||[],cut=(c.scene_cut_score||[])[p];
  const selector=(c.selector_frame_qc||[])[p]||null,allBoxes=(c.selector_all_person_boxes||[])[p]||[];
  if($('showAllDetections').checked){for(const detection of allBoxes){const b=detection.box||[];if(b.length!==4||!b.every(Number.isFinite))continue;const selected=selector&&Number(selector.track_id)>=0&&Number(detection.track_id)===Number(selector.track_id),observed=selector&&Number(detection.track_id)===Number(selector.observed_pose_track_id);ctx.strokeStyle=selected?'#4ade80':observed?'#38bdf8':'#fbbf24';ctx.lineWidth=Math.max(2,w/800);ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);ctx.fillStyle=selected?'#4ade80':observed?'#38bdf8':'#fbbf24';ctx.font=`${Math.max(10,w/90)}px sans-serif`;ctx.fillText(`track ${detection.track_id} · ${Number(detection.confidence).toFixed(2)}${observed?' · raw pose':''}`,b[0],Math.max(12,b[1]-4));}}
  if($('showBox').checked&&box.length===4&&box.every(Number.isFinite)){ctx.strokeStyle='#ffb454';ctx.lineWidth=Math.max(2,w/640);ctx.strokeRect(box[0],box[1],box[2]-box[0],box[3]-box[1])}
  const visible=(i)=>xy[i]&&xy[i].length===2&&xy[i].every(Number.isFinite)&&Number.isFinite(scores[i])&&scores[i]>=Number($('threshold').value)&&xy[i][0]>=0&&xy[i][0]<w&&xy[i][1]>=0&&xy[i][1]<h&&(!$('showJointMask').checked||Boolean((c.selector_joint_valid_mask||[])[p]?.[i]));
  if($('showPose').checked){for(const [a,b] of edges){if(visible(a)&&visible(b)){ctx.strokeStyle=(a%2===1||b%2===1)?'#ff56c7':'#43d9ff';ctx.lineWidth=Math.max(2,w/720);ctx.beginPath();ctx.moveTo(...xy[a]);ctx.lineTo(...xy[b]);ctx.stroke()}}for(let i=0;i<17;i++){if(!visible(i))continue;ctx.fillStyle=i%2?'#ff56c7':'#43d9ff';ctx.beginPath();ctx.arc(xy[i][0],xy[i][1],Math.max(3,w/240),0,2*Math.PI);ctx.fill();if($('showLabels').checked){ctx.fillStyle='white';ctx.font=`${Math.max(11,w/75)}px sans-serif`;ctx.fillText(names[i],xy[i][0]+5,xy[i][1]-4)}}}
  const globalIndex=(c.frame_indices||[])[p];const gt=(c.annotation?.keypoint_ground_truth||[]).find(frame=>Number(frame.frame_index)===Number(globalIndex));
  for(const joint of gt?.joints||[]){if(Number(joint.visibility)===0||!Number.isFinite(joint.x)||!Number.isFinite(joint.y))continue;ctx.strokeStyle='#ffbd4a';ctx.lineWidth=Math.max(2,w/480);ctx.beginPath();ctx.arc(joint.x,joint.y,Math.max(5,w/120),0,2*Math.PI);ctx.moveTo(joint.x-Math.max(4,w/160),joint.y);ctx.lineTo(joint.x+Math.max(4,w/160),joint.y);ctx.moveTo(joint.x,joint.y-Math.max(4,w/160));ctx.lineTo(joint.x,joint.y+Math.max(4,w/160));ctx.stroke()}
  if(selector){ctx.fillStyle=selector.status==='KEEP'?'#4ade80':selector.status==='DROP'?'#f87171':'#fbbf24';ctx.font=`bold ${Math.max(14,w/70)}px sans-serif`;ctx.fillText(`Selector ${selector.status} · track ${selector.track_id<0?'unknown':selector.track_id}`,12,28)}
  $('frameReadout').textContent=`frame ${globalIndex??'—'} · PTS ${(c.pts||[])[p]??'—'} · t ${(c.timestamps_sec||[])[p]?.toFixed(4)??'—'} s${cut>=0.55?' · CAMERA CUT CANDIDATE':''}${selector?` · Selector ${selector.status}`:''}`;$('frame').value=String(p);if(p!==lastDrawn){lastDrawn=p;showMetrics(p)}
}
function showMetrics(p=null){
  const c=currentClip(),valid=Number.isInteger(p)&&p>=0&&p<(c.keypoint_scores||[]).length;
  const scores=valid?c.keypoint_scores[p]:[];
  const mean=scores.length?scores.reduce((sum,value)=>sum+(Number.isFinite(value)?value:0),0)/scores.length:0;
  const selector=valid?(c.selector_frame_qc||[])[p]:null;
  const items=[['FPS',c.fps??'unknown'],['Source frames',c.source_frame_count??'unknown'],
    ['Segment',`${c.segment_start_frame??'—'}–${c.segment_end_frame??'—'}`],
    ['Detector confidence',valid?((c.detector_confidence||[])[p]?.toFixed?.(3)??'—'):'—'],
    ['Mean keypoint confidence',valid?mean.toFixed(3):'—'],['Pose at source time',valid?'available':'unavailable'],
    ['Auto pose status',c.pose_quality_status||'unknown'],['Manual review',c.annotation?.review_status||'unreviewed'],
    ['Selector status',selector?.status||'not available'],['Selected track ID',selector&&selector.track_id>=0?selector.track_id:'unknown'],
    ['Pitcher score',selector?.pitcher_score==null?'—':Number(selector.pitcher_score).toFixed(3)],
    ['Position / temporal / pose',selector?`${selector.position_score?.toFixed?.(3)??'—'} / ${selector.temporal_track_score?.toFixed?.(3)??'—'} / ${selector.pose_consistency_score?.toFixed?.(3)??'—'}`:'—'],
    ['QC reason',selector?.reason_codes?.join(', ')||'—']];
  $('metrics').innerHTML=items.map(([key,value])=>`<div><b>${key}</b><br>${String(value)}</div>`).join('');
  const cuts=[];(c.scene_cut_score||[]).forEach((value,index)=>{if(Number.isFinite(value)&&value>=0.55)cuts.push((c.frame_indices||[])[index])});
  $('cuts').textContent=cuts.length?`candidate frames ${cuts.join(', ')}`:'none detected';
  const rows=names.map((name,index)=>`<tr><td>${name}</td><td>${valid&&Number.isFinite(scores[index])?scores[index].toFixed(3):'—'}</td></tr>`).join('');
  $('jointTable').innerHTML=`<table><thead><tr><th>COCO-17 joint</th><th>Confidence</th></tr></thead><tbody>${rows}</tbody></table>`;
}
function setAnnotationForm(a){const selectIds=['evaluation_split','camera_view','playback_sync_correct','pitcher_selection_correct','pose_belongs_to_selected_person','pitcher_track_continuous','left_right_joint_mapping_correct','critical_joint_localization_acceptable','shot_boundary_correct','pitch_coverage_complete','tracking_risk','pose_quality','qc_status'];for(const id of selectIds){const fallback=id==='evaluation_split'?'development':($(id).options[0]?.value??'');const value=a[id]??fallback;$(id).value=[...$(id).options].some(option=>option.value===String(value))?String(value):fallback}$('reviewer').value=a.reviewer||'';$('review_notes').value=a.review_notes||'';$('annotationStatus').textContent=a.review_status||'unreviewed';const count=(a.keypoint_ground_truth||[]).reduce((total,frame)=>total+(frame.joints||[]).length,0);$('groundTruthStatus').textContent=`${count} manually labeled joint points`;annotationFormClipIndex=clipIndex}
function frameGroundTruth(c,frameIndex){if(!Array.isArray(c.annotation.keypoint_ground_truth))c.annotation.keypoint_ground_truth=[];let frame=c.annotation.keypoint_ground_truth.find(item=>Number(item.frame_index)===Number(frameIndex));if(!frame){frame={frame_index:Number(frameIndex),pts:null,joints:[]};c.annotation.keypoint_ground_truth.push(frame)}return frame}
function storeGroundTruth(jointIndex,visibility,x=null,y=null){const c=currentClip();if(!c.annotation)c.annotation={};const p=video.paused?nearestFrame(presentedMediaTime()):null,frameIndex=p===null?null:(c.frame_indices||[])[p];if(frameIndex===null||frameIndex===undefined){$('groundTruthStatus').textContent='No matching pose frame at this video time';return false}const frame=frameGroundTruth(c,frameIndex);frame.pts=(c.pts||[])[p]??null;frame.sample_phase=$('gtPhase').value;frame.joints=frame.joints.filter(item=>Number(item.joint_index)!==Number(jointIndex));const record={joint_index:Number(jointIndex),visibility:Number(visibility)};if(Number(visibility)>0){record.x=Number(x);record.y=Number(y)}frame.joints.push(record);$('groundTruthStatus').textContent=`Frame ${frameIndex} · ${frame.sample_phase}: ${frame.joints.length} labeled joint points`;lastDrawn=-1;draw();return true}
function addGroundTruthFromVideo(event){if(!groundTruthMode)return;event.preventDefault();video.pause();const rect=video.getBoundingClientRect(),scale=Math.min(rect.width/video.videoWidth,rect.height/video.videoHeight),offsetX=(rect.width-video.videoWidth*scale)/2,offsetY=(rect.height-video.videoHeight*scale)/2,x=(event.clientX-rect.left-offsetX)/scale,y=(event.clientY-rect.top-offsetY)/scale;if(!Number.isFinite(x)||!Number.isFinite(y)||x<0||x>=video.videoWidth||y<0||y>=video.videoHeight)return;storeGroundTruth(Number($('gtJoint').value),Number($('gtVisibility').value),x,y)}
function animateFallback(){if(!video.paused)draw();requestAnimationFrame(animateFallback)}
function onVideoFrame(now,metadata){presentedFrameTime=!video.seeking&&video.readyState>=2&&Number.isFinite(metadata.mediaTime)?metadata.mediaTime:null;draw(presentedFrameTime);video.requestVideoFrameCallback(onVideoFrame)}
function collectAnnotation(){const c=currentClip(),ids=['evaluation_split','camera_view','playback_sync_correct','pitcher_selection_correct','pose_belongs_to_selected_person','pitcher_track_continuous','left_right_joint_mapping_correct','critical_joint_localization_acceptable','shot_boundary_correct','pitch_coverage_complete','tracking_risk','pose_quality','qc_status'];const fields=Object.fromEntries(ids.map(id=>[id,$(id).value||null]));const reviewer=$('reviewer').value.trim();const required=['evaluation_split','camera_view','playback_sync_correct','pitcher_selection_correct','pose_belongs_to_selected_person','pitcher_track_continuous','left_right_joint_mapping_correct','critical_joint_localization_acceptable','shot_boundary_correct','pitch_coverage_complete','tracking_risk','pose_quality','qc_status'];const complete=Boolean(reviewer&&required.every(id=>fields[id]));return {annotation_version:'pilot_qc_annotation_v2',video_asset_id:c.video_asset_id,video_id:c.video_id,pitch_uid:c.pitch_uid,reviewer:reviewer||null,review_timestamp_utc:reviewer?new Date().toISOString():null,review_status:complete?'reviewed':'unreviewed',...fields,review_notes:$('review_notes').value.trim()||null,keypoint_ground_truth:c.annotation?.keypoint_ground_truth||[]};}
function saveAnnotationDraft(){const c=currentClip(),draft=collectAnnotation();c.annotation={...(c.annotation||{}),...draft};$('annotationStatus').textContent=draft.review_status;}
function downloadAnnotation(){const data=collectAnnotation();const blob=new Blob([JSON.stringify(data,null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`${data.video_asset_id||'clip'}_annotation.json`;a.click();URL.revokeObjectURL(a.href);$('annotationStatus').textContent=`Saved export · ${data.review_status}`;}
names.forEach((name,index)=>{const option=document.createElement('option');option.value=String(index);option.textContent=`${index}: ${name}`;$('gtJoint').appendChild(option)});clips.forEach((c,i)=>{const o=document.createElement('option');o.value=String(i);o.textContent=`${c.video_asset_id} · ${c.pitcher||'unknown'} · ${c.pitch_type||'unknown'}`;$('clipSelect').appendChild(o)});$('clipSelect').onchange=()=>selectClip(Number($('clipSelect').value));$('prev').onclick=()=>selectClip(clipIndex-1);$('next').onclick=()=>selectClip(clipIndex+1);$('play').onclick=()=>video.paused?video.play():video.pause();$('frame').oninput=()=>{framePosition=Number($('frame').value);const c=currentClip(),ts=c.timestamps_sec||[],origin=sourceTimeOrigin(c);if(origin!==null&&ts[framePosition]!=null&&video.readyState>=1){const seekTime=ts[framePosition]-origin;invalidatePresentedFrame();video.currentTime=Math.max(0,seekTime)}draw()};$('threshold').oninput=()=>{$('thresholdValue').textContent=Number($('threshold').value).toFixed(2);lastDrawn=-1;draw()};['showPose','showBox','showAllDetections','showJointMask','showLabels'].forEach(id=>$(id).onchange=()=>{lastDrawn=-1;draw()});['evaluation_split','camera_view','playback_sync_correct','pitcher_selection_correct','pose_belongs_to_selected_person','pitcher_track_continuous','left_right_joint_mapping_correct','critical_joint_localization_acceptable','shot_boundary_correct','pitch_coverage_complete','tracking_risk','pose_quality','qc_status','reviewer','review_notes'].forEach(id=>$(id).addEventListener(id==='reviewer'||id==='review_notes'?'input':'change',saveAnnotationDraft));$('groundTruthMode').onchange=()=>{groundTruthMode=$('groundTruthMode').checked;video.controls=!groundTruthMode;video.style.cursor=groundTruthMode?'crosshair':'';$('groundTruthStatus').textContent=groundTruthMode?'Paused video at a frame, then click the target joint':'Ground-truth reference mode off'};$('gtMarkAbsent').onclick=()=>storeGroundTruth(Number($('gtJoint').value),0);video.addEventListener('click',addGroundTruthFromVideo);video.addEventListener('loadedmetadata',()=>{lastDrawn=-1;draw()});video.addEventListener('seeking',()=>{invalidatePresentedFrame();draw(null)});video.addEventListener('seeked',()=>draw());$('download_annotation').onclick=downloadAnnotation;selectClip(0);if(typeof video.requestVideoFrameCallback==='function')video.requestVideoFrameCallback(onVideoFrame);else{$('frameReadout').textContent='Browser lacks requestVideoFrameCallback; playback sync review uses bounded currentTime fallback';requestAnimationFrame(animateFallback)}
</script></body></html>'''
