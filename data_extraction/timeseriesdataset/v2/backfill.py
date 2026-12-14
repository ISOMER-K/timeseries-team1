"""Read-only linking of legacy raw pose artifacts into v2 catalogs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _identity_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text.casefold() in {"", "nan", "none", "null", "<na>"}:
        return None
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def resolve_manifest_catalog_ids(
    rows: list[dict[str, Any]],
    pitches: list[dict[str, Any]],
    video_assets: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve extraction manifest rows to existing catalog IDs without guessing."""
    known_pitch_ids = {str(pitch.get("pitch_uid")) for pitch in pitches}
    assets = video_assets or []
    resolved_rows = []
    unresolved = []
    for index, original in enumerate(rows):
        row = dict(original)
        supplied_uid = _identity_value(row.get("pitch_uid"))
        candidates: list[dict[str, Any]] = []
        method = None
        if supplied_uid and supplied_uid in known_pitch_ids:
            candidates = [pitch for pitch in pitches if str(pitch.get("pitch_uid")) == supplied_uid]
            method = "manifest_pitch_uid"
        else:
            game = _identity_value(row.get("game_pk") or row.get("gamePk") or row.get("game_id"))
            play = _identity_value(row.get("play_id") or row.get("playId"))
            at_bat = _identity_value(row.get("at_bat_number") or row.get("atBatNumber"))
            number = _identity_value(row.get("pitch_number") or row.get("pitchNumber"))
            pitcher = _identity_value(row.get("pitcher_mlbam_id") or row.get("pitcher_id") or row.get("pitcherId"))
            if game and play:
                candidates = [pitch for pitch in pitches
                              if _identity_value(pitch.get("game_pk")) == game
                              and _identity_value(pitch.get("play_id")) == play]
                method = "game_pk_play_id"
            elif game and at_bat and number and pitcher:
                candidates = [pitch for pitch in pitches
                              if _identity_value(pitch.get("game_pk")) == game
                              and _identity_value(pitch.get("at_bat_number")) == at_bat
                              and _identity_value(pitch.get("pitch_number")) == number
                              and _identity_value(pitch.get("pitcher_mlbam_id")) == pitcher]
                method = "game_at_bat_pitch_pitcher"
            elif play:
                candidates = [pitch for pitch in pitches if _identity_value(pitch.get("play_id")) == play]
                method = "play_id_unique_fallback"
            if candidates:
                # Use every additional observed field to disambiguate, and reject
                # a candidate if all candidates contradict that evidence.
                checks = (
                    ("game_pk", game), ("at_bat_number", at_bat),
                    ("pitch_number", number), ("pitcher_mlbam_id", pitcher),
                )
                consistent = [
                    candidate for candidate in candidates
                    if not any(expected is not None and _identity_value(candidate.get(field)) is not None
                               and _identity_value(candidate.get(field)) != expected
                               for field, expected in checks)
                ]
                if consistent:
                    candidates = consistent
                else:
                    candidates = []
                    method = "identity_conflict"

        if len(candidates) == 1:
            pitch_uid = str(candidates[0]["pitch_uid"])
            row["pitch_uid"] = pitch_uid
            url = _identity_value(row.get("video_link") or row.get("source_url"))
            matching_assets = [asset for asset in assets
                               if str(asset.get("pitch_uid")) == pitch_uid
                               and url is not None
                               and _identity_value(asset.get("source_url")) == url]
            supplied_asset = _identity_value(row.get("video_asset_id"))
            if supplied_asset and any(str(asset.get("video_asset_id")) == supplied_asset for asset in assets):
                row["video_asset_id"] = supplied_asset
            elif len(matching_assets) == 1:
                row["video_asset_id"] = matching_assets[0]["video_asset_id"]
            row["catalog_identity_method"] = method
            row["catalog_identity_status"] = "resolved"
        else:
            status = "ambiguous" if len(candidates) > 1 else "unmatched"
            unresolved.append({
                "row_index": index,
                "play_id": row.get("play_id"),
                "game_pk": row.get("game_pk"),
                "status": status,
                "method": method or "none",
                "candidate_pitch_uids": [str(pitch["pitch_uid"]) for pitch in candidates],
            })
            row["pitch_uid"] = None
            row["catalog_identity_method"] = method or "none"
            row["catalog_identity_status"] = status
        resolved_rows.append(row)
    return resolved_rows, {"resolved": len(rows) - len(unresolved), "unresolved": unresolved}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_legacy_raw(
    path: str | Path,
    *,
    pitch_uid: str,
    video_asset_id: str,
    detection_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and describe an existing v1/v2 NPZ without rewriting any bytes."""
    raw_path = Path(path)
    result: dict[str, Any] = {
        "pitch_uid": pitch_uid,
        "video_asset_id": video_asset_id,
        "raw_path": str(raw_path.resolve()),
        "raw_file_sha256": None,
        "inference_version": "unknown",
        "schema_version": "unknown",
        "frame_count": None,
        "fps_reported": None,
        "width_px": None,
        "height_px": None,
        "frame_count_declared": None,
        "frame_count_decoded": None,
        "time_base_num": None,
        "time_base_den": None,
        "resolved_url": None,
        "sha256": None,
        "inference_version": "unknown",
        "joint_schema": "COCO17",
        "status": "review_required",
        "review_reasons": [],
        "detection_path": str(Path(detection_path).resolve()) if detection_path else None,
        "detection_status": "not_present",
    }
    if not raw_path.is_file():
        result["review_reasons"].append("raw_file_missing")
        return result
    result["raw_file_sha256"] = _sha256(raw_path)
    try:
        with np.load(raw_path, allow_pickle=False) as archive:
            files = set(archive.files)
            if "schema_version" in files:
                result["schema_version"] = str(np.asarray(archive["schema_version"]).item())
            if "inference_version" in files:
                result["inference_version"] = str(np.asarray(archive["inference_version"]).item())
            if "original_fps" in files:
                result["fps_reported"] = float(np.asarray(archive["original_fps"]).item())
            if "resolution" in files:
                resolution = np.asarray(archive["resolution"], dtype=int).reshape(-1)
                if resolution.size == 2:
                    result["width_px"], result["height_px"] = map(int, resolution)
            if "original_frame_count" in files:
                result["frame_count_decoded"] = int(np.asarray(archive["original_frame_count"]).item())
            if "declared_frame_count" in files:
                result["frame_count_declared"] = int(np.asarray(archive["declared_frame_count"]).item())
            if "time_base_num" in files:
                result["time_base_num"] = int(np.asarray(archive["time_base_num"]).item())
            if "time_base_den" in files:
                result["time_base_den"] = int(np.asarray(archive["time_base_den"]).item())
            if "resolved_video_url" in files:
                result["resolved_url"] = str(np.asarray(archive["resolved_video_url"]).item())
            if "video_sha256" in files:
                result["sha256"] = str(np.asarray(archive["video_sha256"]).item())
            if "video_id" in files:
                result["legacy_video_id"] = str(np.asarray(archive["video_id"]).item())
            if "keypoints_xy" not in files or "keypoint_scores" not in files:
                raise ValueError("keypoints_xy/keypoint_scores are missing")
            points = np.asarray(archive["keypoints_xy"])
            scores = np.asarray(archive["keypoint_scores"])
            if points.ndim != 3 or points.shape[1:] != (17, 2):
                raise ValueError(f"invalid COCO-17 keypoint shape: {points.shape}")
            if scores.shape != points.shape[:2]:
                raise ValueError(f"keypoint score shape {scores.shape} does not match {points.shape[:2]}")
            count = points.shape[0]
            result["frame_count"] = int(count)
            if "frame_indices" in files:
                frame_indices = np.asarray(archive["frame_indices"])
                if frame_indices.shape != (count,):
                    raise ValueError("frame_indices length does not match keypoints")
            if "pts" in files:
                pts = np.asarray(archive["pts"])
                if pts.shape != (count,):
                    raise ValueError("pts length does not match keypoints")
            if "time_base_num" in files and "time_base_den" in files:
                numerator = int(np.asarray(archive["time_base_num"]).item())
                denominator = int(np.asarray(archive["time_base_den"]).item())
                if numerator <= 0 or denominator <= 0:
                    raise ValueError("time_base must be positive")
            elif "pts" in files:
                result["review_reasons"].append("time_base_missing")
            if "timestamps_sec" in files and "pts" in files and "time_base_num" in files and "time_base_den" in files:
                expected = np.asarray(archive["pts"], dtype=np.float64) * int(np.asarray(archive["time_base_num"]).item()) / int(np.asarray(archive["time_base_den"]).item())
                actual = np.asarray(archive["timestamps_sec"], dtype=np.float64)
                if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-6, rtol=0):
                    raise ValueError("timestamps_sec does not preserve source PTS and time_base")
        if detection_path:
            det_path = Path(detection_path)
            if det_path.is_file():
                result["detection_status"] = "available"
                result["detection_file_sha256"] = _sha256(det_path)
            else:
                result["review_reasons"].append("detection_trace_missing")
        result["status"] = "linked" if not result["review_reasons"] else "review_required"
    except Exception as exc:
        result["review_reasons"].append(f"raw_validation_failed:{type(exc).__name__}:{exc}")
    return result


def inspect_manifest_rows(rows: list[dict[str, Any]], *, raw_root: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Backfill manifest links; unreadable records enter review without deletion."""
    base = Path(raw_root)
    assets: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        raw_path = Path(str(row.get("keypoint_file") or ""))
        if not raw_path.is_absolute():
            raw_path = base / raw_path
        supplied_pitch = str(row.get("pitch_uid") or row.get("play_id") or "").strip()
        supplied_asset = str(row.get("video_asset_id") or row.get("video_id") or "").strip()
        raw_sha = _sha256(raw_path) if raw_path.is_file() else None
        evidence_token = raw_sha or str(raw_path.resolve()) or f"manifest-row-{index}"
        identity_method = "manifest_pitch_id" if supplied_pitch else "legacy_raw_sha256_fallback" if raw_sha else "legacy_manifest_path_fallback"
        pitch_uid = supplied_pitch or "pitch-legacy-" + hashlib.sha256(evidence_token.encode()).hexdigest()
        asset_id = supplied_asset or "video-legacy-" + hashlib.sha256(("video:" + evidence_token).encode()).hexdigest()
        detection_path = row.get("detection_file")
        if detection_path and not Path(str(detection_path)).is_absolute():
            detection_path = base / str(detection_path)
        result = inspect_legacy_raw(raw_path, pitch_uid=pitch_uid, video_asset_id=asset_id, detection_path=detection_path)
        result["identity_method"] = identity_method
        result["identity_evidence"] = {"supplied_pitch_id": supplied_pitch or None,
                                       "supplied_video_asset_id": supplied_asset or None,
                                       "raw_file_sha256": raw_sha,
                                       "manifest_keypoint_path": str(raw_path)}
        links.append(result)
        assets.append({
            "video_asset_id": asset_id,
            "pitch_uid": pitch_uid,
            "identity_method": identity_method,
            "identity_evidence_json": json.dumps(result["identity_evidence"], sort_keys=True, ensure_ascii=False),
            "raw_keypoints_path": result["raw_path"],
            "raw_file_sha256": result["raw_file_sha256"],
            "raw_detection_path": result["detection_path"],
            "raw_detection_sha256": result.get("detection_file_sha256"),
            "source_url": row.get("video_link") or row.get("source_url"),
            "resolved_url": result["resolved_url"],
            "sha256": result["sha256"],
            "fps_reported": result["fps_reported"],
            "width_px": result["width_px"],
            "height_px": result["height_px"],
            "frame_count_declared": result["frame_count_declared"],
            "frame_count_decoded": result["frame_count_decoded"],
            "time_base_num": result["time_base_num"],
            "time_base_den": result["time_base_den"],
            "inference_version": result["inference_version"],
            "schema_version": result["schema_version"],
            "frame_count": result["frame_count"],
            "camera_view": row.get("camera_view") or "unknown",
            "status": result["status"],
        })
        if result["status"] != "linked":
            review.append({
                "pitch_uid": pitch_uid,
                "video_asset_id": asset_id,
                "review_reason": ";".join(result["review_reasons"]),
                "evidence_json": json.dumps(result, sort_keys=True, ensure_ascii=False),
                "review_status": "pending",
            })
    return {"video_assets": assets, "review_queue": review, "backfill_links": links}
