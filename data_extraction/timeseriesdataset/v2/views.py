"""Leakage-safe feature projections for prediction experiments."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np

DEFAULT_INPUT_FIELDS = {
    "pre_pitch": (
        "pitcher_mlbam_id", "p_throws", "batter_mlbam_id", "stand",
        "balls", "strikes", "outs_when_up", "inning", "inning_topbot",
        "on_1b", "on_2b", "on_3b", "home_team", "away_team", "venue_mlb_id",
    ),
    "pre_release": (
        "pitcher_mlbam_id", "p_throws", "batter_mlbam_id", "stand",
        "balls", "strikes", "outs_when_up", "inning", "inning_topbot",
        "on_1b", "on_2b", "on_3b", "home_team", "away_team", "venue_mlb_id",
        "pre_release_pose_uri",
    ),
    "at_release": (
        "pitcher_mlbam_id", "p_throws", "batter_mlbam_id", "stand",
        "balls", "strikes", "outs_when_up", "inning", "inning_topbot",
        "on_1b", "on_2b", "on_3b", "home_team", "away_team", "venue_mlb_id",
        "pre_release_pose_uri", "at_release_pose_uri",
    ),
}
POST_RELEASE_FIELDS = frozenset({
    "zone", "zone_source_raw", "zone_statcast_raw", "zone_mlb_feed_raw",
    "zone_field_status", "zone_vs_xy_consistency", "label_status", "label_source", "label_join_confidence",
    "target_type", "plate_crossing_reference", "zone_definition_version", "available_at",
    "plate_x", "plate_z", "plate_x_ft", "plate_z_ft",
    "release_speed", "release_speed_mph", "release_spin_rate", "release_spin_rate_rpm", "spin_axis", "spin_axis_deg",
    "release_pos_x", "release_pos_y", "release_pos_z", "release_pos_x_ft", "release_pos_y_ft", "release_pos_z_ft",
    "vx0", "vy0", "vz0", "ax", "ay", "az", "pfx_x", "pfx_z", "pitch_result", "description", "events",
    "vx0_ft_s", "vy0_ft_s", "vz0_ft_s", "ax_ft_s2", "ay_ft_s2", "az_ft_s2", "pfx_x_ft", "pfx_z_ft",
    "release_extension_ft", "effective_speed_mph", "arm_angle_deg", "api_break_x_arm_in",
    "api_break_z_with_gravity_in", "ball_flight_parameter_reference", "ball_trajectory_source",
    "ball_trajectory_model_version", "plate_x_mlb_feed_raw", "plate_z_mlb_feed_raw", "sz_top_ft", "sz_bot_ft",
    "sz_top_mlb_feed_raw", "sz_bot_mlb_feed_raw", "plate_z_normalized", "statcast_original_json",
    "type", "pitch_result_source", "post_release_pose_uri", "post_release_ball_track_uri",
})


def _validate_pose_window(record: Mapping[str, Any], field: str, *, at_release: bool = False) -> None:
    """Compare selected pose frames to original PTS and a manually verified release."""
    evidence = record.get(field.replace("_uri", "_evidence"))
    if not isinstance(evidence, Mapping) or not isinstance(evidence.get("release_event"), Mapping):
        raise ValueError(f"{field} requires source timing and a verified release event")
    event = evidence["release_event"]
    asset = record.get("video_asset_id")
    if not asset or evidence.get("source_video_asset_id") != asset or event.get("source_video_asset_id") != asset:
        raise ValueError("pose and release event must identify the same video asset")
    if event.get("manual_review_status") != "verified":
        raise ValueError("release event must be manually verified")

    def read_archive(path: Any, names: tuple[str, ...]) -> dict[str, np.ndarray]:
        if not isinstance(path, str) or "://" in path:
            raise ValueError("pose timing requires local NPZ paths")
        try:
            with np.load(path, allow_pickle=False) as data:
                return {name: np.asarray(data[name]) for name in names}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError("pose timing archive is unreadable or incomplete") from exc

    keys = ("frame_indices", "pts", "timestamps_sec", "keypoints_xy", "keypoint_scores")
    source = read_archive(evidence.get("source_path"), keys + ("time_base_num", "time_base_den"))
    selected = read_archive(record[field], keys)
    try:
        frames = np.asarray(source["frame_indices"], dtype=float)
        pts = np.asarray(source["pts"], dtype=float)
        times = np.asarray(source["timestamps_sec"], dtype=float)
        chosen = np.asarray(selected["frame_indices"], dtype=float)
        num, den = float(source["time_base_num"]), float(source["time_base_den"])
        release_frame, release_time = float(event["frame_index"]), float(event["timestamp_sec"])
        if (frames.ndim != 1 or not len(frames) or pts.shape != frames.shape or times.shape != frames.shape
                or chosen.ndim != 1 or not len(chosen) or not np.isfinite(frames).all()
                or not np.isfinite(pts).all() or not np.isfinite(times).all() or not np.isfinite(chosen).all()
                or not np.isfinite([num, den, release_frame, release_time]).all() or num <= 0 or den <= 0
                or not np.equal(frames, np.floor(frames)).all() or not np.equal(chosen, np.floor(chosen)).all()
                or np.any(np.diff(frames) <= 0) or np.any(np.diff(pts) <= 0) or np.any(np.diff(times) <= 0)
                or np.any(np.diff(chosen) <= 0) or not np.allclose(times, pts * num / den, rtol=0, atol=1e-6)):
            raise ValueError("invalid original frame timing")
        positions = np.searchsorted(frames, chosen)
        if np.any(positions >= len(frames)) or not np.array_equal(frames[positions], chosen):
            raise ValueError("selected frames do not match original frames")
        if source["keypoints_xy"].shape != (len(frames), 17, 2) or source["keypoint_scores"].shape != (len(frames), 17):
            raise ValueError("original pose does not match original frames")
        for name in keys[1:]:
            if not np.array_equal(selected[name], source[name][positions], equal_nan=True):
                raise ValueError(f"selected {name} does not match original frames")
        release_positions = np.flatnonzero(frames == release_frame)
        if len(release_positions) != 1 or not np.isclose(times[release_positions[0]], release_time, rtol=0, atol=1e-6):
            raise ValueError("release event does not match original frame timing")
        if np.any(times[positions] > release_time if at_release else times[positions] >= release_time):
            raise ValueError("pose includes frames at or after the allowed release boundary")
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError("invalid pose timing or release event") from exc


def export_pre_release_features(
    record: Mapping[str, Any],
    *,
    stage: str = "pre_release",
    allowed_fields: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Copy only stage-allowed fields; labels and measured outcomes are denied."""
    if stage not in DEFAULT_INPUT_FIELDS:
        raise ValueError(f"Unsupported feature stage: {stage}")
    safe_fields = set(DEFAULT_INPUT_FIELDS[stage])
    allowlist = tuple(allowed_fields) if allowed_fields is not None else DEFAULT_INPUT_FIELDS[stage]
    forbidden = set(allowlist) & POST_RELEASE_FIELDS
    unsupported = set(allowlist) - safe_fields
    if forbidden or unsupported:
        raise ValueError(
            f"unsafe {stage} fields; post-release/label={sorted(forbidden)}, not-allowlisted={sorted(unsupported)}"
        )
    result = {field: record[field] for field in allowlist if field in record and record[field] is not None}
    for field in ("pre_release_pose_uri", "at_release_pose_uri"):
        if field in result:
            _validate_pose_window(record, field, at_release=field == "at_release_pose_uri")
    return result


def validate_pre_release_feature_fields(fields: Iterable[str], *, stage: str = "pre_release") -> None:
    """Reject leakage when building a named training-view schema."""
    if stage not in DEFAULT_INPUT_FIELDS:
        raise ValueError(f"Unsupported feature stage: {stage}")
    allowed = set(DEFAULT_INPUT_FIELDS[stage])
    observed = set(fields)
    forbidden = observed & POST_RELEASE_FIELDS
    unsupported = observed - allowed
    if forbidden or unsupported:
        raise ValueError(
            f"Unsafe {stage} feature schema; post-release={sorted(forbidden)}, not_allowlisted={sorted(unsupported)}"
        )
