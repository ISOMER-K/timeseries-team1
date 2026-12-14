"""Build non-destructive analysis masks from verified raw 2D pose artifacts.

Raw pose and detection NPZ files are read-only inputs. Human-reviewed scene,
subject, and motion intervals are required before a frame can be marked as
confirmed analysis data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .raw_dataset_support import validate_detection_payload, validate_raw_payload


ANNOTATION_SCHEMA = "analysis_validity_annotations_v1"
OUTPUT_SCHEMA = "analysis_validity_v1"
ROBUST_QC_SCHEMA = "robust_qc_v1"
STATUS_VALUES = {"pass", "review", "fail", "not_applicable"}
REQUIRED_VIDEO_VERIFICATIONS = ("scene_verified", "pitcher_verified", "motion_segment_verified")
OPTIONAL_VIDEO_VERIFICATIONS = ("handedness_verified", "camera_view_verified", "release_verified")
VIDEO_VERIFICATIONS = REQUIRED_VIDEO_VERIFICATIONS + OPTIONAL_VIDEO_VERIFICATIONS

# These exclusions are scoped to the exact catalog asset and source video hash.
# They only seed review annotations; they never mark any remaining frames as pass.
KNOWN_SOURCE_ISSUES = {
    "video-d4557437bb7a63bf68a15168b4b4e09d5e843f43d118f91ace848fc74affc0a1": {
        "video_id": "play-06630236-0496-0023-000c-f08cd117d70a",
        "source_video_sha256": "73e9683bd5de5de3e9535828bd08fe013b8d5d8e7db0d8e2739a1f12edb25ce9",
        "interval": {"start_frame": 25, "end_frame": 168,
                     "reason": "confirmed_studio_scene_before_field_cut"},
    },
    "video-d32300853b3c1212fe0921d48ebbdc27f771ef8f329f6f922b84e28931cc98e1": {
        "video_id": "play-39c45714-7e4b-49e8-a35e-f0c9d37cdeba",
        "source_video_sha256": "4893ef5ab4eef6f2a50f36000d2493d91cae381f31efedbbd61ac1568e307cd8",
        "entire_selected_interval_is_wrong_subject": True,
        "reason": "user_confirmed_selected_pose_tracks_batter_not_pitcher",
    },
}


@dataclass(frozen=True)
class AnalysisValidityConfig:
    confidence_threshold: float = 0.30
    timestamp_gap_factor: float = 1.5
    version: str = OUTPUT_SCHEMA

    def __post_init__(self) -> None:
        if not np.isfinite(self.confidence_threshold) or not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        if not np.isfinite(self.timestamp_gap_factor) or self.timestamp_gap_factor <= 1:
            raise ValueError("timestamp_gap_factor must be greater than 1.")
        if not self.version.strip():
            raise ValueError("version cannot be empty.")


@dataclass(frozen=True)
class RobustPoseQCConfig:
    """Conservative, mask-only temporal QC defaults for the pilot clips."""

    window_sec: float = 0.20
    minimum_window_samples: int = 5
    review_robust_z: float = 4.0
    strong_robust_z: float = 6.0
    limb_robust_z: float = 6.0
    strong_confidence_threshold: float = 0.50
    track_center_jump_ratio: float = 0.50
    track_iou_threshold: float = 0.10
    track_scale_ratio: float = 2.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.window_sec) or self.window_sec <= 0:
            raise ValueError("window_sec must be positive and finite.")
        if self.minimum_window_samples < 3:
            raise ValueError("minimum_window_samples must be at least 3.")
        if not 0 < self.review_robust_z < self.strong_robust_z:
            raise ValueError("Robust z thresholds must satisfy 0 < review < strong.")
        if self.limb_robust_z <= 0 or not 0 < self.strong_confidence_threshold <= 1:
            raise ValueError("Limb threshold must be positive and confidence threshold must be in (0, 1].")
        if self.track_center_jump_ratio <= 0 or not 0 <= self.track_iou_threshold <= 1 or self.track_scale_ratio <= 1:
            raise ValueError("Invalid bbox continuity thresholds.")


COCO_BONES = (
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (5, 6), (11, 12),
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def _scalar(payload: Mapping[str, Any], name: str, default: Any = None) -> Any:
    value = payload.get(name)
    if value is None:
        return default
    array = np.asarray(value)
    if array.ndim != 0:
        return default
    value = array.item()
    return value.item() if isinstance(value, np.generic) else value


def _status(annotation: Mapping[str, Any], name: str) -> str:
    raw = annotation.get(name, "review")
    value = str(raw or "review").strip().casefold()
    if value not in STATUS_VALUES:
        raise ValueError(f"Unsupported {name} status {raw!r}; use pass/review/fail/not_applicable.")
    return value


def _intervals(value: Any, *, name: str, source_frame_count: int) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of inclusive source-frame intervals.")
    result: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"Each {name} entry must be an object.")
        start, end = item.get("start_frame"), item.get("end_frame")
        if isinstance(start, bool) or isinstance(end, bool):
            raise ValueError(f"{name} frame bounds must be integers.")
        try:
            start, end = int(start), int(end)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} frame bounds must be integers.") from exc
        if start < 0 or end < start or end >= source_frame_count:
            raise ValueError(f"{name} interval [{start}, {end}] is outside source frames 0..{source_frame_count - 1}.")
        normalized = dict(item)
        normalized["start_frame"] = start
        normalized["end_frame"] = end
        if not str(normalized.get("reason") or "").strip():
            raise ValueError(f"Every {name} interval needs a non-empty reason.")
        result.append(normalized)
    return result


def _interval_mask(frame_indices: np.ndarray, intervals: Sequence[Mapping[str, Any]]) -> np.ndarray:
    mask = np.zeros(len(frame_indices), dtype=bool)
    for interval in intervals:
        mask |= (frame_indices >= int(interval["start_frame"])) & (frame_indices <= int(interval["end_frame"]))
    return mask


def _valid_runs(
    mask: np.ndarray,
    frame_indices: np.ndarray,
    timestamps_sec: np.ndarray,
    pts: np.ndarray,
    split_before: np.ndarray,
) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    current: list[int] = []
    for index, is_valid in enumerate(mask):
        split = bool(index and (split_before[index] or frame_indices[index] != frame_indices[index - 1] + 1))
        if (not is_valid or split) and current:
            runs.append(current)
            current = []
        if is_valid:
            current.append(index)
    if current:
        runs.append(current)
    result = []
    for segment_id, positions in enumerate(runs):
        first, last = positions[0], positions[-1]
        result.append({
            "segment_id": segment_id,
            "start_frame": int(frame_indices[first]),
            "end_frame": int(frame_indices[last]),
            "start_pts": int(pts[first]),
            "end_pts": int(pts[last]),
            "start_timestamp_sec": float(timestamps_sec[first]),
            "end_timestamp_sec": float(timestamps_sec[last]),
            "frame_count": len(positions),
            "velocity_eligible": len(positions) >= 2,
        })
    return result


def _segment_ids(frame_indices: np.ndarray, segments: Sequence[Mapping[str, Any]]) -> np.ndarray:
    ids = np.full(len(frame_indices), -1, dtype=np.int32)
    for segment in segments:
        inside = (frame_indices >= int(segment["start_frame"])) & (frame_indices <= int(segment["end_frame"]))
        ids[inside] = int(segment["segment_id"])
    return ids


def _max_false_gap_seconds(mask: np.ndarray, times: np.ndarray) -> float | None:
    if not len(mask) or not np.any(~mask):
        return 0.0 if len(mask) else None
    median_dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    longest = 0.0
    start = None
    for index, valid in enumerate(mask):
        if not valid and start is None:
            start = index
        if valid and start is not None:
            end = index - 1
            longest = max(longest, float(times[end] - times[start] + median_dt))
            start = None
    if start is not None:
        longest = max(longest, float(times[-1] - times[start] + median_dt))
    return longest


def _bbox_iou(first: np.ndarray, second: np.ndarray) -> float:
    x1 = max(float(first[0]), float(second[0]))
    y1 = max(float(first[1]), float(second[1]))
    x2 = min(float(first[2]), float(second[2]))
    y2 = min(float(first[3]), float(second[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_first = max(0.0, float(first[2] - first[0])) * max(0.0, float(first[3] - first[1]))
    area_second = max(0.0, float(second[2] - second[0])) * max(0.0, float(second[3] - second[1]))
    union = area_first + area_second - intersection
    return intersection / union if union > 0 else 0.0


def _local_robust_z(
    values: np.ndarray,
    valid: np.ndarray,
    times: np.ndarray,
    segment_ids: np.ndarray,
    *,
    window_sec: float,
    minimum_samples: int,
) -> np.ndarray:
    """Centered Hampel-style robust scores; never compares across segments."""
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(values)
    result = np.full(values.shape, np.nan, dtype=np.float64)
    half_window = window_sec / 2.0
    for index in np.flatnonzero(valid):
        local = (
            valid
            & (segment_ids == segment_ids[index])
            & (np.abs(times - times[index]) <= half_window + 1e-12)
        )
        sample = values[local]
        if len(sample) < minimum_samples:
            continue
        median = float(np.median(sample))
        mad = float(np.median(np.abs(sample - median)))
        scale = 1.4826 * mad
        if scale <= np.finfo(np.float64).eps:
            scale = max(abs(median) * 0.01, np.finfo(np.float64).eps)
        result[index] = abs(float(values[index]) - median) / scale
    return result


def derive_robust_pose_qc(
    *,
    frame_indices: Any,
    timestamps_sec: Any,
    keypoints_xy: Any,
    keypoint_scores: Any,
    joint_valid_mask: Any,
    boxes_xyxy: Any = None,
    scene_cut_flags: Any = None,
    image_width: int,
    image_height: int,
    config: RobustPoseQCConfig | None = None,
) -> dict[str, Any]:
    """Derive time-aware pose and tracking risk masks without changing Raw Pose.

    Single-signal temporal anomalies are review flags. A joint is excluded from
    the robust mask only when a strong motion anomaly is corroborated by a
    strong limb-length anomaly. Bbox discontinuities split segments and request
    review; they do not by themselves prove an identity switch.
    """
    config = config or RobustPoseQCConfig()
    frames = np.asarray(frame_indices, dtype=np.int64)
    times = np.asarray(timestamps_sec, dtype=np.float64)
    points = np.asarray(keypoints_xy, dtype=np.float32)
    scores = np.asarray(keypoint_scores, dtype=np.float32)
    valid = np.asarray(joint_valid_mask, dtype=bool)
    cuts = np.zeros(len(frames), dtype=bool) if scene_cut_flags is None else np.asarray(scene_cut_flags, dtype=bool)
    frame_count = len(frames)
    if frames.ndim != 1 or frame_count == 0 or times.shape != (frame_count,):
        raise ValueError("Robust QC requires non-empty aligned frame and timestamp vectors.")
    if points.shape != (frame_count, 17, 2) or scores.shape != (frame_count, 17) or valid.shape != (frame_count, 17):
        raise ValueError("Robust QC expects COCO-17 XY/scores/valid arrays aligned as [T,17,2]/[T,17].")
    if cuts.shape != (frame_count,) or image_width <= 0 or image_height <= 0:
        raise ValueError("Scene-cut flags and image dimensions must align with the pose timeline.")
    if not np.isfinite(times).all() or (frame_count > 1 and np.any(np.diff(times) <= 0)):
        raise ValueError("Robust QC timestamps must be finite and strictly increasing.")
    if frame_count > 1 and np.any(np.diff(frames) <= 0):
        raise ValueError("Robust QC source frame indices must be strictly increasing.")

    boxes = None
    if boxes_xyxy is not None:
        boxes = np.asarray(boxes_xyxy, dtype=np.float64)
        if boxes.shape != (frame_count, 4):
            raise ValueError("boxes_xyxy must have shape [T,4].")
    box_valid = np.zeros(frame_count, dtype=bool)
    box_heights = np.full(frame_count, np.nan, dtype=np.float64)
    if boxes is not None:
        box_valid = (
            np.isfinite(boxes).all(axis=1)
            & (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
        )
        box_heights[box_valid] = boxes[box_valid, 3] - boxes[box_valid, 1]

    positive_deltas = np.diff(times)
    median_dt = float(np.median(positive_deltas)) if len(positive_deltas) else None
    gap_limit = median_dt * 1.5 if median_dt is not None else None
    base_split_before = np.zeros(frame_count, dtype=bool)
    if frame_count > 1:
        base_split_before[1:] |= np.diff(frames) != 1
        base_split_before[1:] |= cuts[1:]
        if gap_limit is not None:
            base_split_before[1:] |= positive_deltas > gap_limit
    base_segment_ids = np.cumsum(base_split_before, dtype=np.int64)

    body_scale = np.full(frame_count, float(image_height), dtype=np.float64)
    body_scale_fallback = np.ones(frame_count, dtype=bool)
    if boxes is not None and box_valid.any():
        for index in range(frame_count):
            local = (
                box_valid
                & (base_segment_ids == base_segment_ids[index])
                & (np.abs(times - times[index]) <= config.window_sec / 2.0 + 1e-12)
            )
            if local.any():
                body_scale[index] = float(np.median(box_heights[local]))
                body_scale_fallback[index] = False
    body_scale = np.maximum(body_scale, 1.0)

    track_break = np.zeros(frame_count, dtype=bool)
    if boxes is not None and frame_count > 1:
        for index in range(1, frame_count):
            if base_split_before[index] or not (box_valid[index - 1] and box_valid[index]):
                continue
            first, second = boxes[index - 1], boxes[index]
            first_center = np.asarray([(first[0] + first[2]) / 2.0, (first[1] + first[3]) / 2.0])
            second_center = np.asarray([(second[0] + second[2]) / 2.0, (second[1] + second[3]) / 2.0])
            local_height = max((box_heights[index - 1] + box_heights[index]) / 2.0, 1.0)
            center_jump = float(np.linalg.norm(second_center - first_center) / local_height)
            scale_ratio = max(
                box_heights[index] / box_heights[index - 1],
                box_heights[index - 1] / box_heights[index],
            )
            track_break[index] = (
                center_jump > config.track_center_jump_ratio
                and (_bbox_iou(first, second) < config.track_iou_threshold or scale_ratio > config.track_scale_ratio)
            )

    segment_break_before = base_split_before | track_break
    segment_ids = np.cumsum(segment_break_before, dtype=np.int64)
    velocity = np.full((frame_count, 17), np.nan, dtype=np.float64)
    acceleration = np.full((frame_count, 17), np.nan, dtype=np.float64)
    for index in range(1, frame_count):
        dt = float(times[index] - times[index - 1])
        if segment_break_before[index] or dt <= 0:
            continue
        usable = valid[index] & valid[index - 1]
        scale = max((body_scale[index] + body_scale[index - 1]) / 2.0, 1.0)
        velocity[index, usable] = np.linalg.norm(points[index, usable] - points[index - 1, usable], axis=1) / scale / dt
    for index in range(2, frame_count):
        dt = float(times[index] - times[index - 1])
        if segment_break_before[index] or segment_break_before[index - 1] or dt <= 0:
            continue
        usable = np.isfinite(velocity[index]) & np.isfinite(velocity[index - 1])
        acceleration[index, usable] = np.abs(velocity[index, usable] - velocity[index - 1, usable]) / dt

    velocity_z = np.full((frame_count, 17), np.nan, dtype=np.float64)
    acceleration_z = np.full((frame_count, 17), np.nan, dtype=np.float64)
    motion_review = np.zeros((frame_count, 17), dtype=bool)
    motion_outlier = np.zeros((frame_count, 17), dtype=bool)
    for joint in range(17):
        velocity_z[:, joint] = _local_robust_z(
            velocity[:, joint], np.isfinite(velocity[:, joint]), times, segment_ids,
            window_sec=config.window_sec, minimum_samples=config.minimum_window_samples,
        )
        acceleration_z[:, joint] = _local_robust_z(
            acceleration[:, joint], np.isfinite(acceleration[:, joint]), times, segment_ids,
            window_sec=config.window_sec, minimum_samples=config.minimum_window_samples,
        )
    motion_score_z = np.fmax(velocity_z, acceleration_z)
    finite_motion_score = np.isfinite(motion_score_z)
    motion_review[finite_motion_score] = motion_score_z[finite_motion_score] >= config.review_robust_z
    motion_outlier[finite_motion_score] = motion_score_z[finite_motion_score] >= config.strong_robust_z

    limb_score_z = np.full((frame_count, len(COCO_BONES)), np.nan, dtype=np.float64)
    limb_outlier = np.zeros((frame_count, len(COCO_BONES)), dtype=bool)
    limb_review = np.zeros((frame_count, len(COCO_BONES)), dtype=bool)
    limb_joint_anomaly = np.zeros((frame_count, 17), dtype=bool)
    for bone_index, (first_joint, second_joint) in enumerate(COCO_BONES):
        bone_valid = valid[:, first_joint] & valid[:, second_joint]
        lengths = np.full(frame_count, np.nan, dtype=np.float64)
        lengths[bone_valid] = (
            np.linalg.norm(points[bone_valid, first_joint] - points[bone_valid, second_joint], axis=1)
            / body_scale[bone_valid]
        )
        limb_score_z[:, bone_index] = _local_robust_z(
            lengths, bone_valid, times, segment_ids,
            window_sec=config.window_sec, minimum_samples=config.minimum_window_samples,
        )
        limb_review[:, bone_index] = limb_score_z[:, bone_index] >= config.review_robust_z
        limb_outlier[:, bone_index] = limb_score_z[:, bone_index] >= config.limb_robust_z
        limb_joint_anomaly[:, first_joint] |= limb_outlier[:, bone_index]
        limb_joint_anomaly[:, second_joint] |= limb_outlier[:, bone_index]

    corroborated = motion_outlier & limb_joint_anomaly
    robust_joint = valid & ~corroborated
    weak_joint = valid & np.isfinite(scores) & (scores < config.strong_confidence_threshold)
    strong_joint = valid & np.isfinite(scores) & (scores >= config.strong_confidence_threshold)
    frame_review = motion_review.any(axis=1) | limb_review.any(axis=1) | track_break
    motion_score_sample_count = int(finite_motion_score.sum())
    qc_status = (
        "review" if frame_review.any()
        else "pass" if motion_score_sample_count
        else "not_applicable"
    )
    return {
        "velocity_norm": velocity.astype(np.float32),
        "acceleration_norm": acceleration.astype(np.float32),
        "velocity_robust_z": velocity_z.astype(np.float32),
        "acceleration_robust_z": acceleration_z.astype(np.float32),
        "motion_review_mask": motion_review,
        "motion_outlier_mask": motion_outlier,
        "limb_robust_z": limb_score_z.astype(np.float32),
        "limb_review_mask": limb_review,
        "limb_outlier_mask": limb_outlier,
        "limb_joint_anomaly_mask": limb_joint_anomaly,
        "track_break_mask": track_break,
        "segment_break_before_mask": segment_break_before,
        "robust_joint_mask": robust_joint,
        "corroborated_joint_outlier_mask": corroborated,
        "weak_joint_mask": weak_joint,
        "strong_joint_mask": strong_joint,
        "robust_frame_review_mask": frame_review,
        "body_scale_px": body_scale.astype(np.float32),
        "body_scale_fallback_mask": body_scale_fallback,
        "imputed_mask": np.zeros((frame_count, 17), dtype=bool),
        "robust_qc_status": qc_status,
        "bbox_continuity_status": "review" if track_break.any() else "pass" if boxes is not None and box_valid.sum() >= 2 else "not_available",
        "track_break_count": int(track_break.sum()),
        "motion_review_joint_count": int(motion_review.sum()),
        "motion_outlier_joint_count": int(motion_outlier.sum()),
        "motion_score_sample_count": motion_score_sample_count,
        "limb_review_count": int(limb_review.sum()),
        "limb_outlier_count": int(limb_outlier.sum()),
        "corroborated_joint_outlier_count": int(corroborated.sum()),
        "robust_valid_joint_ratio": float(robust_joint.mean()) if robust_joint.size else 0.0,
    }


def derive_analysis_masks(
    *,
    frame_indices: Any,
    timestamps_sec: Any,
    keypoints_xy: Any,
    keypoint_scores: Any,
    pose_valid_mask: Any,
    detector_missed: Any,
    scene_cut_flags: Any,
    image_width: int,
    image_height: int,
    throwing_hand: str | None,
    annotation: Mapping[str, Any],
    pts: Any = None,
    config: AnalysisValidityConfig | None = None,
    boxes_xyxy: Any = None,
    robust_config: RobustPoseQCConfig | None = None,
) -> dict[str, Any]:
    """Build candidate and manually confirmed masks without altering Raw Pose.

    Source-frame intervals are inclusive. Missing review states remain review;
    high confidence, field-scene evidence, or a known throwing hand do not turn
    them into pass.
    """
    config = config or AnalysisValidityConfig()
    frames = np.asarray(frame_indices, dtype=np.int64)
    times = np.asarray(timestamps_sec, dtype=np.float64)
    points = np.asarray(keypoints_xy, dtype=np.float32)
    scores = np.asarray(keypoint_scores, dtype=np.float32)
    pose_ok = np.asarray(pose_valid_mask, dtype=bool)
    missed = np.asarray(detector_missed, dtype=bool)
    cuts = np.asarray(scene_cut_flags, dtype=bool)
    pts_array = np.asarray(pts if pts is not None else frames, dtype=np.int64)
    frame_count = len(frames)
    if frames.ndim != 1 or not frame_count or times.shape != (frame_count,) or pts_array.shape != (frame_count,):
        raise ValueError("frame_indices, timestamps_sec, and pts must be non-empty aligned vectors.")
    if points.shape != (frame_count, 17, 2) or scores.shape != (frame_count, 17):
        raise ValueError("COCO-17 arrays must have shapes [T,17,2] and [T,17].")
    if pose_ok.shape == (frame_count,):
        pose_ok = np.broadcast_to(pose_ok[:, None], (frame_count, 17))
    if pose_ok.shape != (frame_count, 17) or missed.shape != (frame_count,) or cuts.shape != (frame_count,):
        raise ValueError("Pose validity must align to [T] or [T,17], and detector miss/cut masks to [T].")
    if frame_count > 1 and (np.any(np.diff(times) <= 0) or np.any(np.diff(pts_array) <= 0)):
        raise ValueError("Raw timestamps and PTS must be strictly increasing for analysis.")
    if not np.isfinite(times).all():
        raise ValueError("Raw timestamps must be finite for analysis.")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")

    source_frame_count = int(annotation.get("source_frame_count") or (int(frames.max()) + 1))
    accepted = _intervals(annotation.get("accepted_intervals", []), name="accepted_intervals", source_frame_count=source_frame_count)
    excluded = _intervals(annotation.get("excluded_intervals", []), name="excluded_intervals", source_frame_count=source_frame_count)
    accepted_mask = _interval_mask(frames, accepted)
    excluded_mask = _interval_mask(frames, excluded)
    if accepted:
        for interval in accepted:
            if not str(interval.get("reviewer") or "").strip():
                raise ValueError("Accepted intervals require a reviewer identity.")
    candidate_frame_mask = ~excluded_mask
    if accepted:
        candidate_frame_mask &= accepted_mask

    finite_xy = np.isfinite(points).all(axis=2)
    finite_score = np.isfinite(scores)
    in_bounds = (
        (points[:, :, 0] >= 0) & (points[:, :, 0] < image_width)
        & (points[:, :, 1] >= 0) & (points[:, :, 1] < image_height)
    )
    joint_valid_mask = (
        finite_xy & finite_score & (scores >= config.confidence_threshold) & (scores > 0)
        & in_bounds & pose_ok & ~missed[:, None]
    )
    candidate_joint_mask = joint_valid_mask & candidate_frame_mask[:, None]

    statuses = {name: _status(annotation, name) for name in VIDEO_VERIFICATIONS}
    required_statuses = [statuses[name] for name in REQUIRED_VIDEO_VERIFICATIONS]
    manual_interval_reviewed = bool(accepted) and all(
        str(item.get("reviewer") or "").strip() for item in accepted
    )
    ready_gate = all(status == "pass" for status in required_statuses) and manual_interval_reviewed
    analysis_frame_mask = candidate_frame_mask.copy() if ready_gate else np.zeros(frame_count, dtype=bool)
    analysis_joint_mask = joint_valid_mask & analysis_frame_mask[:, None]

    positive_deltas = np.diff(times)
    median_dt = float(np.median(positive_deltas)) if len(positive_deltas) else None
    gap_threshold = median_dt * config.timestamp_gap_factor if median_dt is not None else None
    time_gap_before = np.zeros(frame_count, dtype=bool)
    if gap_threshold is not None and len(positive_deltas):
        time_gap_before[1:] = positive_deltas > gap_threshold
    robust_qc = derive_robust_pose_qc(
        frame_indices=frames,
        timestamps_sec=times,
        keypoints_xy=points,
        keypoint_scores=scores,
        joint_valid_mask=joint_valid_mask,
        boxes_xyxy=boxes_xyxy,
        scene_cut_flags=cuts,
        image_width=image_width,
        image_height=image_height,
        config=robust_config,
    )
    split_before = cuts | time_gap_before | robust_qc["track_break_mask"]
    candidate_segments = _valid_runs(candidate_frame_mask, frames, times, pts_array, split_before)
    analysis_segments = _valid_runs(analysis_frame_mask, frames, times, pts_array, split_before)
    candidate_segment_id = _segment_ids(frames, candidate_segments)
    analysis_segment_id = _segment_ids(frames, analysis_segments)

    hand = str(throwing_hand or "").strip().upper()
    triplet_indices = {"L": (5, 7, 9), "R": (6, 8, 10)}.get(hand)
    if triplet_indices is None:
        throwing_arm_mask = np.zeros(frame_count, dtype=bool)
        throwing_arm_ratio = None
        analysis_throwing_arm_ratio = None
    else:
        throwing_arm_mask = candidate_joint_mask[:, list(triplet_indices)].all(axis=1)
        denominator = int(candidate_frame_mask.sum())
        throwing_arm_ratio = float(throwing_arm_mask.sum() / denominator) if denominator else None
        analysis_denominator = int(analysis_frame_mask.sum())
        analysis_throwing_arm_ratio = (
            float((analysis_joint_mask[:, list(triplet_indices)].all(axis=1) & analysis_frame_mask).sum() / analysis_denominator)
            if analysis_denominator else None
        )

    release_event = annotation.get("release_event")
    release_status = statuses["release_verified"]
    release_position = None
    release_reasons: list[str] = []
    if release_status == "pass":
        if not isinstance(release_event, Mapping):
            release_reasons.append("release_event_missing")
        else:
            event_frame = release_event.get("frame_index")
            event_pts = release_event.get("pts")
            event_time = release_event.get("timestamp_sec")
            matches = np.flatnonzero(frames == event_frame) if event_frame is not None else np.asarray([], dtype=int)
            if len(matches) != 1:
                release_reasons.append("release_frame_not_in_raw_pose")
            else:
                release_position = int(matches[0])
                if event_pts is None or int(event_pts) != int(pts_array[release_position]):
                    release_reasons.append("release_pts_mismatch")
                if event_time is None or not np.isclose(float(event_time), float(times[release_position]), rtol=0.0, atol=1e-6):
                    release_reasons.append("release_timestamp_mismatch")
                if not candidate_frame_mask[release_position]:
                    release_reasons.append("release_frame_excluded_from_motion_segment")
        if release_reasons:
            statuses["release_verified"] = "review"

    pre_release_frame_mask = np.zeros(frame_count, dtype=bool)
    if statuses["release_verified"] == "pass" and release_position is not None and ready_gate:
        pre_release_frame_mask = analysis_frame_mask & (np.arange(frame_count) < release_position)

    fail_required = any(status == "fail" for status in required_statuses)
    if fail_required:
        within_clip_status = "fail"
    elif ready_gate and int(analysis_joint_mask.sum()) > 0:
        within_clip_status = "pass"
    elif ready_gate and int(candidate_frame_mask.sum()) > 0:
        within_clip_status = "fail"
    else:
        within_clip_status = "review"

    review_reasons = []
    for name, status in statuses.items():
        if status == "review":
            review_reasons.append(f"{name}_review_required")
        elif status == "fail":
            review_reasons.append(f"{name}_failed")
    review_reasons.extend(release_reasons)
    if not accepted:
        review_reasons.append("accepted_motion_interval_missing")
    if not int(candidate_joint_mask.sum()):
        review_reasons.append("no_candidate_valid_joints")
    if ready_gate and int(candidate_frame_mask.sum()) > 0 and not int(analysis_joint_mask.sum()):
        review_reasons.append("no_valid_joints_in_accepted_interval")
    if len(times) > 1 and np.any(time_gap_before):
        review_reasons.append("timestamp_gaps_split_segments")
    if np.any(cuts):
        review_reasons.append("scene_cuts_split_segments")
    if robust_qc["robust_frame_review_mask"].any():
        review_reasons.append("robust_temporal_anomaly_review_required")
    if robust_qc["bbox_continuity_status"] == "not_available":
        review_reasons.append("bbox_continuity_not_available")

    candidate_keypoints = np.where(candidate_joint_mask[:, :, None], points, np.nan).astype(np.float32)
    analysis_keypoints = np.where(analysis_joint_mask[:, :, None], points, np.nan).astype(np.float32)
    robust_candidate_joint_mask = candidate_joint_mask & robust_qc["robust_joint_mask"]
    robust_analysis_joint_mask = analysis_joint_mask & robust_qc["robust_joint_mask"]
    robust_analysis_keypoints = np.where(robust_analysis_joint_mask[:, :, None], points, np.nan).astype(np.float32)
    robust_candidate_frame_mask = candidate_frame_mask & robust_candidate_joint_mask.any(axis=1)
    imputed_mask = np.zeros_like(joint_valid_mask, dtype=bool)
    legacy_ratio = annotation.get("legacy_throwing_arm_confident_ratio")
    if legacy_ratio is not None:
        try:
            legacy_ratio = float(legacy_ratio)
        except (TypeError, ValueError):
            legacy_ratio = None
    wrist_index = {"L": 9, "R": 10}.get(hand)
    if wrist_index is None:
        throwing_wrist_ratio = None
        analysis_throwing_wrist_ratio = None
    else:
        candidate_count = int(candidate_frame_mask.sum())
        analysis_count = int(analysis_frame_mask.sum())
        throwing_wrist_ratio = (
            float(candidate_joint_mask[:, wrist_index].sum() / candidate_count) if candidate_count else None
        )
        analysis_throwing_wrist_ratio = (
            float(analysis_joint_mask[:, wrist_index].sum() / analysis_count) if analysis_count else None
        )

    return {
        "frame_indices": frames.copy(),
        "pts": pts_array.copy(),
        "timestamps_sec": times.copy(),
        "candidate_frame_mask": candidate_frame_mask,
        "analysis_frame_mask": analysis_frame_mask,
        "joint_valid_mask": joint_valid_mask,
        "candidate_joint_mask": candidate_joint_mask,
        "analysis_joint_mask": analysis_joint_mask,
        "robust_candidate_frame_mask": robust_candidate_frame_mask,
        "robust_candidate_joint_mask": robust_candidate_joint_mask,
        "robust_analysis_joint_mask": robust_analysis_joint_mask,
        "robust_analysis_keypoints_xy": robust_analysis_keypoints,
        "pre_release_frame_mask": pre_release_frame_mask,
        "time_gap_before_mask": time_gap_before,
        "scene_cut_before_mask": cuts.copy(),
        "imputed_mask": imputed_mask,
        "candidate_keypoints_xy": candidate_keypoints,
        "analysis_keypoints_xy": analysis_keypoints,
        "candidate_segments": candidate_segments,
        "analysis_segments": analysis_segments,
        "candidate_segment_id": candidate_segment_id,
        "analysis_segment_id": analysis_segment_id,
        **{
            key: value
            for key, value in robust_qc.items()
            if isinstance(value, np.ndarray) and key != "imputed_mask"
        },
        "verification_status": statuses,
        "within_clip_status": within_clip_status,
        "analysis_validity_status": within_clip_status,
        "manual_review_status": "reviewed" if ready_gate else "review_required",
        "machine_validation_status": {
            "raw_detection_timeline": "pass",
            "joint_mask_applied": "pass",
            "robust_temporal_qc": robust_qc["robust_qc_status"],
            "bbox_continuity": robust_qc["bbox_continuity_status"],
        },
        "comparison_status": (
            "fail" if within_clip_status == "fail"
            or statuses["handedness_verified"] == "fail"
            or statuses["camera_view_verified"] == "fail"
            else "pass" if within_clip_status == "pass"
            and statuses["handedness_verified"] == "pass"
            and statuses["camera_view_verified"] == "pass" else "review"
        ),
        "release_aligned_status": (
            "fail" if within_clip_status == "fail" or statuses["release_verified"] == "fail"
            else "pass" if within_clip_status == "pass" and statuses["release_verified"] == "pass"
            else "review"
        ),
        "release_verified": statuses["release_verified"],
        "release_event": dict(release_event) if isinstance(release_event, Mapping) else None,
        "release_reasons": release_reasons,
        "review_reasons": sorted(set(review_reasons)),
        "confidence_threshold": float(config.confidence_threshold),
        "timestamp_gap_factor": float(config.timestamp_gap_factor),
        "median_frame_interval_sec": median_dt,
        "timestamp_gap_threshold_sec": gap_threshold,
        "raw_joint_valid_ratio": float(joint_valid_mask.mean()) if joint_valid_mask.size else 0.0,
        "candidate_joint_valid_ratio": float(candidate_joint_mask.mean()) if candidate_joint_mask.size else 0.0,
        "analysis_joint_valid_ratio": float(analysis_joint_mask.mean()) if analysis_joint_mask.size else 0.0,
        "candidate_frame_count": int(candidate_frame_mask.sum()),
        "analysis_frame_count": int(analysis_frame_mask.sum()),
        "excluded_frame_count": int(excluded_mask.sum()),
        "out_of_bounds_confident_joint_count": int((finite_xy & finite_score & (scores >= config.confidence_threshold) & (scores > 0) & ~in_bounds).sum()),
        "throwing_hand": hand if hand in {"L", "R"} else "unknown",
        "throwing_arm_triplet_valid_ratio": throwing_arm_ratio,
        "analysis_throwing_arm_triplet_valid_ratio": analysis_throwing_arm_ratio,
        "throwing_wrist_valid_ratio": throwing_wrist_ratio,
        "analysis_throwing_wrist_valid_ratio": analysis_throwing_wrist_ratio,
        "legacy_throwing_arm_confident_ratio": legacy_ratio,
        "longest_candidate_throwing_arm_gap_sec": _max_false_gap_seconds(throwing_arm_mask, times) if triplet_indices else None,
        "robust_qc_status": robust_qc["robust_qc_status"],
        "bbox_continuity_status": robust_qc["bbox_continuity_status"],
        "track_break_count": robust_qc["track_break_count"],
        "motion_review_joint_count": robust_qc["motion_review_joint_count"],
        "motion_outlier_joint_count": robust_qc["motion_outlier_joint_count"],
        "motion_score_sample_count": robust_qc["motion_score_sample_count"],
        "limb_review_count": robust_qc["limb_review_count"],
        "limb_outlier_count": robust_qc["limb_outlier_count"],
        "corroborated_joint_outlier_count": robust_qc["corroborated_joint_outlier_count"],
        "robust_valid_joint_ratio": robust_qc["robust_valid_joint_ratio"],
    }


def build_analysis_validity(
    raw: Mapping[str, Any],
    detection: Mapping[str, Any],
    annotation: Mapping[str, Any],
    *,
    raw_sha256: str,
    detection_sha256: str,
    config: AnalysisValidityConfig | None = None,
    robust_config: RobustPoseQCConfig | None = None,
) -> dict[str, Any]:
    video_id = str(_scalar(raw, "video_id", ""))
    if not video_id or str(annotation.get("video_id") or "") != video_id:
        raise ValueError("Annotation video_id must exactly match the raw pose video_id.")
    if str(annotation.get("source_pose_sha256") or "") != raw_sha256:
        raise ValueError("Annotation source_pose_sha256 does not match this immutable Raw NPZ.")
    if str(annotation.get("source_detection_sha256") or "") != detection_sha256:
        raise ValueError("Annotation source_detection_sha256 does not match this immutable detection trace.")
    validate_raw_payload(raw, expected_video_id=video_id)
    validate_detection_payload(detection, raw=raw, expected_video_id=video_id)
    width, height = np.asarray(raw["resolution"], dtype=np.int64).tolist()
    trace_frames = np.asarray(detection["frame_indices"], dtype=np.int64)
    trace_cut_flags = np.asarray(detection["scene_cut_flags"], dtype=bool)
    positions = np.searchsorted(trace_frames, np.asarray(raw["frame_indices"], dtype=np.int64))
    if np.any(positions >= len(trace_frames)) or not np.array_equal(trace_frames[positions], raw["frame_indices"]):
        raise ValueError("Detection trace does not cover every raw pose frame.")
    annotation_for_compute = dict(annotation)
    annotation_for_compute.setdefault("source_frame_count", int(_scalar(raw, "original_frame_count", 0)))
    annotation_for_compute.setdefault("legacy_throwing_arm_confident_ratio", _scalar(raw, "throwing_arm_confident_ratio"))
    derived = derive_analysis_masks(
        frame_indices=raw["frame_indices"],
        timestamps_sec=raw["timestamps_sec"],
        pts=raw["pts"],
        keypoints_xy=raw["keypoints_xy"],
        keypoint_scores=raw["keypoint_scores"],
        pose_valid_mask=raw["pose_valid_mask"],
        detector_missed=raw["detector_missed"],
        scene_cut_flags=trace_cut_flags[positions],
        image_width=int(width),
        image_height=int(height),
        throwing_hand=annotation.get("throwing_hand"),
        annotation=annotation_for_compute,
        config=config,
        boxes_xyxy=raw.get("pitcher_boxes_xyxy"),
        robust_config=robust_config,
    )
    return derived


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as target:
            json.dump(payload, target, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            target.write("\n")
            target.flush()
            os.fsync(target.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _write_npz_atomic(path: Path, arrays: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as target:
            np.savez_compressed(target, **arrays)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _manifest_rows(pilot_root: Path) -> dict[str, dict[str, Any]]:
    manifest = pilot_root / "pilot_video_manifest.parquet"
    if not manifest.is_file():
        return {}
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("PyArrow is required to read pilot_video_manifest.parquet.") from exc
    rows = pq.read_table(manifest).to_pylist()
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        video_id = str(row.get("video_id") or "").strip()
        if not video_id:
            continue
        previous = result.get(video_id)
        if previous and previous.get("video_asset_id") != row.get("video_asset_id"):
            raise ValueError(f"Conflicting catalog assets share video_id {video_id!r}.")
        result[video_id] = dict(row)
    return result


def create_annotation_template(
    *,
    pilot_root: Path,
    run_dir: Path,
    output_path: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite review annotations: {output_path}")
    pose_dir = run_dir / "raw" / "keypoints"
    detection_dir = run_dir / "raw" / "detections"
    if not pose_dir.is_dir() or not detection_dir.is_dir():
        raise FileNotFoundError(f"Expected raw/keypoints and raw/detections under {run_dir}.")
    manifest = _manifest_rows(pilot_root)
    videos: dict[str, Any] = {}
    for raw_path in sorted(pose_dir.glob("*.npz")):
        raw = load_npz(raw_path)
        video_id = str(_scalar(raw, "video_id", raw_path.stem))
        if raw_path.stem != video_id:
            raise ValueError(f"Raw filename does not match its video_id: {raw_path}")
        detection_path = detection_dir / f"{video_id}.npz"
        if not detection_path.is_file():
            raise FileNotFoundError(f"Missing exact-ID detection trace for {video_id}.")
        detection = load_npz(detection_path)
        validate_raw_payload(raw, expected_video_id=video_id)
        validate_detection_payload(detection, raw=raw, expected_video_id=video_id)
        row = manifest.get(video_id, {})
        if row and row.get("extraction_video_id") not in (None, "", video_id):
            raise ValueError(f"Catalog extraction_video_id conflicts for {video_id}.")
        asset_id = str(row.get("video_asset_id") or "")
        video = {
            "video_id": video_id,
            "video_asset_id": asset_id or None,
            "source_pose_sha256": sha256_file(raw_path),
            "source_detection_sha256": sha256_file(detection_path),
            "source_video_sha256": str(_scalar(raw, "video_sha256", "")),
            "pitcher": str(row.get("pitcher") or _scalar(raw, "pitcher", "unknown")),
            "throwing_hand": str(row.get("pitcher_hand") or "unknown").upper(),
            "pitch_type": str(row.get("pitch_type") or _scalar(raw, "pitch_type", "unknown")),
            "source_frame_count": int(_scalar(raw, "original_frame_count", 0)),
            "selected_start_frame": int(_scalar(raw, "segment_start_frame", -1)),
            "selected_end_frame": int(_scalar(raw, "segment_end_frame", -1)),
            "scene_verified": "review",
            "pitcher_verified": "review",
            "handedness_verified": "review",
            "camera_view_verified": "review",
            "motion_segment_verified": "review",
            "release_verified": "review",
            "accepted_intervals": [],
            "excluded_intervals": [],
            "release_event": None,
            "camera_view": "unknown",
            "reviewer_notes": "No analysis interval is approved until a human records the relevant checks.",
        }
        issue = KNOWN_SOURCE_ISSUES.get(asset_id)
        if issue and issue.get("video_id") == video_id and issue.get("source_video_sha256") == video["source_video_sha256"]:
            if issue.get("entire_selected_interval_is_wrong_subject"):
                video["pitcher_verified"] = "fail"
                video["excluded_intervals"] = [{
                    "start_frame": video["selected_start_frame"],
                    "end_frame": video["selected_end_frame"],
                    "reason": issue["reason"],
                    "reviewer": "user_reported",
                }]
                video["reviewer_notes"] = "User confirmed the detected pose tracks the batter, not the pitcher."
            elif video["selected_start_frame"] <= issue["interval"]["start_frame"] and video["selected_end_frame"] >= issue["interval"]["end_frame"]:
                video["excluded_intervals"] = [{**issue["interval"], "reviewer": "pilot_visual_audit"}]
                video["reviewer_notes"] = "Known studio frames are excluded; remaining frames still need pitcher and motion-interval review."
        videos[video_id] = video
    if not videos:
        raise FileNotFoundError(f"No Raw Pose NPZ files found in {pose_dir}.")
    document = {
        "schema_version": ANNOTATION_SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "interval_convention": "inclusive source frame indices; not array offsets",
        "status_values": sorted(STATUS_VALUES),
        "verification_fields": list(VIDEO_VERIFICATIONS),
        "videos": videos,
    }
    _write_json_atomic(output_path, document)
    return document


def build_analysis_validity_dataset(
    *,
    run_dir: Path,
    annotations_path: Path,
    output_dir: Path,
    config: AnalysisValidityConfig | None = None,
    robust_config: RobustPoseQCConfig | None = None,
    schema_version: str = OUTPUT_SCHEMA,
) -> dict[str, Any]:
    if schema_version not in {OUTPUT_SCHEMA, ROBUST_QC_SCHEMA}:
        raise ValueError(f"schema_version must be one of {OUTPUT_SCHEMA!r} or {ROBUST_QC_SCHEMA!r}.")
    qc_config = robust_config or RobustPoseQCConfig()
    annotation_doc = json.loads(annotations_path.read_text(encoding="utf-8"))
    if annotation_doc.get("schema_version") != ANNOTATION_SCHEMA or not isinstance(annotation_doc.get("videos"), dict):
        raise ValueError(f"Annotation file must use schema_version {ANNOTATION_SCHEMA!r} and contain a videos object.")
    pose_dir = run_dir / "raw" / "keypoints"
    detection_dir = run_dir / "raw" / "detections"
    if not pose_dir.is_dir() or not detection_dir.is_dir():
        raise FileNotFoundError(f"Expected raw/keypoints and raw/detections under {run_dir}.")
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for raw_path in sorted(pose_dir.glob("*.npz")):
        raw = load_npz(raw_path)
        video_id = str(_scalar(raw, "video_id", raw_path.stem))
        if raw_path.stem != video_id:
            raise ValueError(f"Raw filename does not match its video_id: {raw_path}")
        detection_path = detection_dir / f"{video_id}.npz"
        if not detection_path.is_file():
            raise FileNotFoundError(f"Missing exact-ID detection trace for {video_id}.")
        detection = load_npz(detection_path)
        annotation = annotation_doc["videos"].get(video_id)
        if annotation is None:
            annotation = {
                "video_id": video_id,
                "source_pose_sha256": sha256_file(raw_path),
                "source_detection_sha256": sha256_file(detection_path),
                "source_frame_count": int(_scalar(raw, "original_frame_count", 0)),
            }
        if not isinstance(annotation, Mapping):
            raise ValueError(f"Annotation for {video_id} must be a JSON object.")
        raw_digest = sha256_file(raw_path)
        detection_digest = sha256_file(detection_path)
        result = build_analysis_validity(
            raw,
            detection,
            annotation,
            raw_sha256=raw_digest,
            detection_sha256=detection_digest,
            config=config,
            robust_config=qc_config,
        )
        output_path = output_dir / "poses" / f"{video_id}.npz"
        arrays = {key: value for key, value in result.items() if isinstance(value, np.ndarray)}
        arrays["schema_version"] = np.asarray(schema_version)
        arrays["robust_qc_schema_version"] = np.asarray(ROBUST_QC_SCHEMA)
        arrays["video_id"] = np.asarray(video_id)
        arrays["source_pose_sha256"] = np.asarray(raw_digest)
        arrays["source_detection_sha256"] = np.asarray(detection_digest)
        arrays["annotation_sha256"] = np.asarray(sha256_file(annotations_path))
        arrays["confidence_threshold"] = np.asarray(result["confidence_threshold"], dtype=np.float32)
        arrays["timestamp_gap_factor"] = np.asarray(result["timestamp_gap_factor"], dtype=np.float32)
        arrays["analysis_validity_status"] = np.asarray(result["analysis_validity_status"])
        arrays["manual_review_status"] = np.asarray(result["manual_review_status"])
        _write_npz_atomic(output_path, arrays)
        record = {
            "video_id": video_id,
            "video_asset_id": annotation.get("video_asset_id"),
            "pitcher": annotation.get("pitcher"),
            "pitch_type": annotation.get("pitch_type"),
            "throwing_hand": result["throwing_hand"],
            "verification_status": result["verification_status"],
            "manual_review_status": result["manual_review_status"],
            "within_clip_status": result["within_clip_status"],
            "analysis_validity_status": result["analysis_validity_status"],
            "machine_validation_status": result["machine_validation_status"],
            "robust_qc_status": result["robust_qc_status"],
            "bbox_continuity_status": result["bbox_continuity_status"],
            "track_break_count": result["track_break_count"],
            "motion_review_joint_count": result["motion_review_joint_count"],
            "motion_outlier_joint_count": result["motion_outlier_joint_count"],
            "motion_score_sample_count": result["motion_score_sample_count"],
            "limb_review_count": result["limb_review_count"],
            "limb_outlier_count": result["limb_outlier_count"],
            "corroborated_joint_outlier_count": result["corroborated_joint_outlier_count"],
            "robust_valid_joint_ratio": result["robust_valid_joint_ratio"],
            "comparison_status": result["comparison_status"],
            "release_aligned_status": result["release_aligned_status"],
            "candidate_frame_count": result["candidate_frame_count"],
            "analysis_frame_count": result["analysis_frame_count"],
            "excluded_frame_count": result["excluded_frame_count"],
            "raw_joint_valid_ratio": result["raw_joint_valid_ratio"],
            "candidate_joint_valid_ratio": result["candidate_joint_valid_ratio"],
            "analysis_joint_valid_ratio": result["analysis_joint_valid_ratio"],
            "out_of_bounds_confident_joint_count": result["out_of_bounds_confident_joint_count"],
            "throwing_arm_triplet_valid_ratio": result["throwing_arm_triplet_valid_ratio"],
            "analysis_throwing_arm_triplet_valid_ratio": result["analysis_throwing_arm_triplet_valid_ratio"],
            "throwing_wrist_valid_ratio": result["throwing_wrist_valid_ratio"],
            "analysis_throwing_wrist_valid_ratio": result["analysis_throwing_wrist_valid_ratio"],
            "legacy_throwing_arm_confident_ratio": result["legacy_throwing_arm_confident_ratio"],
            "longest_candidate_throwing_arm_gap_sec": result["longest_candidate_throwing_arm_gap_sec"],
            "median_frame_interval_sec": result["median_frame_interval_sec"],
            "timestamp_gap_threshold_sec": result["timestamp_gap_threshold_sec"],
            "candidate_segments": result["candidate_segments"],
            "analysis_segments": result["analysis_segments"],
            "review_reasons": result["review_reasons"],
            "reviewer_notes": annotation.get("reviewer_notes"),
            "accepted_intervals": annotation.get("accepted_intervals", []),
            "excluded_intervals": annotation.get("excluded_intervals", []),
            "release_event": annotation.get("release_event"),
            "source_pose_path": str(raw_path),
            "source_detection_path": str(detection_path),
            "source_pose_sha256": raw_digest,
            "source_detection_sha256": detection_digest,
            "source_extraction_fingerprint": str(_scalar(raw, "extraction_fingerprint", "")),
            "source_video_sha256": str(_scalar(raw, "video_sha256", "")),
            "annotation_sha256": sha256_file(annotations_path),
            "sidecar_path": str(output_path),
        }
        _write_json_atomic(output_dir / "videos" / f"{video_id}.json", record)
        records.append(record)

    if not records:
        raise FileNotFoundError(f"No Raw Pose NPZ files found in {pose_dir}.")
    counts = {status: sum(row["within_clip_status"] == status for row in records) for status in ("pass", "review", "fail")}
    report = {
        "schema_version": schema_version,
        "robust_qc_schema_version": ROBUST_QC_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "run_dir": str(run_dir),
        "annotations_path": str(annotations_path),
        "config": {
            "confidence_threshold": (config or AnalysisValidityConfig()).confidence_threshold,
            "timestamp_gap_factor": (config or AnalysisValidityConfig()).timestamp_gap_factor,
            "robust_qc": asdict(qc_config),
            "interpolation": "none",
            "smoothing": "none",
            "raw_mutation": False,
        },
        "video_count": len(records),
        "within_clip_status_counts": counts,
        "comparison_status_counts": {
            status: sum(row["comparison_status"] == status for row in records)
            for status in ("pass", "review", "fail")
        },
        "robust_qc_status_counts": {
            status: sum(row["robust_qc_status"] == status for row in records)
            for status in ("pass", "review", "not_applicable")
        },
        "bbox_continuity_status_counts": {
            status: sum(row["bbox_continuity_status"] == status for row in records)
            for status in ("pass", "review", "not_available")
        },
        "release_aligned_status_counts": {
            status: sum(row["release_aligned_status"] == status for row in records)
            for status in ("pass", "review", "fail")
        },
        "candidate_frame_count": sum(int(row["candidate_frame_count"]) for row in records),
        "analysis_frame_count": sum(int(row["analysis_frame_count"]) for row in records),
        "excluded_frame_count": sum(int(row["excluded_frame_count"]) for row in records),
        "out_of_bounds_confident_joint_count": sum(int(row["out_of_bounds_confident_joint_count"]) for row in records),
        "track_break_count": sum(int(row["track_break_count"]) for row in records),
        "motion_review_joint_count": sum(int(row["motion_review_joint_count"]) for row in records),
        "motion_outlier_joint_count": sum(int(row["motion_outlier_joint_count"]) for row in records),
        "limb_review_count": sum(int(row["limb_review_count"]) for row in records),
        "limb_outlier_count": sum(int(row["limb_outlier_count"]) for row in records),
        "corroborated_joint_outlier_count": sum(int(row["corroborated_joint_outlier_count"]) for row in records),
        "records": records,
    }
    _write_json_atomic(output_dir / "report.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build separate, provenance-checked 2D pose analysis masks.")
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="Create a review template; never approves unreviewed clips.")
    init.add_argument("--pilot-root", type=Path, required=True)
    init.add_argument("--run-dir", type=Path, required=True, help="Run folder containing raw/keypoints and raw/detections")
    init.add_argument("--output", type=Path, required=True, help="New JSON annotations path")
    init.add_argument("--overwrite", action="store_true")
    build = sub.add_parser("build", help="Build derived masks from immutable raw NPZs and reviewed annotations.")
    build.add_argument("--run-dir", type=Path, required=True)
    build.add_argument("--annotations", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--confidence-threshold", type=float, default=0.30)
    build.add_argument("--timestamp-gap-factor", type=float, default=1.5)
    build.add_argument(
        "--schema-version",
        choices=(OUTPUT_SCHEMA, ROBUST_QC_SCHEMA),
        default=OUTPUT_SCHEMA,
        help="Use robust_qc_v1 for a separately versioned robust-QC output directory.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            result = create_annotation_template(
                pilot_root=args.pilot_root, run_dir=args.run_dir, output_path=args.output,
                overwrite=args.overwrite,
            )
            print(json.dumps({"annotations": str(args.output), "video_count": len(result["videos"])}, ensure_ascii=False))
            return 0
        config = AnalysisValidityConfig(
            confidence_threshold=args.confidence_threshold,
            timestamp_gap_factor=args.timestamp_gap_factor,
        )
        report = build_analysis_validity_dataset(
            run_dir=args.run_dir,
            annotations_path=args.annotations,
            output_dir=args.output_dir,
            config=config,
            schema_version=args.schema_version,
        )
        print(json.dumps({
            "report": str(args.output_dir / "report.json"),
            "schema_version": report["schema_version"],
            "video_count": report["video_count"],
            "within_clip_status_counts": report["within_clip_status_counts"],
            "robust_qc_status_counts": report["robust_qc_status_counts"],
            "analysis_frame_count": report["analysis_frame_count"],
        }, ensure_ascii=False))
        return 0
    except (FileNotFoundError, FileExistsError, ImportError, KeyError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
