"""Hand-aware derived pose quality metrics; raw COCO-17 values stay untouched."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

COCO17_JOINTS = {
    "nose": 0,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10,
    "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14,
    "left_ankle": 15, "right_ankle": 16,
}
COCO17_ORDER = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)


@dataclass(frozen=True)
class PoseQCConfig:
    """Versioned screening policy; thresholds are not a measure of pose accuracy."""

    version: str = "pose-qc-v2"
    confidence_threshold: float = 0.30
    min_throwing_arm_ratio: float = 0.8
    min_contiguous_ratio: float = 0.5
    max_out_of_bounds_ratio: float = 0.0
    motion_speed_floor_body_lengths_per_sec: float = 60.0
    motion_mad_multiplier: float = 8.0
    bone_length_ratio_min: float = 0.45
    bone_length_ratio_max: float = 2.2

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("QC config version must be a nonempty string")
        for name in ("confidence_threshold", "min_throwing_arm_ratio", "min_contiguous_ratio", "max_out_of_bounds_ratio"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not np.isfinite(self.motion_speed_floor_body_lengths_per_sec) or self.motion_speed_floor_body_lengths_per_sec <= 0:
            raise ValueError("motion_speed_floor_body_lengths_per_sec must be positive")
        if not np.isfinite(self.motion_mad_multiplier) or self.motion_mad_multiplier <= 0:
            raise ValueError("motion_mad_multiplier must be positive")
        if not (0 < self.bone_length_ratio_min < 1 < self.bone_length_ratio_max):
            raise ValueError("bone length anomaly ratios must bracket 1")


BODY_EDGES = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)


def _motion_integrity_metrics(points, valid, timestamps_sec, cuts, config):
    """Find extreme frame-to-frame motion and shape changes for review only."""
    frame_count = len(points)
    if timestamps_sec is None or frame_count < 2:
        return {
            "joint_motion_outlier_count": None,
            "joint_motion_outlier_frames": [],
            "joint_motion_max_body_lengths_per_sec": None,
            "joint_motion_outlier_threshold_body_lengths_per_sec": None,
            "bone_length_anomaly_count": None,
            "bone_length_anomaly_frames": [],
        }
    times = np.asarray(timestamps_sec, dtype=np.float64)
    if times.shape != (frame_count,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("timestamps_sec must be finite, strictly increasing, and aligned with pose frames")

    scales = np.zeros(frame_count, dtype=np.float64)
    bone_values = {edge: np.full(frame_count, np.nan, dtype=np.float64) for edge in BODY_EDGES}
    for frame in range(frame_count):
        lengths = []
        for edge in BODY_EDGES:
            first, second = edge
            if valid[frame, first] and valid[frame, second]:
                length = float(np.linalg.norm(points[frame, first] - points[frame, second]))
                if np.isfinite(length) and length > 1e-6:
                    bone_values[edge][frame] = length
                    lengths.append(length)
        if lengths:
            scales[frame] = float(np.median(lengths))

    velocities: list[tuple[float, int]] = []
    body_joints = np.arange(5, 17)
    for frame in range(1, frame_count):
        if cuts[frame]:
            continue
        dt = float(times[frame] - times[frame - 1])
        scale = float(np.median([value for value in (scales[frame - 1], scales[frame]) if value > 1e-6])) if max(scales[frame - 1], scales[frame]) > 1e-6 else 0.0
        if scale <= 1e-6:
            continue
        usable = valid[frame - 1, body_joints] & valid[frame, body_joints]
        for joint in body_joints[usable]:
            distance = float(np.linalg.norm(points[frame, joint] - points[frame - 1, joint]))
            if np.isfinite(distance):
                velocities.append((distance / (dt * scale), frame))

    speed_values = np.asarray([value for value, _ in velocities], dtype=np.float64)
    if len(speed_values):
        median = float(np.median(speed_values))
        mad = float(np.median(np.abs(speed_values - median)))
        speed_threshold = max(
            float(config.motion_speed_floor_body_lengths_per_sec),
            median + float(config.motion_mad_multiplier) * 1.4826 * mad,
        )
        motion_frames = sorted({frame for value, frame in velocities if value > speed_threshold})
        motion_count = int(sum(value > speed_threshold for value, _ in velocities))
        max_speed = float(np.max(speed_values))
    else:
        speed_threshold = None
        motion_frames = []
        motion_count = 0
        max_speed = None

    anomaly_frames = set()
    anomaly_count = 0
    for edge, values in bone_values.items():
        usable = np.isfinite(values)
        if int(usable.sum()) < 3:
            continue
        baseline = float(np.median(values[usable]))
        if baseline <= 1e-6:
            continue
        ratios = values[usable] / baseline
        frame_indices = np.flatnonzero(usable)
        anomalous = (ratios < config.bone_length_ratio_min) | (ratios > config.bone_length_ratio_max)
        anomaly_count += int(anomalous.sum())
        anomaly_frames.update(int(frame) for frame in frame_indices[anomalous])

    return {
        "joint_motion_outlier_count": motion_count,
        "joint_motion_outlier_frames": motion_frames,
        "joint_motion_max_body_lengths_per_sec": max_speed,
        "joint_motion_outlier_threshold_body_lengths_per_sec": speed_threshold,
        "bone_length_anomaly_count": anomaly_count,
        "bone_length_anomaly_frames": sorted(anomaly_frames),
    }


def _triplet_ratio(points: np.ndarray, scores: np.ndarray, indices: tuple[int, int, int], threshold: float) -> float:
    if points.ndim != 3 or points.shape[1:] != (17, 2):
        raise ValueError("keypoints_xy must have shape [T,17,2]")
    if scores.shape != points.shape[:2]:
        raise ValueError("keypoint_scores must have shape [T,17]")
    finite = np.isfinite(points[:, indices, :]).all(axis=(1, 2))
    confident = np.isfinite(scores[:, indices]).all(axis=1) & (scores[:, indices] >= threshold).all(axis=1) & (scores[:, indices] > 0).all(axis=1)
    return float(np.mean(finite & confident)) if len(points) else 0.0


def compute_pose_qc(
    keypoints_xy: Any,
    keypoint_scores: Any,
    *,
    throwing_hand: str | None,
    confidence_threshold: float | None = None,
    frame_valid_mask: Any = None,
    scene_cut_flags: Any = None,
    timestamps_sec: Any = None,
    tracking_id_switch_risk: str = "unknown",
    camera_view: str = "unknown",
    image_width: float | None = None,
    image_height: float | None = None,
    config: PoseQCConfig | None = None,
) -> dict[str, Any]:
    """Summarize joint validity and arm/leg triplets without changing raw arrays."""
    points = np.asarray(keypoints_xy)
    scores = np.asarray(keypoint_scores)
    if points.ndim != 3 or points.shape[1:] != (17, 2):
        raise ValueError("keypoints_xy must have shape [T,17,2]")
    if scores.shape != points.shape[:2]:
        raise ValueError("keypoint_scores must have shape [T,17]")
    hand = str(throwing_hand or "").strip().upper()
    if hand not in {"L", "R"}:
        hand = "unknown"
    config = config or PoseQCConfig()
    if not isinstance(config, PoseQCConfig):
        raise ValueError("config must be a PoseQCConfig")
    if confidence_threshold is None:
        confidence_threshold = config.confidence_threshold
    if not np.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1")
    if (image_width is None) != (image_height is None):
        raise ValueError("image_width and image_height must both be supplied")
    if image_width is not None and (not np.isfinite(image_width) or not np.isfinite(image_height)
                                    or image_width <= 0 or image_height <= 0):
        raise ValueError("image dimensions must be finite and positive")
    valid = np.isfinite(points).all(axis=-1) & np.isfinite(scores) & (scores >= confidence_threshold) & (scores > 0)
    frame_mask = np.ones(len(points), dtype=bool)
    if frame_valid_mask is not None:
        frame_mask = np.asarray(frame_valid_mask, dtype=bool)
        if frame_mask.shape != (len(points),):
            raise ValueError("frame_valid_mask must have shape [T]")
    cuts = np.zeros(len(points), dtype=bool)
    if scene_cut_flags is not None:
        cuts = np.asarray(scene_cut_flags, dtype=bool)
        if cuts.shape != (len(points),):
            raise ValueError("scene_cut_flags must have shape [T]")
    report: dict[str, Any] = {
        "joint_schema": "COCO17",
        "joint_order": list(COCO17_ORDER),
        "confidence_threshold": float(confidence_threshold),
        "measurement_status": "measured",
        "qc_config_version": config.version,
        "qc_thresholds": {
            "confidence_threshold": float(confidence_threshold),
            "min_throwing_arm_ratio": config.min_throwing_arm_ratio,
            "min_contiguous_ratio": config.min_contiguous_ratio,
            "max_out_of_bounds_ratio": config.max_out_of_bounds_ratio,
            "motion_speed_floor_body_lengths_per_sec": config.motion_speed_floor_body_lengths_per_sec,
            "motion_mad_multiplier": config.motion_mad_multiplier,
            "bone_length_ratio_min": config.bone_length_ratio_min,
            "bone_length_ratio_max": config.bone_length_ratio_max,
        },
        "frame_count": int(points.shape[0]),
        "pose_valid_ratio": float(valid.any(axis=1).mean()) if len(valid) else 0.0,
        "joint_confident_ratio": float(valid.mean()) if valid.size else 0.0,
        "throwing_hand_status": "observed" if hand in {"L", "R"} else "unknown",
        "throwing_arm_joint_triplet_valid_ratio": None,
        "glove_arm_joint_triplet_valid_ratio": None,
        "left_arm_joint_triplet_valid_ratio": _triplet_ratio(points, scores, (5, 7, 9), confidence_threshold),
        "right_arm_joint_triplet_valid_ratio": _triplet_ratio(points, scores, (6, 8, 10), confidence_threshold),
        "left_leg_joint_triplet_valid_ratio": _triplet_ratio(points, scores, (11, 13, 15), confidence_threshold),
        "right_leg_joint_triplet_valid_ratio": _triplet_ratio(points, scores, (12, 14, 16), confidence_threshold),
        "throwing_arm": "unknown",
        "glove_arm": "unknown",
        "stride_leg": "unknown",
        "pivot_leg": "unknown",
        "throwing_arm_joint_indices": None,
        "glove_arm_joint_indices": None,
        "tracking_id_switch_risk": tracking_id_switch_risk or "unknown",
        "scene_cut_count": None,
        "camera_view": camera_view or "unknown",
        "camera_view_review_required": (camera_view or "unknown") == "unknown",
        "pose_quality_status": "measured",
        "qc_decision": "review",
        "qc_reasons": [],
        "out_of_bounds_joint_ratio": None,
        "out_of_bounds_joint_flag": None,
        "throwing_arm_contiguous_valid_ratio": None,
    }
    motion_valid = valid & frame_mask[:, None]
    motion = _motion_integrity_metrics(points, motion_valid, timestamps_sec, cuts, config)
    report.update(motion)
    if hand in {"L", "R"}:
        throw_side = "left" if hand == "L" else "right"
        glove_side = "right" if hand == "L" else "left"
        arm_indices = {"left": (5, 7, 9), "right": (6, 8, 10)}
        leg_indices = {"left": (11, 13, 15), "right": (12, 14, 16)}
        report.update({
            "throwing_arm": throw_side,
            "glove_arm": glove_side,
            "stride_leg": glove_side,
            "pivot_leg": throw_side,
            "throwing_arm_joint_indices": list(arm_indices[throw_side]),
            "glove_arm_joint_indices": list(arm_indices[glove_side]),
            "throwing_arm_joint_triplet_valid_ratio": _triplet_ratio(points, scores, arm_indices[throw_side], confidence_threshold),
            "glove_arm_joint_triplet_valid_ratio": _triplet_ratio(points, scores, arm_indices[glove_side], confidence_threshold),
            "stride_leg_triplet_valid_ratio": _triplet_ratio(points, scores, leg_indices[glove_side], confidence_threshold),
            "pivot_leg_triplet_valid_ratio": _triplet_ratio(points, scores, leg_indices[throw_side], confidence_threshold),
        })
        triplet_valid = valid[:, arm_indices[throw_side]].all(axis=1) & frame_mask
        longest = run = 0
        for is_valid, cut in zip(triplet_valid, cuts):
            if cut:
                run = 0
            run = run + 1 if is_valid else 0
            longest = max(longest, run)
        report["throwing_arm_contiguous_valid_ratio"] = longest / len(points) if len(points) else 0.0
        report["throwing_arm_usable_valid_ratio"] = float(triplet_valid.mean()) if len(points) else 0.0
    if frame_valid_mask is not None:
        report["frame_valid_ratio"] = float(frame_mask.mean()) if len(frame_mask) else 0.0
    if scene_cut_flags is not None:
        report["scene_cut_count"] = int(cuts.sum())
    if image_width is not None:
        in_frame = valid & frame_mask[:, None]
        outside = ((points[..., 0] < 0) | (points[..., 0] >= image_width)
                   | (points[..., 1] < 0) | (points[..., 1] >= image_height)) & in_frame
        count = int(in_frame.sum())
        report["out_of_bounds_joint_ratio"] = float(outside.sum() / count) if count else None
        report["out_of_bounds_joint_flag"] = bool(outside.any()) if count else None
    reasons = report["qc_reasons"]
    if not valid.any():
        reasons.append("no_confident_pose")
    if not frame_mask.any():
        reasons.append("no_usable_frames")
    if hand == "unknown":
        reasons.append("throwing_hand_unknown")
    else:
        if not triplet_valid.any():
            reasons.append("no_usable_throwing_arm")
        if report["throwing_arm_usable_valid_ratio"] < config.min_throwing_arm_ratio:
            reasons.append("low_throwing_arm_valid_ratio")
        if report["throwing_arm_contiguous_valid_ratio"] < config.min_contiguous_ratio:
            reasons.append("low_contiguous_valid_ratio")
    if (camera_view or "unknown") == "unknown":
        reasons.append("camera_view_unknown")
    if tracking_id_switch_risk != "low":
        reasons.append("tracking_id_switch_risk_unknown" if tracking_id_switch_risk in {None, "", "unknown"}
                       else "tracking_id_switch_risk")
    if cuts.any():
        reasons.append("scene_cut_detected")
    if report["joint_motion_outlier_count"]:
        reasons.append("joint_motion_outlier_requires_review")
    if report["bone_length_anomaly_count"]:
        reasons.append("joint_geometry_instability_requires_review")
    if (report["out_of_bounds_joint_ratio"] is not None
            and report["out_of_bounds_joint_ratio"] > config.max_out_of_bounds_ratio):
        reasons.append("out_of_bounds_keypoints")
    if any(reason in reasons for reason in ("no_confident_pose", "no_usable_frames", "no_usable_throwing_arm")):
        report["qc_decision"] = "reject"
    elif not reasons:
        report["qc_decision"] = "pass"
    return report
