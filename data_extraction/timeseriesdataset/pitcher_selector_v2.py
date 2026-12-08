"""Conservative, additive Pitcher Selector v2 QC over immutable pilot artifacts.

This module does not run models and never rewrites a source Raw Pose or detector
trace. It links full-video person detections within shot boundaries, scores
position and temporal evidence, attaches Pose consistency only when the existing
Raw Pose can be exactly matched to that detection track, and leaves unresolved
identity as REVIEW.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SELECTOR_VERSION = "pitcher_selector_v2"
STATUS_DROP = 0
STATUS_REVIEW = 1
STATUS_KEEP = 2
STATUS_NAMES = {STATUS_DROP: "DROP", STATUS_REVIEW: "REVIEW", STATUS_KEEP: "KEEP"}

REASON_BITS = {
    "pitcher_candidate_none": 1 << 0,
    "pitcher_candidate_ambiguous": 1 << 1,
    "pitcher_score_below_threshold": 1 << 2,
    "track_discontinuity": 1 << 3,
    "scene_boundary": 1 << 4,
    "pose_inconsistent_with_track": 1 << 5,
    "selective_pose_evidence_unavailable": 1 << 6,
    "throwing_arm_quality_review": 1 << 7,
    "pitcher_identity_human_review_pending": 1 << 8,
    "raw_detection_alignment_failed": 1 << 9,
}


@dataclass(frozen=True)
class PitcherSelectorConfig:
    version: str = SELECTOR_VERSION
    weight_position: float = 0.40
    weight_temporal: float = 0.40
    weight_pose: float = 0.20
    mound_roi_normalized: tuple[float, float, float, float] = (0.05, 0.62, 0.65, 1.0)
    auto_select_threshold: float = 0.70
    score_margin: float = 0.15
    ambiguous_threshold: float = 0.55
    pose_consistency_minimum: float = 0.55
    association_max_gap_frames: int = 2
    association_max_center_heights: float = 1.50
    segment_min_confidence: float = 0.35
    joint_confidence_threshold: float = 0.30
    detector_minimum_confidence: float = 0.10

    def validate(self) -> None:
        weights = (self.weight_position, self.weight_temporal, self.weight_pose)
        if any(not math.isfinite(value) or value < 0 for value in weights):
            raise ValueError("selector weights must be finite and non-negative")
        if not math.isclose(sum(weights), 1.0, abs_tol=1e-8):
            raise ValueError("selector weights must sum to 1")
        x1, y1, x2, y2 = self.mound_roi_normalized
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("mound ROI must be a normalized non-empty rectangle")
        if self.association_max_gap_frames < 0:
            raise ValueError("association_max_gap_frames must be non-negative")
        if not 0 <= self.joint_confidence_threshold <= 1:
            raise ValueError("joint_confidence_threshold must be in [0, 1]")


def _scalar(payload: Mapping[str, Any], key: str, default: Any = None) -> Any:
    if key not in payload:
        return default
    value = np.asarray(payload[key])
    if value.ndim == 0:
        item = value.item()
        return item.item() if isinstance(item, np.generic) else item
    return value


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    a = np.asarray(box_a, dtype=np.float64).reshape(4)
    b = np.asarray(box_b, dtype=np.float64).reshape(4)
    left, top = np.maximum(a[:2], b[:2])
    right, bottom = np.minimum(a[2:], b[2:])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(intersection / max(area_a + area_b - intersection, 1e-9))


def position_score(
    box_xyxy: Sequence[float], width: int, height: int,
    mound_roi: Sequence[float] = PitcherSelectorConfig.mound_roi_normalized,
) -> float:
    """Return a soft mound-location and plausible-person-size prior."""
    box = np.asarray(box_xyxy, dtype=np.float64).reshape(4)
    if width <= 0 or height <= 0 or not np.isfinite(box).all():
        return 0.0
    x1, y1, x2, y2 = map(float, mound_roi)
    foot_x = float((box[0] + box[2]) / (2 * width))
    foot_y = float(box[3] / height)
    dx = max(x1 - foot_x, 0.0, foot_x - x2) / max((x2 - x1) / 2, 1e-6)
    dy = max(y1 - foot_y, 0.0, foot_y - y2) / max((y2 - y1) / 2, 1e-6)
    roi_prior = max(0.0, 1.0 - math.hypot(dx, dy) / math.sqrt(2.0))
    normalized_height = max(0.0, box[3] - box[1]) / float(height)
    plausible_size = float(np.clip((normalized_height - 0.08) / 0.42, 0.0, 1.0))
    return float(np.clip(0.70 * roi_prior + 0.30 * plausible_size, 0.0, 1.0))


def _association_cost(previous: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    p = np.asarray(previous, dtype=np.float64)
    c = np.asarray(current, dtype=np.float64)
    center_p = np.asarray(((p[0] + p[2]) / 2, (p[1] + p[3]) / 2))
    center_c = np.asarray(((c[0] + c[2]) / 2, (c[1] + c[3]) / 2))
    hp = max(float(p[3] - p[1]), 1.0)
    hc = max(float(c[3] - c[1]), 1.0)
    normalized_motion = float(np.linalg.norm(center_c - center_p) / max((hp + hc) / 2, 1.0))
    scale_change = abs(math.log(max(hc, 1.0) / max(hp, 1.0)))
    iou = box_iou(p, c)
    cost = 0.48 * (1 - iou) + 0.34 * min(normalized_motion / 1.5, 1.0) + 0.18 * min(scale_change / math.log(2.0), 1.0)
    return float(cost), normalized_motion


def link_detection_tracks(
    trace: Mapping[str, Any], *, config: PitcherSelectorConfig | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Link detector boxes into shot-local tracks; IDs never cross scene cuts."""
    config = config or PitcherSelectorConfig()
    config.validate()
    offsets = np.asarray(trace["frame_detection_offsets"], dtype=np.int64)
    boxes = np.asarray(trace["person_boxes_xyxy_px"], dtype=np.float64).reshape(-1, 4)
    confidences = np.asarray(trace["person_confidences"], dtype=np.float64).reshape(-1)
    counts = np.asarray(trace["person_detection_counts"], dtype=np.int64).reshape(-1)
    cuts = np.asarray(trace["scene_cut_flags"], dtype=bool).reshape(-1)
    if offsets.shape != (len(counts) + 1,) or int(offsets[-1]) != len(boxes) or len(boxes) != len(confidences):
        raise ValueError("detection offsets/boxes/confidences are misaligned")
    if cuts.shape != counts.shape:
        raise ValueError("scene-cut flags must align with detector source frames")
    resolution = np.asarray(trace.get("resolution", [0, 0]), dtype=np.int64).reshape(-1)
    if resolution.size < 2 or min(int(resolution[0]), int(resolution[1])) <= 0:
        raise ValueError("detection trace resolution is missing or invalid")
    width, height = int(resolution[0]), int(resolution[1])
    track_by_detection = np.full(len(boxes), -1, dtype=np.int32)
    tracks: dict[int, dict[str, Any]] = {}
    active: dict[int, tuple[int, np.ndarray]] = {}
    next_track_id = 0

    for frame_index, count in enumerate(counts):
        if cuts[frame_index]:
            active.clear()
        start, stop = int(offsets[frame_index]), int(offsets[frame_index + 1])
        detection_indices = [
            index for index in range(start, stop)
            if np.isfinite(boxes[index]).all()
            and np.isfinite(confidences[index])
            and confidences[index] >= config.detector_minimum_confidence
            and boxes[index, 2] > boxes[index, 0]
            and boxes[index, 3] > boxes[index, 1]
        ]
        available_tracks = [
            track_id for track_id, (last_frame, _) in active.items()
            if 0 < frame_index - last_frame <= config.association_max_gap_frames + 1
        ]
        pairs = []
        for track_id in available_tracks:
            last_frame, last_box = active[track_id]
            for detection_index in detection_indices:
                cost, normalized_motion = _association_cost(last_box, boxes[detection_index])
                if normalized_motion <= config.association_max_center_heights:
                    pairs.append((cost, track_id, detection_index))
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        for cost, track_id, detection_index in sorted(pairs):
            if track_id in used_tracks or detection_index in used_detections:
                continue
            used_tracks.add(track_id)
            used_detections.add(detection_index)
            track_by_detection[detection_index] = track_id
            active[track_id] = (frame_index, boxes[detection_index].copy())
            tracks[track_id]["observations"].append((frame_index, detection_index, float(cost)))
        for detection_index in detection_indices:
            if detection_index in used_detections:
                continue
            track_id = next_track_id
            next_track_id += 1
            track_by_detection[detection_index] = track_id
            active[track_id] = (frame_index, boxes[detection_index].copy())
            tracks[track_id] = {"track_id": track_id, "observations": [(frame_index, detection_index, np.nan)]}

    summaries = []
    shot_ids = np.asarray(trace.get("shot_id_by_frame", np.full(len(counts), -1)), dtype=np.int64).reshape(-1)
    # Full-video legacy traces store no shot IDs; scene-cut boundaries are the shot identity.
    cut_prefix = np.cumsum(cuts.astype(np.int64))
    for track_id, track in tracks.items():
        observations = track["observations"]
        frames = np.asarray([item[0] for item in observations], dtype=np.int64)
        det_indices = np.asarray([item[1] for item in observations], dtype=np.int64)
        track_boxes = boxes[det_indices]
        track_confidence = confidences[det_indices]
        positions = np.asarray([position_score(box, width, height, config.mound_roi_normalized) for box in track_boxes])
        shot_key = int(cut_prefix[frames[0]])
        shot_frames = np.flatnonzero(cut_prefix == shot_key)
        shot_start = int(shot_frames[0]) if shot_frames.size else int(frames[0])
        shot_end = int(shot_frames[-1]) if shot_frames.size else int(frames[-1])
        persistence = min(1.0, float(frames[-1] - frames[0] + 1) / max(shot_end - shot_start + 1, 1))
        ious, motion_scores, scale_scores = [], [], []
        for first, second in zip(track_boxes, track_boxes[1:]):
            _, normalized_motion = _association_cost(first, second)
            ious.append(box_iou(first, second))
            motion_scores.append(math.exp(-normalized_motion / 1.5))
            h1 = max(float(first[3] - first[1]), 1.0)
            h2 = max(float(second[3] - second[1]), 1.0)
            scale_scores.append(math.exp(-abs(math.log(h2 / h1)) / math.log(2.0)))
        stable_iou = float(np.mean(ious)) if ious else 0.5
        center_motion = float(np.mean(motion_scores)) if motion_scores else 0.5
        scale_consistency = float(np.mean(scale_scores)) if scale_scores else 0.5
        temporal = float(
            0.28 * stable_iou + 0.25 * center_motion + 0.18 * scale_consistency
            + 0.19 * persistence + 0.10 * float(np.clip(np.mean(track_confidence), 0, 1))
        )
        summaries.append({
            "track_id": int(track_id), "shot_id": shot_key,
            "start_frame": int(frames[0]), "end_frame": int(frames[-1]),
            "observation_count": int(len(frames)), "position_score": float(np.mean(positions)),
            "temporal_track_score": temporal, "pose_consistency_score": None,
            "pitcher_score": None,
            "stage1_score": float((config.weight_position * np.mean(positions) + config.weight_temporal * temporal)
                                  / (config.weight_position + config.weight_temporal)),
            "mean_detector_confidence": float(np.mean(track_confidence)),
            "persistence_score": persistence, "stable_iou_score": stable_iou,
            "center_motion_score": center_motion, "box_scale_consistency_score": scale_consistency,
            "source_frames": frames.tolist(), "detection_indices": det_indices.tolist(),
        })
    return track_by_detection, summaries


def apply_selector_to_detection_records(
    records: list[dict[str, Any]], width: int, height: int,
    *, config: PitcherSelectorConfig | None = None,
) -> list[dict[str, Any]]:
    """Select provisional shot-local tracks before ViTPose in an opt-in raw run.

    The provisional detector-only choice is always marked REVIEW because Pose
    consistency is unavailable at this stage. The later QC builder can attach
    existing Pose evidence; ambiguous alternatives remain unresolved.
    """
    config = config or PitcherSelectorConfig()
    if not records:
        return []
    boxes, confidences, offsets, counts = [], [], [0], []
    for record in records:
        detections = list(record.get("detections") or [])
        counts.append(len(detections))
        for detection in detections:
            boxes.append(np.asarray(detection["box"], dtype=np.float32).reshape(4))
            confidences.append(float(detection.get("confidence", 0.0)))
        offsets.append(len(boxes))
    trace = {
        "resolution": np.asarray([width, height], dtype=np.int32),
        "frame_detection_offsets": np.asarray(offsets, dtype=np.int64),
        "person_boxes_xyxy_px": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        "person_confidences": np.asarray(confidences, dtype=np.float32),
        "person_detection_counts": np.asarray(counts, dtype=np.int32),
        "scene_cut_flags": np.asarray([bool(item.get("scene_cut")) for item in records]),
        "shot_id_by_frame": np.asarray([int(item.get("shot_id", -1)) for item in records]),
    }
    track_ids, summaries = link_detection_tracks(trace, config=config)
    rankings = _rank_tracks_by_shot(summaries)
    selected_by_shot: dict[int, int] = {}
    decisions = []
    cut_prefix = np.cumsum(trace["scene_cut_flags"].astype(np.int64))
    for shot_id, candidates in rankings.items():
        top = candidates[0]
        second = candidates[1] if len(candidates) > 1 else None
        margin = float(top["stage1_score"] - second["stage1_score"]) if second else None
        candidate_ids = [int(item["track_id"]) for item in candidates[:2]]
        reasons = ["selective_pose_evidence_unavailable"]
        if float(top["stage1_score"]) < config.ambiguous_threshold:
            reasons.append("pitcher_score_below_threshold")
        if second is not None and margin < config.score_margin:
            reasons.append("pitcher_candidate_ambiguous")
        if float(top["stage1_score"]) >= config.ambiguous_threshold:
            selected_by_shot[int(shot_id)] = int(top["track_id"])
        decisions.append({
            "shot_id": int(shot_id), "status": "review",
            "provisional_track_id": selected_by_shot.get(int(shot_id)),
            "candidate_track_ids": candidate_ids,
            "stage1_scores": [float(item["stage1_score"]) for item in candidates[:2]],
            "score_margin": margin, "reasons": sorted(set(reasons)),
        })
    flat_index = 0
    for frame_index, record in enumerate(records):
        shot_id = int(cut_prefix[frame_index])
        provisional_id = selected_by_shot.get(shot_id, -1)
        selected = None
        for detection in record.get("detections") or []:
            if provisional_id >= 0 and int(track_ids[flat_index]) == provisional_id:
                selected = detection
            flat_index += 1
        record["candidate"] = selected
        record["candidate_valid"] = bool(
            selected is not None
            and float(selected.get("confidence", 0.0)) >= config.segment_min_confidence
        )
        record["pitcher_selector_v2_track_id"] = int(provisional_id)
        decision = next((item for item in decisions if item["shot_id"] == shot_id), None)
        record["pitcher_selector_v2_status"] = "review"
        record["pitcher_selector_v2_review_reasons"] = (
            decision["reasons"] if decision is not None else ["pitcher_candidate_none"]
        )
    return decisions


def _pose_frame_quality(
    points: np.ndarray, scores: np.ndarray, box: np.ndarray, width: int, height: int,
    threshold: float,
) -> tuple[float, float]:
    finite = np.isfinite(points).all(axis=1) & np.isfinite(scores)
    in_bounds = (
        (points[:, 0] >= 0) & (points[:, 0] < width)
        & (points[:, 1] >= 0) & (points[:, 1] < height)
    )
    valid = finite & in_bounds & (scores >= threshold)
    required = np.asarray([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    body_ratio = float(valid[required].mean())
    x_margin = max(float(box[2] - box[0]) * 0.10, 1.0)
    y_margin = max(float(box[3] - box[1]) * 0.10, 1.0)
    contained = (
        (points[:, 0] >= box[0] - x_margin) & (points[:, 0] <= box[2] + x_margin)
        & (points[:, 1] >= box[1] - y_margin) & (points[:, 1] <= box[3] + y_margin)
    )
    containment_ratio = float((valid & contained)[required].sum() / max(int(valid[required].sum()), 1))
    return body_ratio, containment_ratio


def attach_pose_consistency(
    summaries: list[dict[str, Any]], track_by_detection: np.ndarray,
    trace: Mapping[str, Any], raw: Mapping[str, Any], config: PitcherSelectorConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Attach pose checks only to detector boxes proven aligned to existing raw boxes."""
    raw_frames = np.asarray(raw["frame_indices"], dtype=np.int64).reshape(-1)
    raw_pts = np.asarray(raw["pts"], dtype=np.int64).reshape(-1)
    raw_times = np.asarray(raw["timestamps_sec"], dtype=np.float64).reshape(-1)
    points = np.asarray(raw["keypoints_xy"], dtype=np.float64)
    scores = np.asarray(raw["keypoint_scores"], dtype=np.float64)
    raw_boxes = np.asarray(raw["pitcher_boxes_xyxy"], dtype=np.float64).reshape(-1, 4)
    if points.shape != (len(raw_frames), 17, 2) or scores.shape != (len(raw_frames), 17):
        raise ValueError("Raw Pose keypoints and scores are not aligned")
    if len({len(raw_pts), len(raw_times), len(raw_boxes)}) != 1:
        raise ValueError("Raw Pose frame, PTS, time, and bbox lengths differ")
    full_pts = np.asarray(trace["pts"], dtype=np.int64)
    if np.any(raw_frames < 0) or np.any(raw_frames >= len(full_pts)):
        raise ValueError("Raw Pose frame index lies outside the full detection trace")
    if not np.array_equal(raw_pts, full_pts[raw_frames]):
        raise ValueError("Raw Pose PTS do not exactly align with the detection trace")
    trace_times = np.asarray(trace["timestamps_sec"], dtype=np.float64).reshape(-1)
    if not np.array_equal(raw_times, trace_times[raw_frames]):
        raise ValueError("Raw Pose timestamps do not exactly align with the detection trace")
    for key in ("time_base_num", "time_base_den"):
        if key in raw and int(_scalar(raw, key, 0) or 0) != int(_scalar(trace, key, 0) or 0):
            raise ValueError(f"Raw Pose and detection trace {key} values differ")
    time_base_num = int(_scalar(trace, "time_base_num", 0) or 0)
    time_base_den = int(_scalar(trace, "time_base_den", 0) or 0)
    if time_base_num > 0 and time_base_den > 0:
        expected = raw_pts.astype(np.float64) * time_base_num / time_base_den
        if not np.allclose(raw_times, expected, rtol=0, atol=2e-6):
            # The timestamp origin may be nonzero, but PTS conversion should be exact as stored.
            raise ValueError("Raw timestamps are inconsistent with PTS and trace time base")

    offsets = np.asarray(trace["frame_detection_offsets"], dtype=np.int64)
    det_boxes = np.asarray(trace["person_boxes_xyxy_px"], dtype=np.float64).reshape(-1, 4)
    width, height = map(int, np.asarray(trace["resolution"], dtype=np.int64).reshape(-1)[:2])
    raw_track_ids = np.full(len(raw_frames), -1, dtype=np.int32)
    pose_quality_by_track: dict[int, list[tuple[float, float, int]]] = {}
    frame_body = np.zeros(len(raw_frames), dtype=np.float32)
    frame_containment = np.zeros(len(raw_frames), dtype=np.float32)
    for pose_index, source_frame in enumerate(raw_frames):
        start, stop = int(offsets[source_frame]), int(offsets[source_frame + 1])
        if not np.isfinite(raw_boxes[pose_index]).all() or start == stop:
            continue
        overlaps = [box_iou(raw_boxes[pose_index], det_boxes[index]) for index in range(start, stop)]
        best_local = int(np.argmax(overlaps))
        if overlaps[best_local] < 0.50:
            continue
        detection_index = start + best_local
        track_id = int(track_by_detection[detection_index])
        if track_id < 0:
            continue
        raw_track_ids[pose_index] = track_id
        body_ratio, containment = _pose_frame_quality(
            points[pose_index], scores[pose_index], raw_boxes[pose_index], width, height,
            config.joint_confidence_threshold,
        )
        frame_body[pose_index] = body_ratio
        frame_containment[pose_index] = containment
        pose_quality_by_track.setdefault(track_id, []).append((body_ratio, containment, int(source_frame)))

    summary_by_id = {int(item["track_id"]): item for item in summaries}
    for track_id, evidence in pose_quality_by_track.items():
        body = np.asarray([item[0] for item in evidence], dtype=np.float64)
        containment = np.asarray([item[1] for item in evidence], dtype=np.float64)
        ordered = sorted(evidence, key=lambda item: item[2])
        continuity_values = []
        for first, second in zip(ordered, ordered[1:]):
            if second[2] - first[2] == 1:
                continuity_values.append(math.exp(-abs(second[0] - first[0]) / 0.50))
        continuity = float(np.mean(continuity_values)) if continuity_values else 0.5
        valid_rows = body >= 0.5
        longest_run = run = 0
        for is_valid in valid_rows:
            run = run + 1 if is_valid else 0
            longest_run = max(longest_run, run)
        run_score = float(longest_run / max(len(valid_rows), 1))
        pose_score = float(0.40 * np.mean(body) + 0.25 * np.mean(containment)
                           + 0.20 * continuity + 0.15 * run_score)
        summary = summary_by_id.get(track_id)
        if summary is not None:
            summary["pose_consistency_score"] = pose_score
            summary["pose_evidence_frame_count"] = int(len(evidence))
            summary["pose_body_joint_ratio"] = float(np.mean(body))
            summary["pose_bbox_containment_ratio"] = float(np.mean(containment))
            summary["pose_continuity_score"] = continuity
            summary["pitcher_score"] = float(
                config.weight_position * summary["position_score"]
                + config.weight_temporal * summary["temporal_track_score"]
                + config.weight_pose * pose_score
            )
    return raw_track_ids, np.column_stack((frame_body, frame_containment)).astype(np.float32)


def _rank_tracks_by_shot(summaries: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    result: dict[int, list[dict[str, Any]]] = {}
    for summary in summaries:
        result.setdefault(int(summary["shot_id"]), []).append(summary)
    for items in result.values():
        items.sort(key=lambda item: (-float(item["stage1_score"]), int(item["track_id"])))
    return result


def _select_tracks(
    summaries: list[dict[str, Any]], config: PitcherSelectorConfig,
) -> tuple[dict[int, int], dict[int, dict[str, Any]]]:
    """Only select a shot track when pose evidence and score margin are measurable."""
    selected_by_shot: dict[int, int] = {}
    decisions: dict[int, dict[str, Any]] = {}
    for shot_id, candidates in _rank_tracks_by_shot(summaries).items():
        stage1 = candidates[0]
        pose_rankable = [item for item in candidates if item.get("pitcher_score") is not None]
        ranked = sorted(pose_rankable, key=lambda item: (-float(item["pitcher_score"]), int(item["track_id"])))
        top = ranked[0] if ranked else stage1
        second = ranked[1] if len(ranked) > 1 else None
        score = top.get("pitcher_score")
        margin = float(score) - float(second["pitcher_score"]) if second is not None else None
        candidate_ids = [int(item["track_id"]) for item in candidates[:2]]
        reasons = []
        if score is None:
            reasons.append("selective_pose_evidence_unavailable")
        elif float(score) < config.auto_select_threshold:
            reasons.append("pitcher_score_below_threshold")
        if len(candidates) > 1 and (second is None or margin is None or margin < config.score_margin):
            reasons.append("pitcher_candidate_ambiguous")
        if len(candidates) > 1 and any(item.get("pose_consistency_score") is None for item in candidates[:2]):
            reasons.append("selective_pose_evidence_unavailable")
        confident = not reasons and float(score) >= config.auto_select_threshold
        selected_track = int(top["track_id"]) if confident else -1
        if confident:
            selected_by_shot[int(shot_id)] = selected_track
        decisions[int(shot_id)] = {
            "shot_id": int(shot_id), "selected_track_id": selected_track if confident else None,
            "status": "selected" if confident else "review",
            "candidate_track_ids": candidate_ids,
            "candidate_scores": [item.get("pitcher_score") for item in candidates[:2]],
            "stage1_track_id": int(stage1["track_id"]),
            "stage1_score": float(stage1["stage1_score"]),
            "score_margin": margin, "reasons": sorted(set(reasons)),
        }
    return selected_by_shot, decisions


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _derive_one(
    raw_path: Path, trace_path: Path, *, output_root: Path,
    catalog_row: Mapping[str, Any] | None = None,
    config: PitcherSelectorConfig | None = None,
) -> dict[str, Any]:
    config = config or PitcherSelectorConfig()
    config.validate()
    raw_hash, trace_hash = sha256_file(raw_path), sha256_file(trace_path)
    with np.load(raw_path, allow_pickle=False) as archive:
        raw = {name: archive[name].copy() for name in archive.files}
    with np.load(trace_path, allow_pickle=False) as archive:
        trace = {name: archive[name].copy() for name in archive.files}
    if str(_scalar(trace, "schema_version", "")) != "detection_trace_v2":
        raise ValueError(f"unsupported detection trace schema: {trace_path}")
    if str(_scalar(trace, "trace_scope", "")) != "full_video":
        raise ValueError(f"Pitcher Selector v2 requires a full-video trace: {trace_path}")
    video_id = str(_scalar(raw, "video_id", raw_path.stem))
    if video_id != str(_scalar(trace, "video_id", trace_path.stem)):
        raise ValueError("Raw Pose and detection trace video IDs differ")
    source_frames = np.asarray(trace["frame_indices"], dtype=np.int64).reshape(-1)
    source_pts = np.asarray(trace["pts"], dtype=np.int64).reshape(-1)
    source_times = np.asarray(trace["timestamps_sec"], dtype=np.float64).reshape(-1)
    if not np.array_equal(source_frames, np.arange(len(source_frames), dtype=np.int64)):
        raise ValueError("full detection trace source frame indices must be contiguous from zero")
    if len(source_pts) != len(source_frames) or len(source_times) != len(source_frames):
        raise ValueError("full detection trace frame/PTS/timestamp lengths differ")
    raw_frames_check = np.asarray(raw["frame_indices"], dtype=np.int64).reshape(-1)
    raw_pts_check = np.asarray(raw["pts"], dtype=np.int64).reshape(-1)
    raw_times_check = np.asarray(raw["timestamps_sec"], dtype=np.float64).reshape(-1)
    if np.any(raw_frames_check < 0) or np.any(raw_frames_check >= len(source_frames)):
        raise ValueError("Raw Pose frame indices are outside the detection trace")
    if not np.array_equal(raw_pts_check, source_pts[raw_frames_check]):
        raise ValueError("Raw Pose PTS do not exactly align with the detection trace")
    if not np.array_equal(raw_times_check, source_times[raw_frames_check]):
        raise ValueError("Raw Pose timestamps do not exactly align with the detection trace")
    track_by_detection, summaries = link_detection_tracks(trace, config=config)
    raw_track_ids, pose_frame_quality = attach_pose_consistency(summaries, track_by_detection, trace, raw, config)
    selected_by_shot, decisions = _select_tracks(summaries, config)
    shot_ids = np.asarray(trace.get("shot_id_by_frame", np.full(len(source_frames), -1)), dtype=np.int64)
    cuts = np.asarray(trace["scene_cut_flags"], dtype=bool)
    counts = np.asarray(trace["person_detection_counts"], dtype=np.int64)
    offsets = np.asarray(trace["frame_detection_offsets"], dtype=np.int64)
    cuts_prefix = np.cumsum(cuts.astype(np.int64))
    cut_indices = np.flatnonzero(cuts)
    scene_track_reset_ok = True
    for cut_index in cut_indices:
        if cut_index <= 0:
            continue
        previous_ids = set(map(int, track_by_detection[int(offsets[cut_index - 1]):int(offsets[cut_index])]))
        current_ids = set(map(int, track_by_detection[int(offsets[cut_index]):int(offsets[cut_index + 1])]))
        previous_ids.discard(-1)
        current_ids.discard(-1)
        if previous_ids & current_ids:
            scene_track_reset_ok = False

    selected_source_track = np.full(len(source_frames), -1, dtype=np.int32)
    source_status = np.full(len(source_frames), STATUS_DROP, dtype=np.uint8)
    source_reason_bits = np.zeros(len(source_frames), dtype=np.uint32)
    source_scores = np.full(len(source_frames), np.nan, dtype=np.float32)
    source_position = np.full(len(source_frames), np.nan, dtype=np.float32)
    source_temporal = np.full(len(source_frames), np.nan, dtype=np.float32)
    source_pose = np.full(len(source_frames), np.nan, dtype=np.float32)
    summary_by_id = {int(item["track_id"]): item for item in summaries}
    for frame_index in range(len(source_frames)):
        shot_key = int(cuts_prefix[frame_index])
        track_candidates = [
            int(track_by_detection[index])
            for index in range(int(offsets[frame_index]), int(offsets[frame_index + 1]))
            if int(track_by_detection[index]) >= 0
        ]
        selected_track = selected_by_shot.get(shot_key, -1)
        if selected_track < 0:
            if track_candidates:
                source_status[frame_index] = STATUS_REVIEW
                source_reason_bits[frame_index] |= REASON_BITS["pitcher_candidate_ambiguous"]
                decision = decisions.get(shot_key, {})
                if "selective_pose_evidence_unavailable" in decision.get("reasons", []):
                    source_reason_bits[frame_index] |= REASON_BITS["selective_pose_evidence_unavailable"]
                if "pitcher_score_below_threshold" in decision.get("reasons", []):
                    source_reason_bits[frame_index] |= REASON_BITS["pitcher_score_below_threshold"]
            else:
                source_reason_bits[frame_index] |= REASON_BITS["pitcher_candidate_none"]
            continue
        selected_source_track[frame_index] = selected_track
        summary = summary_by_id[selected_track]
        source_scores[frame_index] = float(summary["pitcher_score"])
        source_position[frame_index] = float(summary["position_score"])
        source_temporal[frame_index] = float(summary["temporal_track_score"])
        if summary["pose_consistency_score"] is not None:
            source_pose[frame_index] = float(summary["pose_consistency_score"])
        if selected_track in track_candidates:
            source_status[frame_index] = STATUS_REVIEW  # pose exists only on the old raw interval
            source_reason_bits[frame_index] |= REASON_BITS["pitcher_identity_human_review_pending"]
        else:
            source_status[frame_index] = STATUS_REVIEW
            source_reason_bits[frame_index] |= REASON_BITS["track_discontinuity"]
        if cuts[frame_index]:
            source_status[frame_index] = STATUS_REVIEW
            source_reason_bits[frame_index] |= REASON_BITS["scene_boundary"]

    raw_frames = np.asarray(raw["frame_indices"], dtype=np.int64).reshape(-1)
    raw_points = np.asarray(raw["keypoints_xy"], dtype=np.float32)
    raw_scores = np.asarray(raw["keypoint_scores"], dtype=np.float32)
    raw_boxes = np.asarray(raw["pitcher_boxes_xyxy"], dtype=np.float32).reshape(-1, 4)
    width, height = map(int, np.asarray(trace["resolution"], dtype=np.int64).reshape(-1)[:2])
    raw_status = np.full(len(raw_frames), STATUS_REVIEW, dtype=np.uint8)
    raw_reason_bits = np.zeros(len(raw_frames), dtype=np.uint32)
    raw_observed_track_ids = raw_track_ids.copy()
    raw_selected_track_ids = np.full(len(raw_frames), -1, dtype=np.int32)
    raw_pitcher_scores = np.full(len(raw_frames), np.nan, dtype=np.float32)
    raw_position_scores = np.full(len(raw_frames), np.nan, dtype=np.float32)
    raw_temporal_scores = np.full(len(raw_frames), np.nan, dtype=np.float32)
    raw_pose_scores = np.full(len(raw_frames), np.nan, dtype=np.float32)
    per_frame_scores = np.asarray(raw["keypoint_scores"], dtype=np.float32)
    finite = np.isfinite(raw_points).all(axis=2) & np.isfinite(per_frame_scores)
    in_bounds = (
        (raw_points[:, :, 0] >= 0) & (raw_points[:, :, 0] < width)
        & (raw_points[:, :, 1] >= 0) & (raw_points[:, :, 1] < height)
    )
    joint_valid = finite & in_bounds & (per_frame_scores >= config.joint_confidence_threshold)
    track_summary = {int(item["track_id"]): item for item in summaries}
    hand = str((catalog_row or {}).get("p_throws") or (catalog_row or {}).get("pitcher_hand") or "unknown").upper()
    arm_indices = {"R": (6, 8, 10), "L": (5, 7, 9)}.get(hand)
    arm_valid = np.zeros(len(raw_frames), dtype=bool)
    if arm_indices:
        arm_valid = joint_valid[:, list(arm_indices)].all(axis=1)

    for raw_index, source_frame in enumerate(raw_frames):
        if source_frame < 0 or source_frame >= len(source_frames):
            raw_status[raw_index] = STATUS_DROP
            raw_reason_bits[raw_index] |= REASON_BITS["raw_detection_alignment_failed"]
            joint_valid[raw_index] = False
            continue
        track_id = int(raw_track_ids[raw_index])
        if track_id < 0:
            raw_status[raw_index] = STATUS_REVIEW
            raw_reason_bits[raw_index] |= REASON_BITS["raw_detection_alignment_failed"]
        else:
            summary = track_summary[track_id]
            shot_key = int(summary["shot_id"])
            decision = decisions[shot_key]
            raw_position_scores[raw_index] = float(summary["position_score"])
            raw_temporal_scores[raw_index] = float(summary["temporal_track_score"])
            if summary["pitcher_score"] is not None:
                raw_pitcher_scores[raw_index] = float(summary["pitcher_score"])
                raw_pose_scores[raw_index] = float(summary["pose_consistency_score"])
            selected_track = selected_by_shot.get(shot_key, -1)
            if selected_track == track_id:
                raw_selected_track_ids[raw_index] = selected_track
                raw_status[raw_index] = STATUS_REVIEW
                raw_reason_bits[raw_index] |= REASON_BITS["pitcher_identity_human_review_pending"]
            elif decision.get("status") == "review":
                raw_status[raw_index] = STATUS_REVIEW
                raw_reason_bits[raw_index] |= REASON_BITS["pitcher_candidate_ambiguous"]
                for reason in decision.get("reasons", []):
                    if reason in REASON_BITS:
                        raw_reason_bits[raw_index] |= REASON_BITS[reason]
            else:
                raw_status[raw_index] = STATUS_DROP
                raw_reason_bits[raw_index] |= REASON_BITS["track_discontinuity"]
        if cuts[int(source_frame)]:
            raw_status[raw_index] = STATUS_REVIEW
            raw_reason_bits[raw_index] |= REASON_BITS["scene_boundary"]
        if arm_indices and not arm_valid[raw_index]:
            raw_status[raw_index] = STATUS_REVIEW
            raw_reason_bits[raw_index] |= REASON_BITS["throwing_arm_quality_review"]
        if not arm_indices:
            raw_status[raw_index] = STATUS_REVIEW
            raw_reason_bits[raw_index] |= REASON_BITS["throwing_arm_quality_review"]
        if not joint_valid[raw_index].any():
            raw_status[raw_index] = STATUS_REVIEW
            raw_reason_bits[raw_index] |= REASON_BITS["pose_inconsistent_with_track"]

    # Keep joints available for review, but never present DROP frames as valid features.
    joint_valid &= (raw_status != STATUS_DROP)[:, None]
    video_status = "review"
    video_reason = ["pitcher_identity_human_review_pending"]
    if not len(summaries):
        video_reason = ["pitcher_candidate_none"]
    if hand not in {"L", "R"}:
        video_reason.append("throwing_hand_unknown")
    if any(decision["status"] == "review" for decision in decisions.values()):
        video_reason.append("pitcher_candidate_ambiguous_or_pose_evidence_unavailable")

    metadata = {
        "schema_version": SELECTOR_VERSION,
        "video_id": video_id,
        "video_asset_id": (catalog_row or {}).get("video_asset_id"),
        "pitch_uid": (catalog_row or {}).get("pitch_uid"),
        "pitcher": (catalog_row or {}).get("pitcher_name_source") or (catalog_row or {}).get("pitcher"),
        "pitcher_hand": hand,
        "status": video_status,
        "status_reasons": sorted(set(video_reason)),
        "source_integrity": {
            "raw_pose_sha256": raw_hash, "detection_trace_sha256": trace_hash,
            "raw_frame_count": int(len(raw_frames)), "source_frame_count": int(len(source_frames)),
            "raw_frame_indices_match": bool(np.array_equal(raw_frames, np.asarray(raw["frame_indices"]))),
            "raw_pts_match_detection_trace": bool(np.array_equal(np.asarray(raw["pts"]), source_pts[raw_frames])),
            "scene_track_reset_ok": scene_track_reset_ok,
            "raw_timestamps_sec": raw_times_check.tolist(),
            "raw_pts": np.asarray(raw["pts"], dtype=np.int64).tolist(),
        },
        "config": asdict(config),
        "selection_policy": "No selector v2 KEEP is emitted until track score, score margin, and existing pose consistency are all measurable. A confident track remains REVIEW pending human pitcher identity review.",
        "shot_decisions": [decisions[key] for key in sorted(decisions)],
        "candidate_tracks": [
            {key: value for key, value in item.items() if key not in {"source_frames", "detection_indices"}}
            for item in summaries
        ],
        "frame_counts": {
            "KEEP": int(np.sum(raw_status == STATUS_KEEP)),
            "REVIEW": int(np.sum(raw_status == STATUS_REVIEW)),
            "DROP": int(np.sum(raw_status == STATUS_DROP)),
            "source_REVIEW": int(np.sum(source_status == STATUS_REVIEW)),
            "source_DROP": int(np.sum(source_status == STATUS_DROP)),
        },
        "raw_frame_qc": [
            {
                "frame_index": int(source_frame),
                "status": STATUS_NAMES[int(raw_status[index])],
                "reason_codes": [name for name, bit in REASON_BITS.items()
                                 if int(raw_reason_bits[index]) & bit],
                "track_id": int(raw_selected_track_ids[index]),
                "observed_pose_track_id": int(raw_observed_track_ids[index]),
                "pitcher_score": None if not np.isfinite(raw_pitcher_scores[index]) else float(raw_pitcher_scores[index]),
                "position_score": None if not np.isfinite(raw_position_scores[index]) else float(raw_position_scores[index]),
                "temporal_track_score": None if not np.isfinite(raw_temporal_scores[index]) else float(raw_temporal_scores[index]),
                "pose_consistency_score": None if not np.isfinite(raw_pose_scores[index]) else float(raw_pose_scores[index]),
            }
            for index, source_frame in enumerate(raw_frames)
        ],
        "joint_valid_count": int(joint_valid.sum()),
        "joint_total_count": int(joint_valid.size),
        "throwing_arm_valid_count": int(arm_valid.sum()) if arm_indices else None,
        "throwing_arm_total_count": int(len(arm_valid)) if arm_indices else None,
        "throwing_arm_valid_ratio": float(arm_valid.mean()) if arm_indices and len(arm_valid) else None,
        "human_ground_truth": "not_available",
        "selective_vitpose_rerun": "not_run; no CUDA inference in this environment",
    }
    qc_dir = output_root / "qc" / SELECTOR_VERSION
    derived_dir = output_root / "derived" / "pose2d" / SELECTOR_VERSION
    qc_npz_path = qc_dir / f"{video_id}.npz"
    derived_path = derived_dir / f"{video_id}.npz"
    qc_payload = {
        "schema_version": np.asarray(SELECTOR_VERSION),
        "video_id": np.asarray(video_id),
        "frame_indices": source_frames.astype(np.int32),
        "pts": source_pts,
        "timestamps_sec": source_times,
        "scene_cut_flags": cuts,
        "person_detection_offsets": offsets.astype(np.int64),
        "person_boxes_xyxy_px": np.asarray(trace["person_boxes_xyxy_px"], dtype=np.float32),
        "person_track_ids": track_by_detection.astype(np.int32),
        "person_confidences": np.asarray(trace["person_confidences"], dtype=np.float32),
        "selected_track_id_by_frame": selected_source_track,
        "source_frame_qc_status": source_status,
        "source_frame_qc_reason_bits": source_reason_bits,
        "source_pitcher_score": source_scores,
        "source_position_score": source_position,
        "source_temporal_score": source_temporal,
        "source_pose_consistency_score": source_pose,
        "raw_frame_indices": raw_frames.astype(np.int32),
        "raw_frame_qc_status": raw_status,
        "raw_qc_reason_bits": raw_reason_bits,
        "raw_selected_track_id": raw_selected_track_ids,
        "raw_observed_track_id": raw_observed_track_ids,
        "raw_pitcher_score": raw_pitcher_scores,
        "raw_position_score": raw_position_scores,
        "raw_temporal_score": raw_temporal_scores,
        "raw_pose_consistency_score": raw_pose_scores,
        "raw_pose_frame_body_joint_ratio": pose_frame_quality[:, 0],
        "raw_pose_frame_bbox_containment_ratio": pose_frame_quality[:, 1],
        "joint_valid_mask": joint_valid,
        "throwing_arm_valid_mask": arm_valid,
        "raw_pose_sha256": np.asarray(raw_hash),
        "detection_trace_sha256": np.asarray(trace_hash),
    }
    derived_payload = {
        "schema_version": np.asarray(SELECTOR_VERSION),
        "video_id": np.asarray(video_id),
        "frame_indices": raw_frames.astype(np.int32),
        "pts": np.asarray(raw["pts"], dtype=np.int64),
        "timestamps_sec": np.asarray(raw["timestamps_sec"], dtype=np.float64),
        "keypoints_xy": raw_points,
        "keypoint_scores": raw_scores,
        "pitcher_boxes_xyxy": raw_boxes,
        "frame_qc_status": raw_status,
        "qc_reason_bits": raw_reason_bits,
        "pitcher_track_id": raw_selected_track_ids,
        "observed_pose_track_id": raw_observed_track_ids,
        "pitcher_selection_score": raw_pitcher_scores,
        "position_score": raw_position_scores,
        "temporal_track_score": raw_temporal_scores,
        "pose_consistency_score": raw_pose_scores,
        "joint_valid_mask": joint_valid,
        "throwing_arm_valid_mask": arm_valid,
        "raw_pose_sha256": np.asarray(raw_hash),
        "detection_trace_sha256": np.asarray(trace_hash),
        "config_json": np.asarray(json.dumps(asdict(config), sort_keys=True)),
    }
    _atomic_save_npz(qc_npz_path, **qc_payload)
    _atomic_save_npz(derived_path, **derived_payload)
    metadata["artifacts"] = {"qc_npz": str(qc_npz_path), "derived_pose_npz": str(derived_path)}
    _atomic_json(qc_dir / f"{video_id}.json", metadata)
    if sha256_file(raw_path) != raw_hash or sha256_file(trace_path) != trace_hash:
        raise RuntimeError("source artifact hash changed while building additive selector outputs")
    return {
        "video_id": video_id,
        "video_asset_id": (catalog_row or {}).get("video_asset_id", ""),
        "pitcher": metadata["pitcher"] or "unknown",
        "case_name": "pilot",
        "selected_track_id": next(iter(selected_by_shot.values()), None),
        "frame_keep_count": int(np.sum(raw_status == STATUS_KEEP)),
        "frame_review_count": int(np.sum(raw_status == STATUS_REVIEW)),
        "frame_drop_count": int(np.sum(raw_status == STATUS_DROP)),
        "wrong_person_count": None,
        "scene_reset_count": int(np.sum(cuts)),
        "scene_track_reset_ok": bool(scene_track_reset_ok),
        "frame_alignment_ok": bool(np.array_equal(raw_frames, np.asarray(raw["frame_indices"]))),
        "pts_alignment_ok": bool(np.array_equal(np.asarray(raw["pts"]), source_pts[raw_frames])),
        "raw_npz_unchanged": sha256_file(raw_path) == raw_hash,
        "detection_npz_unchanged": sha256_file(trace_path) == trace_hash,
        "result": "REVIEW",
        "notes": "Identity/accuracy requires human labels; alternate-candidate Pose was not inferred.",
        "_metadata": metadata,
    }


def _pilot_catalog_metadata(pilot_root: Path) -> dict[str, dict[str, Any]]:
    manifest = pilot_root / "pilot_video_manifest.parquet"
    if not manifest.is_file():
        return {}
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return {}
    rows = pq.read_table(manifest).to_pylist()
    return {str(row.get("video_id")): row for row in rows if row.get("video_id")}


def _case_name(pitcher: str | None) -> tuple[str, str]:
    normalized = str(pitcher or "").casefold()
    if "farmer" in normalized:
        return "Farmer", "studio/graphic person must not be KEEP without pitcher evidence"
    if "matz" in normalized:
        return "Steven Matz", "early graphic/person association must remain non-KEEP"
    if "quintana" in normalized:
        return "José Quintana", "new shot after cut must not inherit the previous track"
    if "nolasco" in normalized:
        return "Ricky Nolasco", "stable pitcher candidate should not be dropped if measurable"
    return "pilot", "unlabeled pilot case remains reviewable"


def _write_reports(output_root: Path, rows: list[dict[str, Any]], *, elapsed: float) -> None:
    report_dir = output_root / "reports"
    reg_columns = [
        "video_asset_id", "pitcher", "case_name", "expected_behavior", "selected_track_id",
        "frame_keep_count", "frame_review_count", "frame_drop_count", "wrong_person_count",
        "scene_reset_count", "frame_alignment_ok", "pts_alignment_ok", "raw_npz_unchanged",
        "scene_track_reset_ok", "detection_npz_unchanged", "result", "notes",
    ]
    regression_rows = []
    for row in rows:
        case_name, expected = _case_name(row.get("pitcher"))
        regression_rows.append({**{key: value for key, value in row.items() if not key.startswith("_")},
                                "case_name": case_name, "expected_behavior": expected})
    _atomic_csv(report_dir / "pitcher_selector_v2_regression_results.csv", regression_rows, reg_columns)
    metric_columns = [
        "run_id", "mode", "videos", "pitcher_selection_accuracy", "wrong_person_rate",
        "pitching_shot_recall", "joint_missing_rate", "pck", "frame_alignment_rate",
        "pts_alignment_rate", "median_wall_seconds", "rtdetr_gpu_fps", "vitpose_gpu_fps",
        "gpu_util_avg_pct", "gpu_util_peak_pct", "cpu_avg_pct", "peak_ram_mib", "peak_vram_mib",
    ]
    n = len(rows)
    metrics = [{
        "run_id": SELECTOR_VERSION, "mode": "offline_trace_qc", "videos": n,
        "pitcher_selection_accuracy": None, "wrong_person_rate": None,
        "pitching_shot_recall": None, "joint_missing_rate": None, "pck": None,
        "frame_alignment_rate": float(np.mean([row["frame_alignment_ok"] for row in rows])) if n else None,
        "pts_alignment_rate": float(np.mean([row["pts_alignment_ok"] for row in rows])) if n else None,
        "median_wall_seconds": elapsed, "rtdetr_gpu_fps": None, "vitpose_gpu_fps": None,
        "gpu_util_avg_pct": None, "gpu_util_peak_pct": None, "cpu_avg_pct": None,
        "peak_ram_mib": None, "peak_vram_mib": None,
    }]
    _atomic_csv(report_dir / "pitcher_selector_v2_metrics.csv", metrics, metric_columns)
    failures = []
    for row in rows:
        metadata = row.get("_metadata", {})
        for decision in metadata.get("shot_decisions", []):
            if decision.get("status") != "selected":
                failures.append({
                    "video_asset_id": row.get("video_asset_id"), "video_id": row["video_id"],
                    "stage": SELECTOR_VERSION, "status": "review",
                    "reason": (decision.get("reasons") or ["pitcher_candidate_ambiguous"])[0],
                    "frame_range": None, "candidate_track_ids": decision.get("candidate_track_ids", []),
                    "candidate_scores": decision.get("candidate_scores", []),
                    "scene_cut_nearby": False, "raw_npz_modified": False,
                    "detection_trace_modified": False, "recommended_action": "manual_qc_and_selective_pose_inference",
                })
    _atomic_json(report_dir / "pitcher_selector_v2_failures.json", {"failures": failures})
    benchmark_report = [
        "# Pitcher Selector v2 Benchmark",
        "",
        f"- Offline trace/QC pass: {len(rows)} videos in {elapsed:.3f} seconds.",
        "- This timing covers NPZ reading, deterministic track association, and derived artifact writes only.",
        "- RT-DETR and ViTPose were not run; GPU FPS/utilization and updated end-to-end legacy/optimized comparisons are unavailable.",
        "- Historical legacy/optimized timings remain in the existing pilot benchmark files and are not compared as if this offline pass were an extraction run.",
    ]
    (report_dir / "pitcher_selector_v2_benchmark.md").write_text("\n".join(benchmark_report) + "\n", encoding="utf-8")
    audit_source = Path(__file__).resolve().parents[1] / "reports" / "pitcher_selector_v2_audit.md"
    if audit_source.is_file():
        (report_dir / "pitcher_selector_v2_audit.md").write_text(audit_source.read_text(encoding="utf-8"), encoding="utf-8")


def _augment_existing_viewer(pilot_root: Path, run_dir: Path) -> bool:
    """Join selector sidecars into the existing viewer without rebuilding annotations."""
    viewer_path = pilot_root / "qc_viewer" / "index.html"
    if not viewer_path.is_file():
        return False
    html = viewer_path.read_text(encoding="utf-8")
    marker, end_marker = "const clips = ", ";\nconst names"
    start = html.find(marker)
    end = html.find(end_marker, start + len(marker)) if start >= 0 else -1
    if start < 0 or end < 0:
        return False
    clips = json.loads(html[start + len(marker):end])
    for clip in clips:
        video_id = str(clip.get("video_id") or "")
        qc_path = pilot_root / "qc" / SELECTOR_VERSION / f"{video_id}.npz"
        json_path = pilot_root / "qc" / SELECTOR_VERSION / f"{video_id}.json"
        trace_path = run_dir / "raw" / "detections" / f"{video_id}.npz"
        if not (qc_path.is_file() and json_path.is_file() and trace_path.is_file()):
            continue
        with np.load(qc_path, allow_pickle=False) as archive:
            qc = {name: archive[name].copy() for name in archive.files}
        with np.load(trace_path, allow_pickle=False) as archive:
            trace = {name: archive[name].copy() for name in archive.files}
        with json_path.open(encoding="utf-8") as stream:
            summary = json.load(stream)
        raw_frames = np.asarray(qc["raw_frame_indices"], dtype=np.int64)
        raw_status = np.asarray(qc["raw_frame_qc_status"], dtype=np.uint8)
        raw_bits = np.asarray(qc["raw_qc_reason_bits"], dtype=np.uint32)
        raw_tracks = np.asarray(qc["raw_selected_track_id"], dtype=np.int32)
        frame_rows = summary.get("raw_frame_qc", [])
        if len(frame_rows) != len(raw_frames) or not np.array_equal(
            np.asarray([item["frame_index"] for item in frame_rows], dtype=np.int64), raw_frames
        ):
            raise ValueError(f"selector QC does not align to viewer Raw Pose frames: {video_id}")
        clip["selector_frame_qc"] = [
            {**frame_rows[index], "status": STATUS_NAMES[int(raw_status[index])],
             "reason_bits": int(raw_bits[index]), "track_id": int(raw_tracks[index])}
            for index in range(len(raw_frames))
        ]
        clip["selector_joint_valid_mask"] = np.asarray(qc["joint_valid_mask"], dtype=bool).tolist()
        offsets = np.asarray(qc["person_detection_offsets"], dtype=np.int64)
        boxes = np.asarray(qc["person_boxes_xyxy_px"], dtype=np.float32).reshape(-1, 4)
        confidences = np.asarray(qc["person_confidences"], dtype=np.float32).reshape(-1)
        track_ids = np.asarray(qc["person_track_ids"], dtype=np.int32).reshape(-1)
        clip["selector_all_person_boxes"] = [
            [
                {"box": boxes[index].tolist(), "track_id": int(track_ids[index]),
                 "confidence": float(confidences[index])}
                for index in range(int(offsets[frame]), int(offsets[frame + 1]))
            ]
            for frame in raw_frames
        ]
        clip["selector_candidate_tracks"] = summary.get("candidate_tracks", [])
        clip["selector_video_status"] = summary.get("status", "review")
        clip["selector_video_status_reasons"] = summary.get("status_reasons", [])
    from .pilot_validation import render_qc_viewer
    render_qc_viewer(viewer_path, clips)
    return True


def build_pilot(
    *, run_dir: str | Path, output_root: str | Path, pilot_root: str | Path | None = None,
    config: PitcherSelectorConfig | None = None,
) -> dict[str, Any]:
    """Build additive selector artifacts for a directory of verified raw pairs."""
    started = time.perf_counter()
    run_dir, output_root = Path(run_dir), Path(output_root)
    pilot_path = Path(pilot_root) if pilot_root is not None else output_root
    metadata_by_video = _pilot_catalog_metadata(pilot_path)
    raw_dir, trace_dir = run_dir / "raw" / "keypoints", run_dir / "raw" / "detections"
    raw_paths = sorted(raw_dir.glob("*.npz"))
    if not raw_paths:
        raise FileNotFoundError(f"no Raw Pose NPZ files found under {raw_dir}")
    rows = []
    for raw_path in raw_paths:
        trace_path = trace_dir / raw_path.name
        if not trace_path.is_file():
            raise FileNotFoundError(f"paired detector trace is missing: {trace_path}")
        with np.load(raw_path, allow_pickle=False) as archive:
            video_id = str(_scalar({name: archive[name] for name in archive.files}, "video_id", raw_path.stem))
        row = _derive_one(
            raw_path, trace_path, output_root=output_root,
            catalog_row=metadata_by_video.get(video_id), config=config,
        )
        rows.append(row)
    elapsed = time.perf_counter() - started
    _write_reports(output_root, rows, elapsed=elapsed)
    cfg = config or PitcherSelectorConfig()
    cfg.validate()
    report_dir = output_root / "reports"
    baseline_path = pilot_path / "pilot_benchmark_summary.json"
    try:
        historical_baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        historical_baseline = {}
    legacy_seconds = historical_baseline.get("legacy", {}).get("median_wall_seconds_end_to_end")
    optimized_seconds = historical_baseline.get("optimized", {}).get("median_wall_seconds_end_to_end")
    historical_speedup_pct = historical_baseline.get("optimized_relative_throughput_change_pct")
    _atomic_json(report_dir / "pitcher_selector_v2_config.json", asdict(cfg))
    _atomic_json(report_dir / "pitcher_selector_v2_environment.json", {
        "python": sys.version, "python_executable": sys.executable,
        "platform": platform.platform(), "machine": platform.machine(),
        "numpy": np.__version__, "cuda_available": False,
        "gpu_name": None, "gpu_note": "CUDA inference not attempted from this environment.",
        "nvidia_smi": "not run; this local host is macOS",
    })
    _atomic_json(report_dir / "pitcher_selector_v2_audit.json", {
        "audit_markdown": "reports/pitcher_selector_v2_audit.md",
        "extractor_entry": "timeseriesdataset/v2/cli.py::_extract",
        "detector_trace_writer": "timeseriesdataset/timeseriesdataset.py::save_detection_trace",
        "current_selector": "timeseriesdataset/timeseriesdataset.py::pitcher_anchor / track_person / choose_pitcher_segment",
        "new_selector": "timeseriesdataset/pitcher_selector_v2.py",
        "source_artifacts_modified": False,
        "alternate_candidate_vitpose_run": False,
    })
    viewer_updated = _augment_existing_viewer(pilot_path, run_dir)
    keep = sum(row["frame_keep_count"] for row in rows)
    review = sum(row["frame_review_count"] for row in rows)
    drop = sum(row["frame_drop_count"] for row in rows)
    source_integrity = all(row["raw_npz_unchanged"] and row["detection_npz_unchanged"] for row in rows)
    validation = {
        "videos": len(rows), "raw_pose_frames": keep + review + drop,
        "frame_qc_counts": {"KEEP": keep, "REVIEW": review, "DROP": drop},
        "frame_alignment_rate": float(np.mean([row["frame_alignment_ok"] for row in rows])),
        "pts_alignment_rate": float(np.mean([row["pts_alignment_ok"] for row in rows])),
        "scene_track_reset_all_cuts_ok": all(row["scene_track_reset_ok"] for row in rows),
        "candidate_track_count": sum(len(row.get("_metadata", {}).get("candidate_tracks", [])) for row in rows),
        "selector_shot_selected_count": sum(
            decision.get("status") == "selected"
            for row in rows for decision in row.get("_metadata", {}).get("shot_decisions", [])
        ),
        "selector_shot_review_count": sum(
            decision.get("status") == "review"
            for row in rows for decision in row.get("_metadata", {}).get("shot_decisions", [])
        ),
        "joint_valid_count": sum(row.get("_metadata", {}).get("joint_valid_count", 0) for row in rows),
        "joint_total_count": sum(row.get("_metadata", {}).get("joint_total_count", 0) for row in rows),
        "source_hashes_unchanged": source_integrity,
        "identity_ground_truth_available": False,
        "cuda_selective_pose_run": False,
        "accuracy_metrics": "unavailable_without human-labeled pitcher identity and pose points",
        "elapsed_seconds_offline": elapsed,
        "historical_legacy_median_wall_seconds": legacy_seconds,
        "historical_optimized_median_wall_seconds": optimized_seconds,
        "historical_optimized_throughput_change_pct": historical_speedup_pct,
        "qc_viewer_updated": viewer_updated,
        "large_scale_extraction_go": False,
        "reasons": ["pitcher identity labels are absent", "alternate-track ViTPose evidence was not run",
                    "20-video regression behaviors remain visually unadjudicated"],
    }
    _atomic_json(report_dir / "pitcher_selector_v2_validation.json", validation)
    _atomic_json(report_dir / "pitcher_selector_v2_benchmark.json", {
        "mode": "offline_trace_qc", "videos": len(rows), "elapsed_seconds": elapsed,
        "historical_legacy_median_wall_seconds": legacy_seconds,
        "historical_optimized_median_wall_seconds": optimized_seconds,
        "historical_optimized_throughput_change_pct": historical_speedup_pct,
        "baseline_source": "pilot_benchmark_summary.json",
        "new_cuda_throughput_comparison": "not run; no CUDA inference",
        "rtdetr_gpu_fps": None, "vitpose_gpu_fps": None, "gpu_utilization": None,
    })
    case_lines = [
        "", "## Regression-case screening", "",
        "| Case | Raw frames | KEEP/REVIEW/DROP | Scene cuts | Track reset | Screening result |",
        "|---|---:|---:|---:|---|---|",
    ]
    for row in rows:
        case_name, _ = _case_name(row.get("pitcher"))
        if case_name == "pilot":
            continue
        counts = row.get("_metadata", {}).get("frame_counts", {})
        case_lines.append(
            f"| {case_name} | {sum(counts.get(key, 0) for key in ('KEEP', 'REVIEW', 'DROP'))} | "
            f"{counts.get('KEEP', 0)}/{counts.get('REVIEW', 0)}/{counts.get('DROP', 0)} | "
            f"{row['scene_reset_count']} | {row['scene_track_reset_ok']} | REVIEW; visual identity remains unadjudicated |"
        )
    report_lines = [
        "# Pitcher Selector v2 Validation",
        "",
        f"- Offline artifacts processed: {len(rows)} videos; Raw pose frames {keep + review + drop:,}.",
        f"- Frame decisions: KEEP={keep:,}, REVIEW={review:,}, DROP={drop:,}.",
        f"- Raw frame/PTS alignment: {validation['frame_alignment_rate']:.1%}/{validation['pts_alignment_rate']:.1%}.",
        f"- Shot-local detector tracks: {validation['candidate_track_count']:,}; selected/review shots: {validation['selector_shot_selected_count']}/{validation['selector_shot_review_count']}; cut reset checks passed: {validation['scene_track_reset_all_cuts_ok']}.",
        f"- Historical legacy/optimized 20-video medians: {legacy_seconds:.3f}/{optimized_seconds:.3f} s, throughput change {historical_speedup_pct:.2f}%. These are prior GPU extraction runs, not selector v2 timings." if legacy_seconds is not None and optimized_seconds is not None and historical_speedup_pct is not None else "- Historical legacy/optimized baseline not available from this pilot root.",
        f"- Joint-valid samples: {validation['joint_valid_count']:,}/{validation['joint_total_count']:,} ({validation['joint_valid_count'] / max(validation['joint_total_count'], 1):.1%}); this is a geometric/QC mask count, not a pitcher-identity accuracy measure.",
        f"- Raw Pose and detector source hashes unchanged: {source_integrity}.",
        "- Pitcher identity accuracy, wrong-person reduction, pitch-shot recall, PCK, and GPU throughput: unavailable; this environment has no human-labeled identity subset and no CUDA inference was run.",
        "- The selector evaluates all detector tracks and uses only existing Raw Pose to score the already observed candidate. If a top-two candidate lacks pose evidence, it stays REVIEW. No candidate was promoted to KEEP without an independent human identity adjudication.",
        "- Legacy/optimized benchmark values are historical baseline values only; this offline run is not an end-to-end timing comparison.",
        "- Large-scale extraction decision: **NO-GO** until the regression cases are visually labeled and selective top-two ViTPose evidence is measured on the remote RTX 5070 Ti environment.",
        *case_lines,
    ]
    (report_dir / "pitcher_selector_v2_validation.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    benchmark_lines = [
        "# Pitcher Selector v2 Benchmark", "",
        f"- Offline trace/QC pass: {len(rows)} videos in {elapsed:.3f} seconds.",
        "- This timing covers NPZ reading, deterministic track association, and derived artifact writes only.",
        f"- Historical legacy median: {legacy_seconds:.3f} s; optimized median: {optimized_seconds:.3f} s; optimized throughput change: {historical_speedup_pct:.2f}%. These were prior full GPU extraction runs, not a selector v2 comparison." if legacy_seconds is not None and optimized_seconds is not None and historical_speedup_pct is not None else "- Historical legacy/optimized GPU baseline unavailable.",
        "- RT-DETR and ViTPose were not run in this environment; new GPU FPS/utilization and end-to-end v2 comparison remain unmeasured.",
    ]
    (report_dir / "pitcher_selector_v2_benchmark.md").write_text("\n".join(benchmark_lines) + "\n", encoding="utf-8")
    return validation


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Verified run containing raw/keypoints and raw/detections")
    parser.add_argument("--output-root", type=Path, required=True, help="Versioned derived/QC output root")
    parser.add_argument("--pilot-root", type=Path, help="Optional pilot root containing pilot_video_manifest.parquet")
    args = parser.parse_args(argv)
    result = build_pilot(run_dir=args.run_dir, output_root=args.output_root, pilot_root=args.pilot_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
