"""Conservative CPU shot segmentation and candidate evidence for shot-first runs.

This module contains deterministic, model-free helpers. It never claims that a
person detection is a pitcher identity; ambiguous candidates remain reviewable.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def segment_shots(
    frame_records: Sequence[Mapping[str, Any]],
    *,
    cut_threshold: float,
    short_shot_frames: int = 6,
    uncertainty_margin: float = 0.05,
    cut_merge_window_frames: int = 0,
) -> list[dict[str, Any]]:
    """Partition every decoded source frame into inclusive shots.

    A cut score belongs to the frame on its right, so that exact source frame
    starts the next shot. PTS and frame coordinates are copied without
    resampling. Near-threshold boundaries and short shots are surfaced for QC.
    """
    if not frame_records:
        return []
    if not math.isfinite(float(cut_threshold)) or cut_threshold < 0:
        raise ValueError("cut_threshold must be a finite non-negative value")
    if short_shot_frames < 1:
        raise ValueError("short_shot_frames must be positive")
    if cut_merge_window_frames < 0:
        raise ValueError("cut_merge_window_frames must be non-negative")

    candidate_cuts = []
    previous_pts = None
    for expected, record in enumerate(frame_records):
        frame_index = int(record["frame_index"])
        pts = int(record["pts"])
        if frame_index != expected:
            raise ValueError(f"non-contiguous source frame index {frame_index}; expected {expected}")
        if previous_pts is not None and pts <= previous_pts:
            raise ValueError(f"source PTS must increase strictly at frame {frame_index}")
        previous_pts = pts
        try:
            score = float(record.get("scene_cut_score", np.nan))
        except (TypeError, ValueError):
            score = np.nan
        if frame_index and np.isfinite(score) and score >= cut_threshold:
            candidate_cuts.append((frame_index, score))

    cut_clusters = []
    for frame_index, score in candidate_cuts:
        if (cut_clusters
                and frame_index - cut_clusters[-1][-1][0] <= cut_merge_window_frames):
            cut_clusters[-1].append((frame_index, score))
        else:
            cut_clusters.append([(frame_index, score)])
    selected_cuts = [
        max(cluster, key=lambda item: (item[1], -item[0]))
        for cluster in cut_clusters
    ]
    boundaries = [0, *(frame_index for frame_index, _ in selected_cuts)]
    uncertain_cuts = {
        frame_index for frame_index, score in selected_cuts
        if abs(score - cut_threshold) <= uncertainty_margin
    }

    boundaries.append(len(frame_records))
    shots = []
    for shot_id, (start, stop) in enumerate(zip(boundaries, boundaries[1:])):
        end = stop - 1
        count = stop - start
        start_record = frame_records[start]
        end_record = frame_records[end]
        shots.append({
            "shot_id": shot_id,
            "start_frame": start,
            "end_frame": end,
            "start_pts": int(start_record["pts"]),
            "end_pts": int(end_record["pts"]),
            "frame_count": count,
            "short_shot": count < int(short_shot_frames),
            "boundary_uncertain": start in uncertain_cuts or stop in uncertain_cuts,
            "boundary_status": "review" if start in uncertain_cuts or stop in uncertain_cuts else "stable",
            "decode_status": "complete",
        })
    if shots[0]["start_frame"] != 0 or shots[-1]["end_frame"] != len(frame_records) - 1:
        raise AssertionError("shot partition lost source frames")
    if sum(item["frame_count"] for item in shots) != len(frame_records):
        raise AssertionError("shot partition must cover each source frame exactly once")
    return shots


def representative_frame_indices(shot: Mapping[str, Any], *, expanded: bool = False) -> list[int]:
    """Return deterministic shot probes, including both exact source edges."""
    start, end = int(shot["start_frame"]), int(shot["end_frame"])
    fractions = (0.0, 0.2, 0.5, 0.8, 1.0) if expanded else (0.0, 0.5, 1.0)
    return sorted({start + int(round((end - start) * fraction)) for fraction in fractions})


def evaluate_shot_candidates(
    shots: Sequence[Mapping[str, Any]],
    sampled_detections: Mapping[int, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """Apply a recall-first proposal rule; any sampled person keeps the shot.

    The proposal is only a compute-selection heuristic, never a pitcher label.
    Empty initial probes are expected to receive the caller's expanded probes
    before this function is treated as final.
    """
    results = []
    for shot in shots:
        indices = list(shot.get("_evaluated_frame_indices") or representative_frame_indices(shot))
        counts = [len(sampled_detections.get(index, ())) for index in indices]
        confidences = [
            float(person.get("confidence", np.nan))
            for index in indices
            for person in sampled_detections.get(index, ())
        ]
        finite_confidences = [value for value in confidences if np.isfinite(value)]
        candidate = any(count > 0 for count in counts)
        ambiguous = candidate and (
            any(count > 1 for count in counts)
            or len(set(counts)) > 1
            or bool(shot.get("short_shot"))
            or bool(shot.get("boundary_uncertain"))
        )
        results.append({
            **dict(shot),
            "candidate": candidate,
            "candidate_reason": (
                "person_detected_in_representative_frame" if candidate
                else "no_person_in_expanded_representative_frames"
            ),
            "sampled_frame_indices": indices,
            "sampled_person_counts": counts,
            "candidate_score": float(np.mean(finite_confidences)) if finite_confidences else 0.0,
            "candidate_review_required": ambiguous,
            "dense_fallback_required": ambiguous,
        })
    return results


def infer_camera_view(
    boxes_xyxy: Iterable[Sequence[float]],
    *,
    width: int,
    height: int,
    manual_view: str | None = None,
) -> dict[str, Any]:
    """Return reviewed camera labels; otherwise retain unknown.

    Person box geometry can suggest close framing, but crop/zoom and camera
    position make that insufficient for a verified camera label. Such cases
    remain unknown until a reviewer confirms them.
    """
    known = {
        "center_field", "behind_pitcher", "behind_catcher", "behind_home_plate",
        "first_base_side", "third_base_side", "side_first_base", "side_third_base",
        "side", "closeup", "other",
    }
    if manual_view and str(manual_view) in known:
        return {"camera_view": str(manual_view), "source": "manual", "confidence": 1.0,
                "reason": "reviewed_manual_label"}
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    ratios = []
    for box in boxes_xyxy:
        values = np.asarray(box, dtype=float).reshape(-1)
        if values.shape != (4,) or not np.isfinite(values).all():
            continue
        box_height = max(0.0, values[3] - values[1]) / float(height)
        box_area = max(0.0, values[2] - values[0]) * max(0.0, values[3] - values[1])
        ratios.append((box_height, box_area / float(width * height)))
    if ratios and max(height_ratio for height_ratio, _ in ratios) >= 0.72 and max(area_ratio for _, area_ratio in ratios) >= 0.28:
        return {"camera_view": "unknown", "source": "unknown", "confidence": 0.0,
                "reason": "large_person_box_suggests_closeup_but_crop_and_zoom_are_unverified"}
    return {"camera_view": "unknown", "source": "unknown", "confidence": 0.0,
            "reason": "person_box_geometry_does_not_distinguish_broadcast_angle"}


def reviewed_manual_camera_view(row: Mapping[str, Any]) -> str | None:
    """Return a camera label only when its catalog provenance is explicitly manual."""
    if str(row.get("camera_view_source", "")).strip().lower() != "manual":
        return None
    label = str(row.get("camera_view", "")).strip()
    return label if label and label.lower() != "unknown" else None


def person_candidate_scores(
    detections: Sequence[Mapping[str, Any]],
    *,
    width: int,
    height: int,
    mound_roi: Sequence[float],
) -> list[tuple[float, Mapping[str, Any]]]:
    """Rank possible anchors using several weak cues without hard ROI exclusion."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    rx1, ry1, rx2, ry2 = map(float, mound_roi)
    roi_center = np.asarray(((rx1 + rx2) / 2, (ry1 + ry2) / 2))
    roi_half = np.maximum(np.asarray(((rx2 - rx1) / 2, (ry2 - ry1) / 2)), 1e-6)
    ranked = []
    for item in detections:
        box = np.asarray(item["box"], dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            continue
        x1, y1, x2, y2 = box
        foot = np.asarray(((x1 + x2) / (2 * width), y2 / height))
        center_distance = abs(float(foot[0]) - 0.5) * 2.0
        vertical_plausibility = 1.0 if 0.48 <= foot[1] <= 0.98 else 0.0
        person_height = max(0.0, y2 - y1) / height
        uprightness = min(1.0, max(0.0, (person_height - 0.08) / 0.42))
        normalized_distance = float(np.linalg.norm((foot - roi_center) / roi_half))
        roi_evidence = max(0.0, 1.0 - normalized_distance / math.sqrt(2.0))
        confidence = float(item.get("confidence", 0.0))
        score = (
            0.32 * confidence
            + 0.24 * (1.0 - center_distance)
            + 0.16 * vertical_plausibility
            + 0.12 * uprightness
            + 0.16 * roi_evidence
        )
        ranked.append((score, item))
    return sorted(ranked, key=lambda pair: (-pair[0], int(pair[1].get("person_id", -1))))


def anchor_is_ambiguous(ranked: Sequence[tuple[float, Mapping[str, Any]]], *, margin: float = 0.08) -> bool:
    """Flag near-tied people; selecting a top score never removes review state."""
    return len(ranked) > 1 and (float(ranked[0][0]) - float(ranked[1][0])) < margin

