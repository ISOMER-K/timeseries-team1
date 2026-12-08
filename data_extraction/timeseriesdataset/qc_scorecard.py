"""Auditable, project-defined acceptance scoring for the 2D pose pilot.

The score is an evidence/readiness rubric, not a published pose benchmark.
Clip correctness is reported separately with an exact binomial lower bound.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Iterable, Mapping

import numpy as np


MANUAL_FIELDS = (
    "evaluation_split",
    "camera_view",
    "playback_sync_correct",
    "pitcher_selection_correct",
    "pose_belongs_to_selected_person",
    "pitcher_track_continuous",
    "left_right_joint_mapping_correct",
    "shot_boundary_correct",
    "pitch_coverage_complete",
    "tracking_risk",
    "pose_quality",
    "critical_joint_localization_acceptable",
    "qc_status",
    "review_status",
    "reviewer",
    "review_timestamp_utc",
    "review_notes",
    "keypoint_ground_truth",
)

_YES = "yes"
_DOMAIN_WEIGHTS = {
    "source_timing_and_rendering": 20,
    "pitcher_identity_and_continuity": 20,
    "shot_and_pitch_coverage": 15,
    "visual_pose_acceptance": 20,
    "reproducibility_and_preservation": 15,
    "independent_acceptance": 10,
}
_SAMPLE_PHASES = {"pre_release", "release_vicinity", "follow_through", "challenge"}


def _validate_keypoint_ground_truth(video_id: str, frames: Any) -> list[dict[str, Any]]:
    if frames is None:
        return []
    if not isinstance(frames, list) or len(frames) > 5000:
        raise ValueError(f"Invalid keypoint_ground_truth frame list for video {video_id}.")
    validated = []
    seen_frames: set[int] = set()
    for frame in frames:
        if not isinstance(frame, Mapping):
            raise ValueError(f"Invalid keypoint_ground_truth frame for video {video_id}.")
        try:
            frame_index = int(frame["frame_index"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Invalid frame_index in keypoint_ground_truth for video {video_id}.") from None
        if frame_index < 0 or frame_index in seen_frames:
            raise ValueError(f"Duplicate or negative frame_index in keypoint_ground_truth for video {video_id}.")
        seen_frames.add(frame_index)
        phase = str(frame.get("sample_phase") or "")
        if phase not in _SAMPLE_PHASES:
            raise ValueError(f"Invalid sample_phase in keypoint_ground_truth for video {video_id}.")
        joints = frame.get("joints")
        if not isinstance(joints, list) or len(joints) > 17:
            raise ValueError(f"Invalid joints list in keypoint_ground_truth for video {video_id}.")
        seen_joints: set[int] = set()
        safe_joints = []
        for joint in joints:
            if not isinstance(joint, Mapping):
                raise ValueError(f"Invalid joint record in keypoint_ground_truth for video {video_id}.")
            try:
                index = int(joint["joint_index"])
                visibility = int(joint["visibility"])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Invalid joint_index or visibility in keypoint_ground_truth for video {video_id}.") from None
            if not 0 <= index < 17 or index in seen_joints:
                raise ValueError(f"Invalid or duplicate joint_index in keypoint_ground_truth for video {video_id}.")
            if visibility not in {0, 1, 2}:
                raise ValueError(f"Invalid visibility in keypoint_ground_truth for video {video_id}.")
            record: dict[str, Any] = {"joint_index": index, "visibility": visibility}
            if visibility > 0:
                try:
                    x, y = float(joint["x"]), float(joint["y"])
                except (KeyError, TypeError, ValueError):
                    raise ValueError(f"Visible landmark needs finite x/y in video {video_id}.") from None
                if not math.isfinite(x) or not math.isfinite(y):
                    raise ValueError(f"Visible landmark needs finite x/y in video {video_id}.")
                record.update({"x": x, "y": y})
            safe_joints.append(record)
            seen_joints.add(index)
        pts = frame.get("pts")
        if pts is not None and (not isinstance(pts, (int, float)) or not math.isfinite(float(pts))):
            raise ValueError(f"Invalid pts in keypoint_ground_truth for video {video_id}.")
        validated.append({"frame_index": frame_index, "sample_phase": phase, "pts": pts, "joints": safe_joints})
    return validated


def calculate_exact_binomial_lower_bound(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
) -> float | None:
    """One-sided Clopper-Pearson lower confidence bound for a binomial rate."""
    successes, trials = int(successes), int(trials)
    confidence = float(confidence)
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("Require 0 <= successes <= trials.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one.")
    if trials == 0:
        return None
    if successes == 0:
        return 0.0
    alpha = 1.0 - confidence
    if successes == trials:
        return alpha ** (1.0 / trials)

    def binomial_upper_tail(probability: float) -> float:
        if probability <= 0:
            return 0.0
        if probability >= 1:
            return 1.0
        log_pmf = (
            math.lgamma(trials + 1)
            - math.lgamma(successes + 1)
            - math.lgamma(trials - successes + 1)
            + successes * math.log(probability)
            + (trials - successes) * math.log1p(-probability)
        )
        log_terms = [log_pmf]
        current = log_pmf
        for index in range(successes, trials):
            current += (
                math.log(trials - index)
                - math.log(index + 1)
                + math.log(probability)
                - math.log1p(-probability)
            )
            log_terms.append(current)
        maximum = max(log_terms)
        return math.exp(maximum) * sum(math.exp(value - maximum) for value in log_terms)

    lower, upper = 0.0, 1.0
    for _ in range(80):
        middle = (lower + upper) / 2.0
        if binomial_upper_tail(middle) < alpha:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2.0


def _all_yes(row: Mapping[str, Any], fields: Iterable[str]) -> bool:
    return all(str(row.get(field) or "").strip().casefold() == _YES for field in fields)


def _fully_reviewed(row: Mapping[str, Any]) -> bool:
    decision_fields = (
        "playback_sync_correct",
        "pitcher_selection_correct",
        "pose_belongs_to_selected_person",
        "pitcher_track_continuous",
        "left_right_joint_mapping_correct",
        "shot_boundary_correct",
        "pitch_coverage_complete",
        "critical_joint_localization_acceptable",
    )
    review_timestamp = str(row.get("review_timestamp_utc") or "")
    try:
        timestamp_valid = datetime.fromisoformat(review_timestamp.replace("Z", "+00:00")).tzinfo is not None
    except ValueError:
        timestamp_valid = False
    return (
        row.get("review_status") == "reviewed"
        and bool(str(row.get("reviewer") or "").strip())
        and timestamp_valid
        and row.get("camera_view") in {"center_field", "behind_home_plate", "side", "closeup", "unknown"}
        and all(row.get(field) in {"yes", "no", "unclear"} for field in decision_fields)
        and row.get("tracking_risk") in {"unknown", "low", "medium", "high"}
        and row.get("pose_quality") in {"usable", "review", "unusable"}
        and row.get("qc_status") in {"pass", "review", "reject"}
    )


def _has_complete_pose_reference(row: Mapping[str, Any]) -> bool:
    frames = row.get("keypoint_ground_truth") or []
    complete_frame_ids: set[int] = set()
    phases: set[str] = set()
    for frame in frames:
        joints = frame.get("joints") or []
        observed: dict[int, int] = {}
        for joint in joints:
            try:
                index = int(joint["joint_index"])
                visibility = int(joint["visibility"])
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= index < 17 and visibility in {0, 1, 2}:
                observed[index] = visibility
        if len(observed) == 17:
            try:
                frame_id = int(frame["frame_index"])
            except (KeyError, TypeError, ValueError):
                continue
            complete_frame_ids.add(frame_id)
            phases.add(str(frame.get("sample_phase") or ""))
    metrics = row.get("keypoint_accuracy_metrics") or {}
    required_phases = {"pre_release", "release_vicinity", "follow_through"}
    return (
        len(complete_frame_ids) >= 3
        and required_phases.issubset(phases)
        and bool(metrics.get("pck_normalized_by_predicted_box_diagonal") is not None)
    )


def _pose_acceptance(row: Mapping[str, Any], pose_accuracy_threshold: float | None) -> bool:
    if pose_accuracy_threshold is None or not _has_complete_pose_reference(row):
        return False
    metrics = row.get("keypoint_accuracy_metrics") or {}
    pck = metrics.get("pck_normalized_by_predicted_box_diagonal")
    return (
        _all_yes(row, ("left_right_joint_mapping_correct", "critical_joint_localization_acceptable"))
        and row.get("pose_quality") == "usable"
        and row.get("qc_status") == "pass"
        and pck is not None
        and float(pck) >= pose_accuracy_threshold
    )


def _accepted_clip(row: Mapping[str, Any], pose_accuracy_threshold: float | None) -> bool:
    return (
        _fully_reviewed(row)
        and bool(row.get("source_pts_verified"))
        and _pose_acceptance(row, pose_accuracy_threshold)
        and row.get("camera_view") != "unknown"
        and row.get("tracking_risk") == "low"
        and row.get("playback_sync_correct") == "yes"
        and _all_yes(row, (
            "pitcher_selection_correct", "pose_belongs_to_selected_person", "pitcher_track_continuous",
            "shot_boundary_correct", "pitch_coverage_complete",
        ))
    )


def score_pilot_qc(
    annotation_rows: Iterable[Mapping[str, Any]],
    *,
    reproducibility_ratio: float | None,
    pose_accuracy_threshold: float | None = None,
) -> dict[str, Any]:
    """Score evidence against the published project rubric and report held-out CI.

    Missing review evidence counts as zero points in the process score. Held-out
    unresolved rows block the 90% claim instead of being silently excluded.
    """
    rows = [dict(row) for row in annotation_rows]
    denominator = len(rows)
    if pose_accuracy_threshold is not None and not 0 < float(pose_accuracy_threshold) <= 1:
        raise ValueError("pose_accuracy_threshold must be in (0, 1].")
    pose_accuracy_threshold = float(pose_accuracy_threshold) if pose_accuracy_threshold is not None else None
    checks = {
        "source_timing_and_rendering": lambda row: bool(row.get("source_pts_verified"))
        and row.get("playback_sync_correct") == _YES,
        "pitcher_identity_and_continuity": lambda row: _all_yes(row, (
            "pitcher_selection_correct", "pose_belongs_to_selected_person", "pitcher_track_continuous",
        )) and row.get("tracking_risk") == "low",
        "shot_and_pitch_coverage": lambda row: _all_yes(row, ("shot_boundary_correct", "pitch_coverage_complete")),
        "visual_pose_acceptance": lambda row: _pose_acceptance(row, pose_accuracy_threshold),
    }
    domains: dict[str, Any] = {}
    points = 0.0
    for name, predicate in checks.items():
        passed = sum(bool(predicate(row)) for row in rows)
        rate = passed / denominator if denominator else 0.0
        weight = _DOMAIN_WEIGHTS[name]
        earned = weight * rate
        points += earned
        domains[name] = {
            "weight": weight,
            "passed": passed,
            "sample_count": denominator,
            "rate": rate,
            "points": earned,
        }

    if reproducibility_ratio is None or not math.isfinite(float(reproducibility_ratio)):
        reproducibility_rate = 0.0
        reproducibility_evidence_available = False
    else:
        reproducibility_rate = min(1.0, max(0.0, float(reproducibility_ratio)))
        reproducibility_evidence_available = True
    reproducibility_points = _DOMAIN_WEIGHTS["reproducibility_and_preservation"] * reproducibility_rate
    points += reproducibility_points
    domains["reproducibility_and_preservation"] = {
        "weight": _DOMAIN_WEIGHTS["reproducibility_and_preservation"],
        "rate": reproducibility_rate,
        "points": reproducibility_points,
        "evidence_available": reproducibility_evidence_available,
    }

    held_out_rows = [row for row in rows if str(row.get("evaluation_split") or "development") == "held_out"]
    held_out_reviewed = [row for row in held_out_rows if _fully_reviewed(row)]
    held_out_successes = sum(_accepted_clip(row, pose_accuracy_threshold) for row in held_out_reviewed)
    held_out_unresolved = len(held_out_rows) - len(held_out_reviewed)
    lower = calculate_exact_binomial_lower_bound(held_out_successes, len(held_out_reviewed))
    complete_pose_reference_coverage = bool(held_out_rows) and all(
        _has_complete_pose_reference(row) for row in held_out_rows
    )
    if lower is None or pose_accuracy_threshold is None:
        independent_rate = 0.0
    else:
        adjudication_coverage = len(held_out_reviewed) / len(held_out_rows) if held_out_rows else 0.0
        independent_rate = min(1.0, lower / 0.90) * adjudication_coverage
    independent_points = _DOMAIN_WEIGHTS["independent_acceptance"] * independent_rate
    points += independent_points
    domains["independent_acceptance"] = {
        "weight": _DOMAIN_WEIGHTS["independent_acceptance"],
        "points": independent_points,
        "adjudicated_sample_count": len(held_out_reviewed),
        "assigned_sample_count": len(held_out_rows),
        "unresolved_count": held_out_unresolved,
        "rate": independent_rate,
    }
    supports_claim = bool(
        held_out_rows
        and held_out_unresolved == 0
        and pose_accuracy_threshold is not None
        and complete_pose_reference_coverage
        and lower is not None
        and lower >= 0.90
    )
    uncapped_points = points
    if not supports_claim:
        points = min(points, 89.999)
    return {
        "scorecard_version": "mlb_2d_pose_quality_rubric_v1",
        "score_kind": "project_defined_evidence_readiness_not_a_published_pose_benchmark",
        "pose_accuracy_threshold": pose_accuracy_threshold,
        "pose_accuracy_threshold_declared": pose_accuracy_threshold is not None,
        "weighted_score_before_hard_gate": round(uncapped_points, 3),
        "process_score": round(points, 3),
        "score_cap_reason": None if supports_claim else "independent_held_out_pose_accuracy_gate_not_met",
        "domains": domains,
        "reviewed_count": sum(row.get("review_status") == "reviewed" for row in rows),
        "unreviewed_count": sum(row.get("review_status") != "reviewed" for row in rows),
        "sample_count": denominator,
        "held_out": {
            "sample_count": len(held_out_rows),
            "adjudicated_count": len(held_out_reviewed),
            "success_count": held_out_successes,
            "failure_count": len(held_out_reviewed) - held_out_successes,
            "unresolved_count": held_out_unresolved,
            "observed_success_rate": held_out_successes / len(held_out_reviewed) if held_out_reviewed else None,
            "one_sided_95_lower_bound": lower,
            "supports_90_percent_claim": supports_claim,
        },
        "hard_gates": {
            "no_unresolved_held_out_review": held_out_unresolved == 0,
            "held_out_lower_bound_at_least_90_percent": supports_claim,
            "held_out_pose_reference_and_declared_pck_threshold": pose_accuracy_threshold is not None and complete_pose_reference_coverage,
            "score_at_least_90": points >= 90.0,
        },
        "supports_90_plus_readiness_claim": points >= 90.0 and supports_claim,
    }


def evaluate_keypoint_ground_truth(
    raw_payload: Mapping[str, Any],
    ground_truth_frames: Iterable[Mapping[str, Any]],
    *,
    pck_threshold: float = 0.05,
) -> dict[str, Any]:
    """Compare manually clicked visible COCO joints to preserved raw coordinates.

    PCK is normalized by the detected pitcher's box diagonal, explicitly named
    as a project-specific scale because this is not the official COCO OKS area.
    Visibility 0 is excluded; missing predicted coordinates count as PCK misses.
    """
    if not 0 < float(pck_threshold) <= 1:
        raise ValueError("pck_threshold must be in (0, 1].")

    def empty_metrics(error: str | None) -> dict[str, Any]:
        return {
            "labeled_joint_count": 0,
            "matched_prediction_count": 0,
            "missing_prediction_count": 0,
            "mean_error_px": None,
            "median_error_px": None,
            "pck_threshold": float(pck_threshold),
            "pck_scale": "detected_pitcher_box_diagonal_project_specific",
            "pck_normalized_by_predicted_box_diagonal": None,
            "per_joint": [],
            "error": error,
        }

    try:
        frame_indices = np.asarray(raw_payload["frame_indices"])
        keypoints = np.asarray(raw_payload["keypoints_xy"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return empty_metrics("pose_coordinates_unavailable")
    boxes = np.asarray(raw_payload.get("pitcher_boxes_xyxy", []), dtype=np.float64)
    if frame_indices.ndim != 1 or keypoints.ndim != 3 or keypoints.shape[1:] != (17, 2) or keypoints.shape[0] != len(frame_indices):
        return empty_metrics("pose_coordinate_schema_invalid")
    rows_by_frame: dict[int, list[int]] = {}
    for index, value in enumerate(frame_indices):
        rows_by_frame.setdefault(int(value), []).append(index)

    errors: list[float] = []
    pck_success_count = 0
    pck_eligible_count = 0
    per_joint: dict[str, dict[str, Any]] = {}
    missing_prediction_count = 0
    for frame in ground_truth_frames:
        candidates = rows_by_frame.get(int(frame.get("frame_index", -1)), [])
        if len(candidates) != 1:
            continue
        pose_row = candidates[0]
        scale = None
        if boxes.ndim == 2 and boxes.shape[0] == len(frame_indices) and boxes.shape[1] == 4:
            x1, y1, x2, y2 = boxes[pose_row]
            diagonal = math.hypot(float(x2 - x1), float(y2 - y1))
            if math.isfinite(diagonal) and diagonal > 0:
                scale = diagonal
        for joint in frame.get("joints", ()) or ():
            try:
                joint_index = int(joint["joint_index"])
                visibility = int(joint.get("visibility", 2))
            except (KeyError, TypeError, ValueError):
                continue
            if not 0 <= joint_index < 17 or visibility == 0:
                continue
            try:
                target = np.asarray([joint["x"], joint["y"]], dtype=np.float64)
            except (KeyError, TypeError, ValueError):
                continue
            if target.shape != (2,) or not np.isfinite(target).all():
                continue
            key = str(joint_index)
            stats = per_joint.setdefault(key, {"labeled": 0, "pck_correct": 0, "errors_px": [], "pck_eligible": 0})
            stats["labeled"] = int(stats["labeled"]) + 1
            predicted = keypoints[pose_row, joint_index]
            if predicted.shape != (2,) or not np.isfinite(predicted).all():
                missing_prediction_count += 1
                if scale is not None:
                    pck_eligible_count += 1
                    stats["pck_eligible"] = int(stats["pck_eligible"]) + 1
                continue
            error = float(np.linalg.norm(predicted - target))
            errors.append(error)
            if scale is not None:
                pck_eligible_count += 1
                stats["pck_eligible"] = int(stats["pck_eligible"]) + 1
                if error / scale <= pck_threshold:
                    pck_success_count += 1
                    stats["pck_correct"] = int(stats["pck_correct"]) + 1
            stats["errors_px"].append(error)
    for stats in per_joint.values():
        errors_for_joint = stats.pop("errors_px")
        stats["mean_error_px"] = float(np.mean(errors_for_joint)) if errors_for_joint else None
        stats["pck_ratio"] = (
            int(stats["pck_correct"]) / int(stats["pck_eligible"])
            if int(stats["pck_eligible"]) else None
        )
    return {
        "labeled_joint_count": sum(int(item["labeled"]) for item in per_joint.values()),
        "matched_prediction_count": len(errors),
        "missing_prediction_count": missing_prediction_count,
        "mean_error_px": float(np.mean(errors)) if errors else None,
        "median_error_px": float(np.median(errors)) if errors else None,
        "pck_threshold": float(pck_threshold),
        "pck_scale": "detected_pitcher_box_diagonal_project_specific",
        "pck_normalized_by_predicted_box_diagonal": (
            pck_success_count / pck_eligible_count if pck_eligible_count else None
        ),
        "per_joint": [
            {"joint_index": int(index), **stats}
            for index, stats in sorted(per_joint.items(), key=lambda item: int(item[0]))
        ],
        "error": None,
    }


def merge_review_annotations(
    catalog_rows: Iterable[Mapping[str, Any]],
    review_rows: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Merge exported reviews after verifying video/asset/pitch identity."""
    catalog = [dict(row) for row in catalog_rows]
    catalog_by_id = {str(row.get("video_id") or ""): row for row in catalog if row.get("video_id")}
    imports_by_id: dict[str, dict[str, Any]] = {}
    allowed = {
        "evaluation_split": {"development", "held_out"},
        "camera_view": {"center_field", "behind_home_plate", "side", "closeup", "unknown"},
        "playback_sync_correct": {"yes", "no", "unclear"},
        "pitcher_selection_correct": {"yes", "no", "unclear"},
        "pose_belongs_to_selected_person": {"yes", "no", "unclear"},
        "pitcher_track_continuous": {"yes", "no", "unclear"},
        "left_right_joint_mapping_correct": {"yes", "no", "unclear"},
        "shot_boundary_correct": {"yes", "no", "unclear"},
        "pitch_coverage_complete": {"yes", "no", "unclear"},
        "tracking_risk": {"unknown", "low", "medium", "high"},
        "pose_quality": {"unknown", "usable", "review", "unusable"},
        "critical_joint_localization_acceptable": {"yes", "no", "unclear"},
        "qc_status": {"pass", "review", "reject"},
    }
    for source in review_rows:
        item = dict(source)
        video_id = str(item.get("video_id") or "")
        if not video_id or video_id not in catalog_by_id:
            raise ValueError(f"Review refers to unknown catalog video identity: {video_id or '<missing>'}.")
        base = catalog_by_id[video_id]
        for key in ("video_asset_id", "pitch_uid"):
            if item.get(key) is not None and base.get(key) is not None and str(item[key]) != str(base[key]):
                raise ValueError(f"Review identity mismatch for video {video_id}: {key}.")
        for key, choices in allowed.items():
            value = item.get(key)
            if value is not None and str(value) not in choices:
                raise ValueError(f"Invalid {key}={value!r} for video {video_id}.")
        if "keypoint_ground_truth" in item:
            item["keypoint_ground_truth"] = _validate_keypoint_ground_truth(video_id, item["keypoint_ground_truth"])
        if item.get("reviewer") is not None and not str(item["reviewer"]).strip():
            item["reviewer"] = None
        if video_id in imports_by_id and imports_by_id[video_id] != item:
            raise ValueError(f"Conflicting duplicate review exports for video {video_id}.")
        imports_by_id[video_id] = item

    merged = []
    for row in catalog:
        video_id = str(row.get("video_id") or "")
        review = imports_by_id.get(video_id)
        if review is not None:
            for field in MANUAL_FIELDS:
                if field in review:
                    row[field] = review[field]
            required = (
                "reviewer", "review_timestamp_utc", "camera_view", "playback_sync_correct", "pitcher_selection_correct",
                "pose_belongs_to_selected_person", "pitcher_track_continuous",
                "left_right_joint_mapping_correct", "shot_boundary_correct", "pitch_coverage_complete",
                "tracking_risk", "pose_quality", "critical_joint_localization_acceptable", "qc_status",
            )
            timestamp = str(review.get("review_timestamp_utc") or "")
            try:
                timestamp_valid = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).tzinfo is not None
            except ValueError:
                timestamp_valid = False
            reviewed = bool(str(row.get("reviewer") or "").strip()) and timestamp_valid and all(row.get(key) not in {None, ""} for key in required[2:])
            row["review_status"] = "reviewed" if reviewed else "unreviewed"
            row["review_timestamp_utc"] = review.get("review_timestamp_utc")
        merged.append(row)
    return merged
