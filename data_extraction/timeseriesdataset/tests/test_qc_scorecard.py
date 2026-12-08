import numpy as np
import pytest

from timeseriesdataset.pilot_validation import nearest_pose_frame_index
from timeseriesdataset.pilot_validation import write_parquet
from timeseriesdataset.qc_scorecard import (
    calculate_exact_binomial_lower_bound,
    evaluate_keypoint_ground_truth,
    merge_review_annotations,
    score_pilot_qc,
)


def _passing_review(video_id: str, split: str = "held_out") -> dict:
    return {
        "video_id": video_id,
        "video_asset_id": f"asset-{video_id}",
        "pitch_uid": f"pitch-{video_id}",
        "evaluation_split": split,
        "review_status": "reviewed",
        "reviewer": "reviewer-1",
        "review_timestamp_utc": "2026-10-31T10:00:00Z",
        "camera_view": "center_field",
        "source_pts_verified": True,
        "playback_sync_correct": "yes",
        "pitcher_selection_correct": "yes",
        "pose_belongs_to_selected_person": "yes",
        "pitcher_track_continuous": "yes",
        "shot_boundary_correct": "yes",
        "pitch_coverage_complete": "yes",
        "left_right_joint_mapping_correct": "yes",
        "tracking_risk": "low",
        "critical_joint_localization_acceptable": "yes",
        "pose_quality": "usable",
        "qc_status": "pass",
        "keypoint_ground_truth": [
            {"frame_index": frame, "sample_phase": phase, "joints": [{"joint_index": joint, "visibility": 2, "x": 1.0, "y": 1.0} for joint in range(17)]}
            for frame, phase in ((10, "pre_release"), (20, "release_vicinity"), (30, "follow_through"))
        ],
        "keypoint_accuracy_metrics": {
            "labeled_joint_count": 51,
            "pck_normalized_by_predicted_box_diagonal": 0.99,
        },
    }


def test_zero_failure_exact_one_sided_95_percent_bound_requires_29_clips_for_90_percent():
    assert calculate_exact_binomial_lower_bound(20, 20) == pytest.approx(0.8609, abs=1e-4)
    assert calculate_exact_binomial_lower_bound(29, 29) == pytest.approx(0.9019, abs=1e-4)
    assert calculate_exact_binomial_lower_bound(0, 0) is None


def test_scorecard_requires_complete_independent_reviews_and_reports_point_domains():
    reviews = [_passing_review(f"v{i}") for i in range(30)]
    result = score_pilot_qc(reviews, reproducibility_ratio=1.0, pose_accuracy_threshold=0.95)

    assert result["process_score"] == pytest.approx(100.0)
    assert result["held_out"]["sample_count"] == 30
    assert result["held_out"]["success_count"] == 30
    assert result["held_out"]["one_sided_95_lower_bound"] > 0.90
    assert result["held_out"]["supports_90_percent_claim"] is True

    reviews[0]["playback_sync_correct"] = "no"
    failed = score_pilot_qc(reviews, reproducibility_ratio=1.0, pose_accuracy_threshold=0.95)
    assert failed["process_score"] < 100
    assert failed["held_out"]["success_count"] == 29
    assert failed["held_out"]["adjudicated_count"] == 30
    assert failed["held_out"]["failure_count"] == 1
    assert failed["held_out"]["supports_90_percent_claim"] is False

    reviews[0]["playback_sync_correct"] = "yes"
    reviews[0]["keypoint_ground_truth"][0]["sample_phase"] = "follow_through"
    missing_phase = score_pilot_qc(reviews, reproducibility_ratio=1.0, pose_accuracy_threshold=0.95)
    assert missing_phase["held_out"]["success_count"] == 29


def test_unreviewed_development_rows_cannot_create_a_quality_score_or_heldout_claim():
    rows = [{"video_id": f"v{i}", "review_status": "unreviewed", "qc_status": "review"} for i in range(20)]

    result = score_pilot_qc(rows, reproducibility_ratio=None)

    assert result["process_score"] == 0
    assert result["held_out"]["sample_count"] == 0
    assert result["held_out"]["supports_90_percent_claim"] is False
    assert result["unreviewed_count"] == 20


def test_process_score_is_capped_below_ninety_when_independent_hard_gate_fails():
    result = score_pilot_qc(
        [_passing_review("single")],
        reproducibility_ratio=1.0,
        pose_accuracy_threshold=0.95,
    )

    assert result["weighted_score_before_hard_gate"] > 90
    assert result["process_score"] == pytest.approx(89.999)
    assert result["supports_90_plus_readiness_claim"] is False


def test_review_import_preserves_manual_labels_only_for_exact_catalog_identity():
    base = [{"video_id": "play-1", "video_asset_id": "asset-play-1", "pitch_uid": "pitch-play-1", "raw_frame_count": 900}]
    annotation = {**_passing_review("play-1"), "review_notes": "confirmed"}

    merged = merge_review_annotations(base, [annotation])

    assert merged[0]["raw_frame_count"] == 900
    assert merged[0]["review_status"] == "reviewed"
    assert merged[0]["review_notes"] == "confirmed"

    bad = {**annotation, "pitch_uid": "other-pitch"}
    with pytest.raises(ValueError, match="identity"):
        merge_review_annotations(base, [bad])

    invalid_joint = {
        **annotation,
        "keypoint_ground_truth": [{"frame_index": 0, "sample_phase": "pre_release", "joints": [
            {"joint_index": 17, "visibility": 2, "x": 1, "y": 1},
        ]}],
    }
    with pytest.raises(ValueError, match="joint_index"):
        merge_review_annotations(base, [invalid_joint])


def test_keypoint_ground_truth_evaluates_manual_coordinates_without_mutating_raw_pose():
    xy = np.zeros((2, 17, 2), dtype=np.float32)
    xy[1, 5] = (10, 20)
    xy[1, 7] = (45, 20)
    raw = {
        "frame_indices": np.asarray([20, 21]),
        "keypoints_xy": xy.copy(),
        "keypoint_scores": np.ones((2, 17), dtype=np.float32),
        "pitcher_boxes_xyxy": np.asarray([[0, 0, 100, 100], [0, 0, 100, 100]], dtype=np.float32),
    }
    before = raw["keypoints_xy"].copy()
    annotations = [{
        "frame_index": 21,
        "joints": [
            {"joint_index": 5, "x": 13, "y": 20, "visibility": 2},
            {"joint_index": 7, "x": 65, "y": 20, "visibility": 2},
            {"joint_index": 9, "visibility": 0},
        ],
    }]

    result = evaluate_keypoint_ground_truth(raw, annotations, pck_threshold=0.05)

    assert result["labeled_joint_count"] == 2
    assert result["pck_normalized_by_predicted_box_diagonal"] == pytest.approx(0.5)
    assert result["mean_error_px"] == pytest.approx(11.5)
    assert next(row for row in result["per_joint"] if row["joint_index"] == 5)["mean_error_px"] == pytest.approx(3)
    assert np.array_equal(raw["keypoints_xy"], before)


def test_nearest_pose_frame_rejects_unrepresented_time_and_accepts_exact_vfr_pts():
    assert nearest_pose_frame_index([4.0, 4.033, 4.066], [100, 101, 102], 4.0332, nominal_fps=30) == 1
    assert nearest_pose_frame_index([4.0, 4.033, 4.100], [100, 101, 103], 4.0665, nominal_fps=30) is None
    assert nearest_pose_frame_index([7.0, 7.051, 7.129], [10, 11, 12], 7.051, nominal_fps=30) == 1


def test_exact_lower_bound_handles_single_success_and_rejects_invalid_counts():
    assert 0 < calculate_exact_binomial_lower_bound(1, 1) < 1
    assert calculate_exact_binomial_lower_bound(8, 10) < 0.8
    with pytest.raises(ValueError, match="successes"):
        calculate_exact_binomial_lower_bound(-1, 10)


def test_keypoint_metric_parquet_schema_is_stable_for_empty_and_labeled_rows(tmp_path):
    raw = {
        "frame_indices": np.asarray([1]),
        "keypoints_xy": np.zeros((1, 17, 2), dtype=np.float32),
        "keypoint_scores": np.ones((1, 17), dtype=np.float32),
        "pitcher_boxes_xyxy": np.asarray([[0, 0, 100, 100]], dtype=np.float32),
    }
    populated = evaluate_keypoint_ground_truth(raw, [{
        "frame_index": 1,
        "joints": [{"joint_index": 5, "x": 1, "y": 1, "visibility": 2}],
    }])
    empty = evaluate_keypoint_ground_truth({}, [])
    path = tmp_path / "scorecard.parquet"

    write_parquet(path, [
        {"video_id": "empty", "keypoint_accuracy_metrics": empty},
        {"video_id": "labeled", "keypoint_accuracy_metrics": populated},
    ])

    import pyarrow.parquet as pq
    rows = pq.read_table(path).to_pylist()
    assert [row["video_id"] for row in rows] == ["empty", "labeled"]
    assert rows[1]["keypoint_accuracy_metrics"]["labeled_joint_count"] == 1

