import numpy as np

from timeseriesdataset.analysis_validity import derive_analysis_masks, derive_robust_pose_qc


def _pose(frame_count=8):
    points = np.full((frame_count, 17, 2), [50.0, 50.0], dtype=np.float32)
    scores = np.full((frame_count, 17), 0.9, dtype=np.float32)
    return points, scores


def _annotation(**overrides):
    result = {
        "scene_verified": "pass",
        "pitcher_verified": "pass",
        "handedness_verified": "pass",
        "camera_view_verified": "pass",
        "motion_segment_verified": "pass",
        "release_verified": "review",
        "accepted_intervals": [{"start_frame": 25, "end_frame": 30, "reviewer": "reviewer-1", "reason": "pitch motion"}],
        "excluded_intervals": [{"start_frame": 25, "end_frame": 26, "reason": "studio_scene"}],
        "release_event": None,
        "throwing_hand": "L",
    }
    result.update(overrides)
    return result


def test_analysis_masks_keep_raw_coordinates_out_of_scope_and_split_time_gaps_and_cuts():
    frames = np.arange(24, 32, dtype=np.int64)
    times = np.asarray([0.0, 1.0, 2.0, 3.0, 7.0, 8.0, 9.0, 10.0])
    points, scores = _pose(len(frames))
    points[4, 9] = [100.0, 50.0]  # right edge is outside a 100-pixel image
    scene_cuts = np.asarray([False, False, False, False, False, True, False, False])

    result = derive_analysis_masks(
        frame_indices=frames,
        timestamps_sec=times,
        keypoints_xy=points,
        keypoint_scores=scores,
        pose_valid_mask=np.ones(len(frames), dtype=bool),
        detector_missed=np.zeros(len(frames), dtype=bool),
        scene_cut_flags=scene_cuts,
        image_width=100,
        image_height=100,
        throwing_hand="L",
        annotation=_annotation(),
    )

    np.testing.assert_array_equal(result["candidate_frame_mask"], [False, False, False, True, True, True, True, False])
    np.testing.assert_array_equal(result["analysis_frame_mask"], [False, False, False, True, True, True, True, False])
    assert result["joint_valid_mask"][4, 9] is np.False_
    assert result["joint_valid_mask"][4, 10] is np.True_
    assert result["throwing_arm_triplet_valid_ratio"] == 0.75
    assert result["throwing_wrist_valid_ratio"] == 0.75
    assert result["time_gap_before_mask"][4]
    assert result["scene_cut_before_mask"][5]
    assert [segment["start_frame"] for segment in result["analysis_segments"]] == [27, 28, 29]
    assert [segment["end_frame"] for segment in result["analysis_segments"]] == [27, 28, 30]
    assert np.isnan(result["analysis_keypoints_xy"][0]).all()
    assert np.isnan(result["analysis_keypoints_xy"][4, 9]).all()
    assert np.isfinite(points).all()  # derived masking never mutates raw coordinates


def test_unreviewed_scene_or_pitcher_never_yields_confirmed_analysis_frames():
    points, scores = _pose()
    annotation = _annotation(
        scene_verified="review", pitcher_verified="review",
        accepted_intervals=[{"start_frame": 1, "end_frame": 6, "reviewer": "reviewer-1", "reason": "candidate"}],
        excluded_intervals=[],
    )

    result = derive_analysis_masks(
        frame_indices=np.arange(8),
        timestamps_sec=np.arange(8, dtype=np.float64) / 30,
        keypoints_xy=points,
        keypoint_scores=scores,
        pose_valid_mask=np.ones(8, dtype=bool),
        detector_missed=np.zeros(8, dtype=bool),
        scene_cut_flags=np.zeros(8, dtype=bool),
        image_width=100,
        image_height=100,
        throwing_hand="R",
        annotation=annotation,
    )

    assert result["candidate_frame_mask"].any()
    assert not result["analysis_frame_mask"].any()
    assert result["analysis_segments"] == []
    assert result["within_clip_status"] == "review"


def test_farmer_exclusion_uses_inclusive_source_frame_numbers_only():
    frames = np.arange(25, 385, dtype=np.int64)
    points, scores = _pose(len(frames))
    annotation = _annotation(
        accepted_intervals=[],
        excluded_intervals=[{"start_frame": 25, "end_frame": 168, "reason": "confirmed_studio_scene"}],
        scene_verified="review",
        pitcher_verified="review",
        motion_segment_verified="review",
    )

    result = derive_analysis_masks(
        frame_indices=frames,
        timestamps_sec=np.arange(len(frames), dtype=np.float64) / 30,
        keypoints_xy=points,
        keypoint_scores=scores,
        pose_valid_mask=np.ones(len(frames), dtype=bool),
        detector_missed=np.zeros(len(frames), dtype=bool),
        scene_cut_flags=np.zeros(len(frames), dtype=bool),
        image_width=100,
        image_height=100,
        throwing_hand="R",
        annotation=annotation,
    )

    assert int(result["candidate_frame_mask"].sum()) == 216
    assert not result["candidate_frame_mask"][0]
    assert not result["candidate_frame_mask"][143]
    assert result["candidate_frame_mask"][144]
    assert not result["analysis_frame_mask"].any()


def test_release_event_must_match_an_included_source_frame_and_time():
    points, scores = _pose()
    annotation = _annotation(
        release_verified="pass",
        release_event={"frame_index": 31, "timestamp_sec": 99.0},
    )

    result = derive_analysis_masks(
        frame_indices=np.arange(24, 32),
        timestamps_sec=np.arange(8, dtype=np.float64) / 30,
        keypoints_xy=points,
        keypoint_scores=scores,
        pose_valid_mask=np.ones(8, dtype=bool),
        detector_missed=np.zeros(8, dtype=bool),
        scene_cut_flags=np.zeros(8, dtype=bool),
        image_width=100,
        image_height=100,
        throwing_hand="L",
        annotation=annotation,
    )

    assert result["release_verified"] == "review"
    assert "release_timestamp_mismatch" in result["review_reasons"]
    assert not result["pre_release_frame_mask"].any()


def test_pre_release_mask_excludes_the_verified_release_frame_itself():
    points, scores = _pose()
    release_pos = 5
    frames = np.arange(8, dtype=np.int64)
    times = frames.astype(np.float64) / 30
    annotation = _annotation(
        accepted_intervals=[{"start_frame": 0, "end_frame": 6, "reviewer": "reviewer-1", "reason": "pitch"}],
        excluded_intervals=[],
        release_verified="pass",
        release_event={"frame_index": int(frames[release_pos]), "pts": int(frames[release_pos]), "timestamp_sec": float(times[release_pos])},
    )

    result = derive_analysis_masks(
        frame_indices=frames,
        timestamps_sec=times,
        keypoints_xy=points,
        keypoint_scores=scores,
        pose_valid_mask=np.ones(8, dtype=bool),
        detector_missed=np.zeros(8, dtype=bool),
        scene_cut_flags=np.zeros(8, dtype=bool),
        image_width=100,
        image_height=100,
        throwing_hand="R",
        annotation=annotation,
    )

    assert result["release_verified"] == "pass"
    np.testing.assert_array_equal(result["pre_release_frame_mask"], [True, True, True, True, True, False, False, False])


def test_throwing_wrist_metrics_follow_anatomical_hand_not_legacy_right_wrist_value():
    points, scores = _pose()
    scores[:, 9] = 0.1
    annotation = _annotation(
        accepted_intervals=[{"start_frame": 0, "end_frame": 7, "reviewer": "reviewer-1", "reason": "pitch"}],
        excluded_intervals=[],
        legacy_throwing_arm_confident_ratio=1.0,
    )
    args = dict(
        frame_indices=np.arange(8), timestamps_sec=np.arange(8, dtype=np.float64),
        keypoints_xy=points, keypoint_scores=scores, pose_valid_mask=np.ones(8, dtype=bool),
        detector_missed=np.zeros(8, dtype=bool), scene_cut_flags=np.zeros(8, dtype=bool),
        image_width=100, image_height=100, annotation=annotation,
    )

    left = derive_analysis_masks(**args, throwing_hand="L")
    right = derive_analysis_masks(**args, throwing_hand="R")

    assert left["throwing_wrist_valid_ratio"] == 0.0
    assert left["legacy_throwing_arm_confident_ratio"] == 1.0
    assert right["throwing_wrist_valid_ratio"] == 1.0


def test_robust_qc_flags_correlated_wrist_spike_without_changing_raw_pose():
    frame_count = 31
    times = np.arange(frame_count, dtype=np.float64) / 30.0
    points, scores = _pose(frame_count)
    # Smooth movement with a one-frame detection jump and immediate return.
    points[:, 9, 0] = 50.0 + 4.0 * np.sin(times * 2.0)
    points[15, 9, 0] += 30.0
    raw_copy = points.copy()
    boxes = np.tile(np.asarray([40.0, 5.0, 60.0, 95.0]), (frame_count, 1))
    joint_valid = np.ones((frame_count, 17), dtype=bool)

    result = derive_robust_pose_qc(
        frame_indices=np.arange(frame_count), timestamps_sec=times,
        keypoints_xy=points, keypoint_scores=scores, joint_valid_mask=joint_valid,
        boxes_xyxy=boxes, scene_cut_flags=np.zeros(frame_count, dtype=bool),
        image_width=100, image_height=100,
    )

    assert result["motion_outlier_mask"][15, 9]
    assert result["limb_outlier_mask"][15].any()
    assert result["corroborated_joint_outlier_mask"][15, 9]
    assert not result["robust_joint_mask"][15, 9]
    assert np.array_equal(points, raw_copy)
    assert not result["imputed_mask"].any()


def test_robust_qc_uses_timestamp_velocity_and_splits_bbox_track_breaks():
    outputs = []
    for fps, frame_count in ((30, 31), (60, 61)):
        times = np.arange(frame_count, dtype=np.float64) / fps
        points, scores = _pose(frame_count)
        points[:, 9, 0] = 30.0 + 10.0 * times
        boxes = np.tile(np.asarray([40.0, 5.0, 60.0, 95.0]), (frame_count, 1))
        if fps == 30:
                boxes[20:, [0, 2]] += 60.0
        result = derive_robust_pose_qc(
            frame_indices=np.arange(frame_count), timestamps_sec=times,
            keypoints_xy=points, keypoint_scores=scores,
            joint_valid_mask=np.ones((frame_count, 17), dtype=bool),
            boxes_xyxy=boxes, scene_cut_flags=np.zeros(frame_count, dtype=bool),
            image_width=100, image_height=100,
        )
        outputs.append(result)

    # Both clips encode the same physical 10 px/s wrist trajectory.
    np.testing.assert_allclose(
        np.nanmedian(outputs[0]["velocity_norm"][:, 9]),
        np.nanmedian(outputs[1]["velocity_norm"][:, 9]),
        rtol=0.02,
    )
    assert outputs[0]["track_break_mask"][20]
    assert outputs[0]["segment_break_before_mask"][20]
    assert not outputs[1]["track_break_mask"].any()


def test_robust_qc_confidence_tiers_are_operational_and_missing_boxes_stay_unknown():
    points, scores = _pose(12)
    scores[:, 9] = 0.4
    scores[:, 10] = 0.7
    result = derive_robust_pose_qc(
        frame_indices=np.arange(12), timestamps_sec=np.arange(12, dtype=np.float64) / 30,
        keypoints_xy=points, keypoint_scores=scores,
        joint_valid_mask=np.ones((12, 17), dtype=bool), boxes_xyxy=None,
        scene_cut_flags=np.zeros(12, dtype=bool), image_width=100, image_height=100,
    )

    assert result["weak_joint_mask"][:, 9].all()
    assert result["strong_joint_mask"][:, 10].all()
    assert result["bbox_continuity_status"] == "not_available"
    assert not result["track_break_mask"].any()


def test_analysis_result_exposes_motion_sample_count_for_report_builder():
    points, scores = _pose(12)
    result = derive_analysis_masks(
        frame_indices=np.arange(12), timestamps_sec=np.arange(12, dtype=np.float64) / 30,
        keypoints_xy=points, keypoint_scores=scores, pose_valid_mask=np.ones(12, dtype=bool),
        detector_missed=np.zeros(12, dtype=bool), scene_cut_flags=np.zeros(12, dtype=bool),
        image_width=100, image_height=100, throwing_hand="R",
        annotation=_annotation(
            accepted_intervals=[{"start_frame": 0, "end_frame": 11, "reviewer": "reviewer-1", "reason": "pitch"}],
            excluded_intervals=[],
        ),
        boxes_xyxy=np.tile(np.asarray([40.0, 5.0, 60.0, 95.0]), (12, 1)),
    )

    assert result["motion_score_sample_count"] > 0
    assert result["robust_qc_status"] in {"pass", "review", "not_applicable"}
