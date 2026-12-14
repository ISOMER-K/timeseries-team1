from pathlib import Path

import numpy as np
import pytest

from timeseriesdataset.v2.pose_qc import compute_pose_qc
from timeseriesdataset.v2.views import export_pre_release_features


def test_quality_decision_uses_hand_and_contiguous_valid_frames_without_mutation():
    points = np.ones((6, 17, 2))
    scores = np.ones((6, 17))
    scores[[1, 3, 5], 9] = 0
    before_points, before_scores = points.copy(), scores.copy()
    left = compute_pose_qc(points, scores, throwing_hand='L', camera_view='center_field', tracking_id_switch_risk='low')
    right = compute_pose_qc(points, scores, throwing_hand='R', camera_view='center_field', tracking_id_switch_risk='low')
    assert left['pose_quality_status'] == 'measured'
    assert left['qc_decision'] != 'pass'
    assert left['throwing_arm_contiguous_valid_ratio'] == pytest.approx(1 / 6)
    assert right['qc_decision'] == 'pass'
    np.testing.assert_array_equal(points, before_points)
    np.testing.assert_array_equal(scores, before_scores)


def test_zero_scores_reject_and_unknown_hand_reviews():
    points = np.ones((4, 17, 2))
    empty = compute_pose_qc(points, np.zeros((4, 17)), throwing_hand='R', confidence_threshold=0, camera_view='center_field')
    assert empty['qc_decision'] == 'reject'
    unknown = compute_pose_qc(points, np.ones((4, 17)), throwing_hand=None, camera_view='center_field')
    assert unknown['qc_decision'] == 'review'


def _pose_record(tmp_path: Path):
    source = tmp_path / 'source.npz'
    selected = tmp_path / 'selected.npz'
    np.savez(source, frame_indices=[4, 5, 6], pts=[10, 20, 30], timestamps_sec=[0.1, 0.2, 0.3], time_base_num=1, time_base_den=100, keypoints_xy=np.ones((3, 17, 2)), keypoint_scores=np.ones((3, 17)))
    np.savez(selected, frame_indices=[4, 5], pts=[10, 20], timestamps_sec=[0.1, 0.2], keypoints_xy=np.ones((2, 17, 2)), keypoint_scores=np.ones((2, 17)))
    return {
        'video_asset_id': 'video-1',
        'pre_release_pose_uri': str(selected),
        'pre_release_pose_evidence': {
            'source_path': str(source),
            'source_video_asset_id': 'video-1',
            'release_event': {'frame_index': 6, 'timestamp_sec': 0.3, 'manual_review_status': 'verified', 'source_video_asset_id': 'video-1'},
        },
    }


def test_pre_release_pose_requires_source_timing_and_verified_release(tmp_path):
    record = _pose_record(tmp_path)
    assert export_pre_release_features(record)['pre_release_pose_uri'] == record['pre_release_pose_uri']
    record['pre_release_pose_evidence']['release_event']['manual_review_status'] = 'unknown'
    with pytest.raises(ValueError):
        export_pre_release_features(record)


def test_pose_rejects_release_and_forged_timestamps(tmp_path):
    record = _pose_record(tmp_path)
    selected = record['pre_release_pose_uri']
    np.savez(selected, frame_indices=[4, 6], pts=[10, 30], timestamps_sec=[0.1, 0.3])
    with pytest.raises(ValueError):
        export_pre_release_features(record)
    np.savez(selected, frame_indices=[4, 6], pts=[10, 30], timestamps_sec=[0.1, 0.2])
    with pytest.raises(ValueError):
        export_pre_release_features(record)


def test_unknown_release_and_post_release_fields_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        export_pre_release_features({'pre_release_pose_uri': 'raw/keypoints/video-1.npz'})
    for field in ('vx0_ft_s', 'release_extension_ft', 'plate_x_mlb_feed_raw', 'post_release_pose_uri'):
        with pytest.raises(ValueError):
            export_pre_release_features({field: 1}, allowed_fields=[field])


def test_contiguous_ratio_respects_frame_mask_and_scene_cuts():
    points = np.ones((6, 17, 2))
    scores = np.ones((6, 17))
    report = compute_pose_qc(points, scores, throwing_hand='R', camera_view='center_field',
                             tracking_id_switch_risk='low', frame_valid_mask=[True, True, False, True, True, True],
                             scene_cut_flags=[False, False, False, False, True, False])
    assert report['throwing_arm_usable_valid_ratio'] == pytest.approx(5 / 6)
    assert report['throwing_arm_contiguous_valid_ratio'] == pytest.approx(2 / 6)
    assert report['qc_decision'] == 'review'


def test_selected_pose_values_must_be_the_original_frames(tmp_path):
    record = _pose_record(tmp_path)
    points = np.ones((2, 17, 2))
    points[1, 10, 0] = 99
    np.savez(record['pre_release_pose_uri'], frame_indices=[4, 5], pts=[10, 20],
             timestamps_sec=[0.1, 0.2], keypoints_xy=points, keypoint_scores=np.ones((2, 17)))
    with pytest.raises(ValueError, match='keypoints_xy'):
        export_pre_release_features(record)


def test_at_release_allows_only_the_verified_release_frame_or_earlier(tmp_path):
    record = _pose_record(tmp_path)
    record['at_release_pose_uri'] = record.pop('pre_release_pose_uri')
    record['at_release_pose_evidence'] = record.pop('pre_release_pose_evidence')
    np.savez(record['at_release_pose_uri'], frame_indices=[5, 6], pts=[20, 30],
             timestamps_sec=[0.2, 0.3], keypoints_xy=np.ones((2, 17, 2)), keypoint_scores=np.ones((2, 17)))
    assert export_pre_release_features(record, stage='at_release')['at_release_pose_uri']
    record['at_release_pose_evidence']['release_event']['timestamp_sec'] = 0.4
    with pytest.raises(ValueError):
        export_pre_release_features(record, stage='at_release')


def test_qc_config_version_reasons_and_measured_status():
    from timeseriesdataset.v2.pose_qc import PoseQCConfig
    points = np.ones((6, 17, 2))
    scores = np.ones((6, 17))
    scores[[1, 3, 5], 9] = 0
    report = compute_pose_qc(points, scores, throwing_hand='L', camera_view='center_field',
                             tracking_id_switch_risk='low',
                             config=PoseQCConfig(version='research-v2', min_throwing_arm_ratio=0.5,
                                                 min_contiguous_ratio=1 / 6))
    assert report['measurement_status'] == 'measured'
    assert report['qc_config_version'] == 'research-v2'
    assert report['qc_thresholds']['min_throwing_arm_ratio'] == 0.5
    assert report['qc_decision'] == 'pass'
    assert report['qc_reasons'] == []
    default = compute_pose_qc(points, scores, throwing_hand='L', camera_view='unknown',
                              tracking_id_switch_risk='unknown', scene_cut_flags=[False, True, False, False, False, False])
    assert {'low_throwing_arm_valid_ratio', 'low_contiguous_valid_ratio', 'camera_view_unknown',
            'tracking_id_switch_risk_unknown', 'scene_cut_detected'} <= set(default['qc_reasons'])


def test_qc_out_of_bounds_uses_image_dimensions_and_confident_joints():
    points = np.ones((3, 17, 2))
    scores = np.ones((3, 17))
    points[0, 10] = [100, 5]
    scores[1, 10] = 0
    points[1, 10] = [-1, 5]
    report = compute_pose_qc(points, scores, throwing_hand='R', camera_view='center_field',
                             tracking_id_switch_risk='low', image_width=100, image_height=50)
    assert report['out_of_bounds_joint_ratio'] == pytest.approx(1 / 50)
    assert report['out_of_bounds_joint_flag'] is True
    assert 'out_of_bounds_keypoints' in report['qc_reasons']
    assert report['qc_decision'] == 'review'
    with pytest.raises(ValueError):
        compute_pose_qc(points, scores, throwing_hand='R', image_width=100)


def _synthetic_coco_pose(frame_count):
    pose = np.tile(np.asarray([
        [50, 10], [46, 9], [54, 9], [43, 12], [57, 12],
        [40, 30], [60, 30], [35, 45], [65, 45], [30, 60], [70, 60],
        [43, 60], [57, 60], [42, 80], [58, 80], [40, 100], [60, 100],
    ], dtype=float), (frame_count, 1, 1))
    return pose


def test_pose_jump_and_bone_change_are_review_evidence_not_automatic_reject():
    points = _synthetic_coco_pose(12)
    points[6, 9, 0] += 100
    scores = np.ones((12, 17))
    timestamps = np.arange(12, dtype=float) / 30
    report = compute_pose_qc(
        points, scores, throwing_hand='R', camera_view='center_field',
        tracking_id_switch_risk='low', timestamps_sec=timestamps,
    )
    assert report['joint_motion_outlier_count'] >= 2
    assert {6, 7} <= set(report['joint_motion_outlier_frames'])
    assert report['bone_length_anomaly_count'] >= 1
    assert 'joint_motion_outlier_requires_review' in report['qc_reasons']
    assert 'joint_geometry_instability_requires_review' in report['qc_reasons']
    assert report['qc_decision'] == 'review'


def test_fast_smooth_motion_is_not_flagged_as_pose_failure():
    points = _synthetic_coco_pose(12)
    points[:, :, 0] += np.arange(12, dtype=float)[:, None] * 10
    report = compute_pose_qc(
        points, np.ones((12, 17)), throwing_hand='R', camera_view='center_field',
        tracking_id_switch_risk='low', timestamps_sec=np.arange(12, dtype=float) / 30,
    )
    assert report['joint_motion_outlier_count'] == 0
    assert report['bone_length_anomaly_count'] == 0
    assert report['qc_decision'] == 'pass'


def test_temporally_invalid_frames_do_not_contribute_to_motion_or_geometry_qc():
    points = _synthetic_coco_pose(8)
    points[4, 9, 0] += 200
    scores = np.ones((8, 17))
    frame_valid = np.ones(8, dtype=bool)
    frame_valid[4] = False
    report = compute_pose_qc(
        points, scores, throwing_hand='R', camera_view='center_field',
        tracking_id_switch_risk='low', timestamps_sec=np.arange(8, dtype=float) / 30,
        frame_valid_mask=frame_valid,
    )
    assert report['joint_motion_outlier_count'] == 0
    assert report['bone_length_anomaly_count'] == 0
