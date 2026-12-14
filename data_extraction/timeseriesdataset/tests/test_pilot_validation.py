from __future__ import annotations

import json

import numpy as np
import pytest

from timeseriesdataset.pilot_validation import (
    build_annotation_rows,
    compare_pose_payloads,
    render_qc_viewer,
    select_pilot_videos,
    source_time_origin_from_detection_payload,
)


def _catalog_rows(count=36):
    pitches = []
    assets = []
    hands = ("R", "L")
    types = ("FF", "SL", "CH")
    for index in range(count):
        pitch_uid = f"pitch-{index:03d}"
        pitches.append({
            "pitch_uid": pitch_uid,
            "pitcher_mlbam_id": str(500 + index),
            "p_throws": hands[index % 2],
            "pitch_type_normalized": types[index % 3],
            "season": str(2016 + index % 8),
            "game_pk": str(1000 + index),
            "game_date": f"201{6 + index % 8}-04-01",
        })
        assets.append({
            "video_asset_id": f"video-{index:03d}",
            "pitch_uid": pitch_uid,
            "source_url": f"https://baseballsavant.mlb.com/sporty-videos?playId={index:03d}",
            "camera_view": "unknown",
        })
    return pitches, assets


def test_select_pilot_is_deterministic_balanced_and_never_exceeds_twenty():
    pitches, assets = _catalog_rows()
    first = select_pilot_videos(pitches, assets, limit=20, seed=42)
    second = select_pilot_videos(pitches, assets, limit=20, seed=42)

    assert [row["video_asset_id"] for row in first] == [row["video_asset_id"] for row in second]
    assert len(first) == len({row["video_asset_id"] for row in first}) == 20
    assert len({row["pitcher_mlbam_id"] for row in first}) == 20
    assert sum(row["p_throws"] == "R" for row in first) == 10
    assert sum(row["p_throws"] == "L" for row in first) == 10
    assert {row["pitch_family"] for row in first} == {"fastball", "breaking", "offspeed"}


def test_select_pilot_rejects_more_than_twenty_and_skips_invalid_sources():
    pitches, assets = _catalog_rows()
    with pytest.raises(ValueError, match="20"):
        select_pilot_videos(pitches, assets, limit=21)

    assets[0]["source_url"] = ""
    selected = select_pilot_videos(pitches, assets, limit=20)
    assert all(row["source_url"] for row in selected)
    assert len(selected) == 20


def test_unknown_pitch_type_does_not_displace_available_known_strata():
    pitches, assets = _catalog_rows()
    pitches[0]["pitch_type_normalized"] = None
    selected = select_pilot_videos(pitches, assets, limit=20, seed=42)
    assert len(selected) == 20
    assert all(row["pitch_family"] != "unknown" for row in selected)


def test_annotation_stays_unreviewed_and_manual_identity_fields_are_unknown():
    pitches, assets = _catalog_rows(1)
    row = {**pitches[0], **assets[0], "video_id": "play-001"}
    raw = {
        "keypoints_xy": np.zeros((3, 17, 2), dtype=np.float32),
        "keypoint_scores": np.ones((3, 17), dtype=np.float32),
        "pose_valid_mask": np.ones((3, 17), dtype=bool),
        "keypoint_confidence_threshold": np.asarray(0.3),
        "resolution": np.asarray([1280, 720]),
        "pose_quality_status": np.asarray("measured"),
        "segment_review_required": np.asarray(False),
        "review_reasons": np.asarray([], dtype="U1"),
    }

    annotation = build_annotation_rows([row], extraction_rows=[], raw_payloads={"play-001": raw})[0]

    assert annotation["review_status"] == "unreviewed"
    assert annotation["qc_status"] == "review"
    assert annotation["reviewer"] is None
    assert annotation["pitcher_selection_correct"] is None
    assert annotation["left_right_joint_mapping_correct"] is None
    assert annotation["tracking_risk"] == "unknown"
    assert annotation["left_arm_triplet_valid_ratio"] == 1.0


def test_needs_review_extraction_status_is_not_reported_as_failed_when_artifact_completed():
    pitches, assets = _catalog_rows(1)
    row = {**pitches[0], **assets[0], "video_id": "play-001"}
    raw = {
        "keypoints_xy": np.zeros((1, 17, 2), dtype=np.float32),
        "keypoint_scores": np.ones((1, 17), dtype=np.float32),
        "original_fps": np.asarray(30.0),
        "timestamps_sec": np.asarray([0.0]),
    }

    annotation = build_annotation_rows(
        [row],
        extraction_rows=[{"video_id": "play-001", "status": "needs_review", "extraction_complete": "True"}],
        raw_payloads={"play-001": raw},
    )[0]

    assert "extraction_not_confirmed_successful" not in annotation["automated_review_reasons"]


def test_source_pts_is_not_claimed_verified_from_timestamps_alone():
    pitches, assets = _catalog_rows(1)
    row = {**pitches[0], **assets[0], "video_id": "play-001", "pts_valid": True, "sidecar_sha256_valid": True}
    raw = {"timestamps_sec": np.asarray([0.0, 0.1])}

    annotation = build_annotation_rows([row], raw_payloads={"play-001": raw})[0]

    assert annotation["source_pts_verified"] is False


def test_compare_pose_payloads_checks_pts_frames_and_tolerant_keypoints():
    first = {
        "frame_indices": np.asarray([0, 1, 2]),
        "pts": np.asarray([0, 3003, 6006]),
        "keypoints_xy": np.zeros((3, 17, 2), dtype=np.float32),
        "keypoint_scores": np.ones((3, 17), dtype=np.float32),
        "pitcher_boxes_xyxy": np.ones((3, 4), dtype=np.float32),
        "segment_start_frame": np.asarray(0),
        "segment_end_frame": np.asarray(2),
    }
    second = {key: value.copy() for key, value in first.items()}
    second["keypoints_xy"][1, 2, 0] += 0.0001

    report = compare_pose_payloads(first, second, atol=0.001)
    assert report["equivalent"] is True
    assert report["max_abs_keypoint_error"] == pytest.approx(0.0001)

    second["pts"][1] += 1
    assert compare_pose_payloads(first, second, atol=0.001)["equivalent"] is False


def test_pose_comparison_reports_confident_in_frame_body_joint_parity_separately():
    first = {
        "frame_indices": np.asarray([0, 1]),
        "pts": np.asarray([0, 3000]),
        "time_base_num": np.asarray(1),
        "time_base_den": np.asarray(30000),
        "segment_start_frame": np.asarray(0),
        "segment_end_frame": np.asarray(1),
        "original_frame_count": np.asarray(2),
        "resolution": np.asarray([100, 100]),
        "keypoints_xy": np.full((2, 17, 2), 25.0, dtype=np.float32),
        "keypoint_scores": np.full((2, 17), 0.9, dtype=np.float32),
    }
    second = {key: value.copy() for key, value in first.items()}
    # A large drift on a low-confidence point must not hide stable visible body joints.
    first["keypoint_scores"][0, 9] = 0.01
    second["keypoint_scores"][0, 9] = 0.01
    second["keypoints_xy"][0, 9, 0] = 99.0
    second["keypoints_xy"][1, 8, 0] += 0.5

    report = compare_pose_payloads(first, second, atol=0.001)

    assert report["equivalent"] is False
    usable = report["usable_body_joint_parity"]
    assert usable["eligible_joint_count"] == 23
    assert usable["within_tolerance_ratio"] == pytest.approx(1.0)
    assert usable["coordinate_tolerance_px"] == 1.0
    assert usable["confidence_threshold_disagreement_count"] == 0


def test_qc_viewer_has_synchronized_video_overlay_and_review_controls(tmp_path):
    path = tmp_path / "index.html"
    render_qc_viewer(path, [{
        "video_asset_id": "video-a",
        "video_id": "play-a",
        "video_src": "../video_cache/play-a.mp4",
        "pitcher": "Example Pitcher",
        "pitcher_hand": "R",
        "pitch_type": "FF",
        "fps": 30.0,
        "frame_indices": [0, 1],
        "pts": [0, 3000],
        "timestamps_sec": [0.0, 0.1],
        "keypoints_xy": np.zeros((2, 17, 2)).tolist(),
        "keypoint_scores": np.ones((2, 17)).tolist(),
        "pitcher_boxes_xyxy": np.ones((2, 4)).tolist(),
        "scene_cut_score": [0.0, 0.7],
        "source_time_origin_sec": 0.0,
        "segment_start_frame": 0,
        "segment_end_frame": 1,
        "annotation": {"review_status": "unreviewed", "qc_status": "review"},
    }])

    page = path.read_text(encoding="utf-8")
    assert "video_cache/play-a.mp4" in page
    assert "requestVideoFrameCallback" in page
    assert "metadata.mediaTime" in page
    assert "keypoint_confidence" in page
    assert "left_right_joint_mapping_correct" in page
    assert "download_annotation" in page
    assert "MAX_POSE_SYNC_DELTA_SEC" in page
    assert "frames.length!==ts.length" in page
    assert "ts.every((value,index)=>Number.isFinite(value)" in page
    assert "Math.abs(ts[best]-target)>tolerance" in page
    assert "ts[framePosition]-origin" in page
    assert json.loads(page.split("const clips = ", 1)[1].split(";\n", 1)[0])[0]["video_asset_id"] == "video-a"


def test_viewer_sync_uses_full_source_origin_and_hides_pose_outside_segment(tmp_path):
    path = tmp_path / "index.html"
    render_qc_viewer(path, [{
        "video_asset_id": "video-offset",
        "video_id": "play-offset",
        "video_src": "offset.mp4",
        "frame_indices": [170, 171],
        "timestamps_sec": [2.87, 2.89],
        "source_time_origin_sec": 0.0,
        "source_frame_count": 390,
        "keypoints_xy": np.zeros((2, 17, 2)).tolist(),
        "keypoint_scores": np.ones((2, 17)).tolist(),
        "pitcher_boxes_xyxy": np.ones((2, 4)).tolist(),
        "scene_cut_score": [0.0, 0.0],
    }])
    page = path.read_text(encoding="utf-8")
    clip = json.loads(page.split("const clips = ", 1)[1].split(";\n", 1)[0])[0]
    assert clip["source_time_origin_sec"] == 0.0
    assert "frames.length!==ts.length" in page
    assert "origin===null||!Number.isFinite(displayedMediaTime)" in page
    assert "MAX_POSE_SYNC_DELTA_SEC" in page
    assert "sourceFrame<c.segment_start_frame" in page
    assert "pose unavailable at source t=" in page


def test_qc_viewer_exposes_review_split_and_ground_truth_keypoint_controls(tmp_path):
    path = tmp_path / "index.html"
    render_qc_viewer(path, [{
        "video_id": "play-gt",
        "video_asset_id": "asset-gt",
        "video_src": "gt.mp4",
        "frame_indices": [10],
        "timestamps_sec": [2.0],
        "pts": [180000],
        "keypoints_xy": np.zeros((1, 17, 2)).tolist(),
        "keypoint_scores": np.ones((1, 17)).tolist(),
        "annotation": {"review_status": "unreviewed", "evaluation_split": "development"},
    }])

    page = path.read_text(encoding="utf-8")
    assert 'id="evaluation_split"' in page
    assert 'id="playback_sync_correct"' in page
    assert 'id="pitcher_track_continuous"' in page
    assert 'id="critical_joint_localization_acceptable"' in page
    assert 'id="groundTruthMode"' in page
    assert "keypoint_ground_truth" in page


def test_source_time_origin_comes_from_source_frame_zero_pts():
    origin = source_time_origin_from_detection_payload({
        "frame_indices": np.asarray([0, 1, 2]),
        "timestamps_sec": np.asarray([0.025, 0.0417, 0.0583]),
    })
    assert origin == pytest.approx(0.025)
    assert source_time_origin_from_detection_payload({
        "frame_indices": np.asarray([170, 171]),
        "timestamps_sec": np.asarray([2.87, 2.89]),
    }) is None
