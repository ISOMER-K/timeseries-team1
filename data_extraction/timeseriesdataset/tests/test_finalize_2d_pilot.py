import csv
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from timeseriesdataset.finalize_2d_pilot import (
    _catalog_rows_from_extract_manifest,
    _load_annotation_export,
    _reproducibility_metrics,
    finalize,
)


_STRUCTURAL = {
    "frame_indices": True,
    "pts": True,
    "time_base_num": True,
    "time_base_den": True,
    "segment_start_frame": True,
    "segment_end_frame": True,
    "original_frame_count": True,
}


def _pair(ratio=0.9, *, exact=True):
    exact_fields = dict(_STRUCTURAL)
    if not exact:
        exact_fields["pts"] = False
    return {
        "exact_fields": exact_fields,
        "usable_body_joint_parity": {
            "eligible_joint_count": 10,
            "within_tolerance_ratio": ratio,
        },
    }


def test_reproducibility_requires_both_structural_pts_parity_and_joint_agreement():
    one = _reproducibility_metrics([{"comparisons": [_pair()]}])
    assert one["structural_frame_provenance_ratio"] == 1.0
    assert one["confident_body_joint_within_1px_ratio"] == pytest.approx(0.9)
    assert one["combined_ratio"] == pytest.approx(0.9)

    two = _reproducibility_metrics([{"comparisons": [_pair(0.9), _pair(0.5, exact=False)]}])
    assert two["structurally_exact_count"] == 1
    assert two["confident_body_joint_within_1px_ratio"] == pytest.approx(0.7)
    assert two["combined_ratio"] == pytest.approx(0.35)


def test_annotation_export_reader_accepts_single_or_multiple_json_rows(tmp_path):
    one = tmp_path / "one.json"
    one.write_text(json.dumps({"video_id": "a"}), encoding="utf-8")
    multiple = tmp_path / "multiple.json"
    multiple.write_text(json.dumps({"annotations": [{"video_id": "a"}, {"video_id": "b"}]}), encoding="utf-8")

    assert _load_annotation_export(one) == [{"video_id": "a"}]
    assert _load_annotation_export(multiple) == [{"video_id": "a"}, {"video_id": "b"}]


def test_catalog_rows_can_be_joined_to_a_larger_extraction_manifest_by_exact_ids():
    pitches = [
        {"pitch_uid": f"p{i}", "p_throws": "R" if i % 2 == 0 else "L", "pitch_type_normalized": "FF"}
        for i in range(30)
    ]
    assets = [
        {"video_asset_id": f"a{i}", "pitch_uid": f"p{i}", "source_url": f"https://example.test?v={i}"}
        for i in range(30)
    ]
    extraction = [
        {"video_id": f"play-{i}", "video_asset_id": f"a{i}", "pitch_uid": f"p{i}", "status": "success"}
        for i in range(30)
    ]

    rows = _catalog_rows_from_extract_manifest(pitches, assets, extraction)

    assert len(rows) == 30
    assert rows[0]["video_id"] == "play-0"
    assert rows[0]["pitcher_hand"] == "R"
    assert rows[0]["pitch_type"] == "FF"

    with pytest.raises(ValueError, match="catalog identity"):
        _catalog_rows_from_extract_manifest(pitches, assets, [{**extraction[0], "pitch_uid": "bad"}])


def test_finalize_imports_and_preserves_a_review_and_landmarks_across_reruns(tmp_path):
    catalog_root = tmp_path / "catalog"
    pilot_root = tmp_path / "review"
    raw_root = tmp_path / "run" / "raw"
    benchmark_root = tmp_path / "benchmarks"
    cache_root = tmp_path / "video_cache"
    (catalog_root / "catalog").mkdir(parents=True)
    (raw_root / "keypoints").mkdir(parents=True)
    (raw_root / "detections").mkdir()
    benchmark_root.mkdir()
    cache_root.mkdir()
    pitch = {
        "pitch_uid": "pitch-1", "pitcher_mlbam_id": "1", "p_throws": "R",
        "pitch_type_normalized": "FF", "season": "2024", "game_pk": "10",
        "game_date": "2024-04-01",
    }
    asset = {
        "video_asset_id": "asset-1", "pitch_uid": "pitch-1", "source_url": "https://example.test/video",
        "camera_view": "center_field", "status": "verified", "pts_valid": True,
        "sidecar_sha256_valid": True,
    }
    pq.write_table(pa.Table.from_pylist([pitch]), catalog_root / "catalog" / "pitches.parquet")
    pq.write_table(pa.Table.from_pylist([asset]), catalog_root / "catalog" / "video_assets.parquet")
    manifest_fields = ["video_id", "video_asset_id", "pitch_uid", "pitcher", "status", "extraction_complete"]
    with (raw_root / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerow({
            "video_id": "play-1", "video_asset_id": "asset-1", "pitch_uid": "pitch-1",
            "pitcher": "Test Pitcher", "status": "success", "extraction_complete": "True",
        })
    xy = np.zeros((3, 17, 2), dtype=np.float32)
    np.savez(
        raw_root / "keypoints" / "play-1.npz",
        video_id=np.asarray("play-1"),
        frame_indices=np.asarray([0, 1, 2]),
        timestamps_sec=np.asarray([0.0, 0.1, 0.2]),
        pts=np.asarray([0, 3000, 6000]),
        keypoints_xy=xy,
        keypoint_scores=np.ones((3, 17), dtype=np.float32),
        pitcher_boxes_xyxy=np.asarray([[0, 0, 100, 100]] * 3, dtype=np.float32),
        detector_confidence=np.ones(3, dtype=np.float32),
        scene_cut_score=np.zeros(3, dtype=np.float32),
        original_fps=np.asarray(10.0),
        original_frame_count=np.asarray(3),
        resolution=np.asarray([100, 100]),
        keypoint_confidence_threshold=np.asarray(0.3),
        pose_quality_status=np.asarray("measured"),
        segment_review_required=np.asarray(False),
        review_reasons=np.asarray([], dtype="U1"),
        segment_start_frame=np.asarray(0),
        segment_end_frame=np.asarray(2),
        time_base_num=np.asarray(1),
        time_base_den=np.asarray(30000),
    )

    first = finalize(
        pilot_root, benchmark_root, catalog_root=catalog_root, raw_root=raw_root,
        video_cache_dir=cache_root,
    )
    assert first["sample_count"] == 1
    assert first["qc_scorecard"]["unreviewed_count"] == 1

    review = {
        "annotation_version": "pilot_qc_annotation_v2",
        "video_id": "play-1", "video_asset_id": "asset-1", "pitch_uid": "pitch-1",
        "reviewer": "reviewer-1", "review_timestamp_utc": "2026-10-31T10:00:00Z",
        "review_status": "reviewed", "evaluation_split": "held_out", "camera_view": "center_field",
        "playback_sync_correct": "yes", "pitcher_selection_correct": "yes",
        "pose_belongs_to_selected_person": "yes", "pitcher_track_continuous": "yes",
        "left_right_joint_mapping_correct": "yes", "critical_joint_localization_acceptable": "yes",
        "shot_boundary_correct": "yes", "pitch_coverage_complete": "yes", "tracking_risk": "low",
        "pose_quality": "usable", "qc_status": "pass", "review_notes": "verified",
        "keypoint_ground_truth": [
            {
                "frame_index": frame, "pts": frame * 3000, "sample_phase": phase,
                "joints": [{"joint_index": index, "visibility": 2, "x": 0, "y": 0} for index in range(17)],
            }
            for frame, phase in ((0, "pre_release"), (1, "release_vicinity"), (2, "follow_through"))
        ],
    }
    export = tmp_path / "review.json"
    export.write_text(json.dumps(review), encoding="utf-8")
    second = finalize(
        pilot_root, benchmark_root, catalog_root=catalog_root, raw_root=raw_root,
        video_cache_dir=cache_root, evaluation_split="held_out",
        import_annotation_json=[export], pose_accuracy_threshold=0.95,
    )

    stored = pq.read_table(pilot_root / "pilot_qc_annotations.parquet").to_pylist()[0]
    assert stored["review_status"] == "reviewed"
    assert stored["evaluation_split"] == "held_out"
    assert stored["review_notes"] == "verified"
    assert stored["keypoint_accuracy_metrics"]["labeled_joint_count"] == 51
    assert stored["keypoint_accuracy_metrics"]["pck_normalized_by_predicted_box_diagonal"] == 1.0
    assert second["qc_scorecard"]["held_out"]["sample_count"] == 1
    assert second["qc_scorecard"]["supports_90_plus_readiness_claim"] is False
