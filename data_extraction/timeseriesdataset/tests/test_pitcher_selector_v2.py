from __future__ import annotations

import numpy as np

from timeseriesdataset.pitcher_selector_v2 import (
    PitcherSelectorConfig,
    _derive_one,
    _select_tracks,
    apply_selector_to_detection_records,
    link_detection_tracks,
    position_score,
    sha256_file,
)


def _trace(*, scene_cut_at=None):
    boxes = []
    confidence = []
    offsets = [0]
    counts = []
    for frame in range(6):
        boxes.append([35 + frame, 10, 65 + frame, 95])
        confidence.append(0.90)
        if frame in {1, 2, 4}:
            boxes.append([5 + frame, 20, 30 + frame, 75])
            confidence.append(0.88)
        counts.append(len(boxes) - offsets[-1])
        offsets.append(len(boxes))
    pts = np.arange(6, dtype=np.int64) * 1001
    return {
        "schema_version": np.asarray("detection_trace_v2"),
        "trace_scope": np.asarray("full_video"),
        "video_id": np.asarray("video-a"),
        "resolution": np.asarray([100, 100], dtype=np.int32),
        "frame_indices": np.arange(6, dtype=np.int32),
        "timestamps_sec": pts * (1 / 30000),
        "pts": pts,
        "time_base_num": np.asarray(1),
        "time_base_den": np.asarray(30000),
        "frame_detection_offsets": np.asarray(offsets, dtype=np.int64),
        "person_boxes_xyxy_px": np.asarray(boxes, dtype=np.float32),
        "person_confidences": np.asarray(confidence, dtype=np.float32),
        "person_detection_counts": np.asarray(counts, dtype=np.int32),
        "scene_cut_flags": np.asarray([False, False, False, scene_cut_at == 3, False, False]),
        "shot_id_by_frame": np.full(6, -1, dtype=np.int32),
    }


def _raw(trace):
    points = np.full((6, 17, 2), np.nan, dtype=np.float32)
    scores = np.full((6, 17), np.nan, dtype=np.float32)
    for frame in range(6):
        points[frame] = np.asarray([[50, 20]] * 17, dtype=np.float32)
        scores[frame] = 0.9
    pts = trace["pts"].copy()
    return {
        "schema_version": np.asarray("raw_pose_v2"),
        "video_id": np.asarray("video-a"),
        "frame_indices": np.arange(6, dtype=np.int32),
        "timestamps_sec": pts * (1 / 30000),
        "pts": pts,
        "keypoints_xy": points,
        "keypoint_scores": scores,
        "pitcher_boxes_xyxy": np.asarray([[35 + i, 10, 65 + i, 95] for i in range(6)], dtype=np.float32),
    }


def test_position_score_is_a_soft_prior_not_a_hard_roi_gate():
    inside = position_score([35, 10, 65, 95], 100, 100)
    nearby_outside = position_score([65, 10, 95, 95], 100, 100)
    far_outside = position_score([85, 0, 100, 20], 100, 100)
    assert 0 <= far_outside < nearby_outside < inside <= 1


def test_tracks_link_temporally_but_reset_at_scene_cut():
    trace = _trace(scene_cut_at=3)
    track_ids, tracks = link_detection_tracks(trace)
    offsets = trace["frame_detection_offsets"]
    pitcher_before = int(track_ids[offsets[0]])
    pitcher_after_cut = int(track_ids[offsets[3]])
    assert pitcher_before != pitcher_after_cut
    assert len(tracks) >= 4
    assert all(track["temporal_track_score"] > 0 for track in tracks)


def test_missing_alternate_candidate_pose_evidence_cannot_auto_select():
    candidates = [
        {"track_id": 1, "shot_id": 0, "stage1_score": 0.95, "pitcher_score": None,
         "pose_consistency_score": None},
        {"track_id": 2, "shot_id": 0, "stage1_score": 0.82, "pitcher_score": None,
         "pose_consistency_score": None},
    ]
    selected, decisions = _select_tracks(candidates, PitcherSelectorConfig())
    assert selected == {}
    assert decisions[0]["status"] == "review"
    assert decisions[0]["selected_track_id"] is None
    assert "selective_pose_evidence_unavailable" in decisions[0]["reasons"]


def test_opt_in_detector_stage_sets_provisional_crop_but_keeps_review_state():
    records = []
    for frame in range(6):
        records.append({
            "detections": [
                {"person_id": 0, "box": np.asarray([35 + frame, 10, 65 + frame, 95], dtype=np.float32), "confidence": 0.90},
                {"person_id": 1, "box": np.asarray([5 + frame, 20, 30 + frame, 75], dtype=np.float32), "confidence": 0.88},
            ],
            "scene_cut": frame == 3,
        })
    decisions = apply_selector_to_detection_records(records, 100, 100)
    assert len(decisions) == 2
    assert all(item["status"] == "review" for item in decisions)
    assert all(record["pitcher_selector_v2_status"] == "review" for record in records)
    assert all(record["candidate"] is not None for record in records)
    assert records[2]["pitcher_selector_v2_track_id"] != records[3]["pitcher_selector_v2_track_id"]


def test_direct_script_selector_import_survives_package_name_shadowing(monkeypatch):
    import sys
    from pathlib import Path
    from timeseriesdataset import timeseriesdataset as extractor

    package_dir = Path(extractor.__file__).resolve().parent
    monkeypatch.syspath_prepend(str(package_dir))
    monkeypatch.setattr(extractor, "__package__", "", raising=False)

    selector = extractor._load_pitcher_selector_v2()

    assert callable(selector)
    assert selector is sys.modules["pitcher_selector_v2"].apply_selector_to_detection_records


def test_extraction_refuses_cpu_inference(monkeypatch):
    import pytest
    from types import SimpleNamespace
    from timeseriesdataset import timeseriesdataset as extractor

    monkeypatch.setattr(extractor, "required_distributions", [])
    monkeypatch.setattr(
        extractor,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )

    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        extractor.require_extraction_dependencies()


def test_selector_run_configs_are_available_offline_without_model_or_cuda_initialization(tmp_path, monkeypatch):
    from pathlib import Path
    import runpy
    import sys
    from types import ModuleType, SimpleNamespace

    def forbidden_access(name):
        raise AssertionError(f"Offline configuration import accessed model/CUDA API: {name}")

    cuda = ModuleType("torch.cuda")
    cuda.__getattr__ = forbidden_access
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(device=lambda name: name, cuda=cuda))
    for name in ("transformers", "huggingface_hub"):
        blocked_model_module = ModuleType(name)
        blocked_model_module.__getattr__ = forbidden_access
        monkeypatch.setitem(sys.modules, name, blocked_model_module)
    monkeypatch.setenv("TIMESERIESDATASET_OUTPUT_ROOT", str(tmp_path / "unused-output"))
    monkeypatch.setenv("PICKLEBOT_PITCHER_SELECTOR_VERSION", "v2")
    monkeypatch.setenv("PICKLEBOT_EXTRACTION_MODE", "optimized")
    monkeypatch.setenv("PICKLEBOT_CLIP_SCENE_FILTER", "0")
    monkeypatch.setenv("PICKLEBOT_CATALOG_TARGETS", "")
    for flag in ("PICKLEBOT_RUN_METADATA", "PICKLEBOT_RUN_VIDEO_LINK_PREFLIGHT", "PICKLEBOT_RUN_VIDEO_EXTRACTION"):
        monkeypatch.setenv(flag, "1")

    extractor = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "timeseriesdataset.py"),
        run_name="timeseriesdataset._offline_selector_config_fixture",
    )

    assert extractor["current_run_config"]()["pitcher_selector_version"] == "v2"
    assert extractor["EXTRACTION_CONFIG"]["pitcher_selector_version"] == "v2"
    assert not extractor["RUN_METADATA_DOWNLOAD"] and not extractor["RUN_VIDEO_EXTRACTION"]
    assert extractor["person_model"] is None and extractor["pose_model"] is None
    assert not (tmp_path / "unused-output").exists()


def test_pose_consistency_is_attached_only_when_raw_bbox_pts_align(tmp_path):
    trace = _trace()
    raw = _raw(trace)
    trace_path = tmp_path / "det.npz"
    raw_path = tmp_path / "raw.npz"
    np.savez(trace_path, **trace)
    np.savez(raw_path, **raw)
    track_ids, tracks = link_detection_tracks(trace)
    from timeseriesdataset.pitcher_selector_v2 import attach_pose_consistency

    raw_track_ids, quality = attach_pose_consistency(tracks, track_ids, trace, raw, PitcherSelectorConfig())
    assert np.all(raw_track_ids >= 0)
    assert quality.shape == (6, 2)
    assert any(track["pose_consistency_score"] is not None for track in tracks)
    before = sha256_file(raw_path)
    result = _derive_one(raw_path, trace_path, output_root=tmp_path / "out", catalog_row={"p_throws": "R"})
    assert result["pts_alignment_ok"]
    assert result["raw_npz_unchanged"] and result["detection_npz_unchanged"]
    assert sha256_file(raw_path) == before
    derived_path = tmp_path / "out" / "derived" / "pose2d" / "pitcher_selector_v2" / "video-a.npz"
    with np.load(derived_path, allow_pickle=False) as derived:
        assert derived["frame_qc_status"].shape == (6,)
        assert derived["joint_valid_mask"].shape == (6, 17)
        np.testing.assert_array_equal(derived["frame_indices"], raw["frame_indices"])
        np.testing.assert_array_equal(derived["pts"], raw["pts"])
        np.testing.assert_array_equal(derived["keypoints_xy"], raw["keypoints_xy"])


def test_hand_aware_arm_mask_and_unknown_hand_stays_review(tmp_path):
    trace = _trace()
    raw = _raw(trace)
    np.savez(tmp_path / "det.npz", **trace)
    np.savez(tmp_path / "raw.npz", **raw)
    _derive_one(tmp_path / "raw.npz", tmp_path / "det.npz", output_root=tmp_path / "right", catalog_row={"p_throws": "R"})
    _derive_one(tmp_path / "raw.npz", tmp_path / "det.npz", output_root=tmp_path / "unknown", catalog_row={})
    right_path = tmp_path / "right" / "derived" / "pose2d" / "pitcher_selector_v2" / "video-a.npz"
    unknown_json = tmp_path / "unknown" / "qc" / "pitcher_selector_v2" / "video-a.json"
    with np.load(right_path, allow_pickle=False) as right:
        assert right["throwing_arm_valid_mask"].shape == (6,)
        assert right["throwing_arm_valid_mask"].all()
        assert set(np.unique(right["frame_qc_status"])) == {1}
    assert '"throwing_hand_unknown"' in unknown_json.read_text(encoding="utf-8")
