import numpy as np
import pytest

from timeseriesdataset.shot_first import (
    anchor_is_ambiguous,
    evaluate_shot_candidates,
    infer_camera_view,
    person_candidate_scores,
    representative_frame_indices,
    reviewed_manual_camera_view,
    segment_shots,
)


def test_scene_boundary_partitions_source_frames_and_keeps_pts_edges():
    records = [
        {"frame_index": index, "pts": 100 + index * 3,
         "scene_cut_score": 0.9 if index == 4 else np.nan}
        for index in range(9)
    ]
    shots = segment_shots(records, cut_threshold=0.55, short_shot_frames=3)
    assert [(item["start_frame"], item["end_frame"]) for item in shots] == [(0, 3), (4, 8)]
    assert [(item["start_pts"], item["end_pts"]) for item in shots] == [(100, 109), (112, 124)]
    assert [item["shot_id"] for item in shots] == [0, 1]
    assert sum(item["frame_count"] for item in shots) == len(records)


def test_short_and_near_threshold_shots_are_marked_for_review_not_dropped():
    records = [
        {"frame_index": index, "pts": index + 10,
         "scene_cut_score": 0.57 if index in {2, 7} else np.nan}
        for index in range(9)
    ]
    shots = segment_shots(records, cut_threshold=0.55, short_shot_frames=3)
    assert len(shots) == 3
    assert shots[0]["short_shot"] is True
    assert shots[1]["boundary_uncertain"] is True
    assert representative_frame_indices(shots[1]) == [2, 4, 6]


def test_low_threshold_cut_peaks_are_clustered_at_the_strongest_source_frame():
    records = [
        {"frame_index": index, "pts": 100 + index,
         "scene_cut_score": {5: 0.41, 10: 0.31, 12: 0.92, 25: 0.38}.get(index, np.nan)}
        for index in range(30)
    ]
    shots = segment_shots(
        records, cut_threshold=0.30, cut_merge_window_frames=4,
    )
    assert [(shot["start_frame"], shot["end_frame"]) for shot in shots] == [
        (0, 4), (5, 11), (12, 24), (25, 29),
    ]


def test_clip_scene_filter_splits_broadcaster_from_game_before_dense_detection(monkeypatch, tmp_path):
    from timeseriesdataset import timeseriesdataset as extractor

    class Reader:
        frame_count = 9

        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def close(self):
            pass

        def iter_frames(self):
            for index in range(self.frame_count):
                yield {"frame_index": index, "pts": index,
                       "timestamp_sec": index / 30,
                       "time_base_num": 1, "time_base_den": 30,
                       "frame_bgr": np.full((100, 100, 3), index, dtype=np.uint8)}

    class SceneScorer:
        scored_pixels = None

        def score_rgb_batch(self, frames):
            self.scored_pixels = [int(frame[0, 0, 0]) for frame in frames]
            return [
                {"studio_similarity": 0.29, "field_similarity": 0.21}
                if int(frame[0, 0, 0]) < 3 else
                {"studio_similarity": 0.21, "field_similarity": 0.29}
                for frame in frames
            ]

    class FakeCV2:
        COLOR_BGR2RGB = 1

        @staticmethod
        def cvtColor(frame, conversion):
            return frame.copy()

    def detector(frames):
        results = []
        for frame in frames:
            index = int(frame[0, 0, 0])
            results.append([{"person_id": 0,
                             "box": np.asarray([35, 10, 65, 95], dtype=np.float32),
                             "confidence": 0.9}] if index < 6 else [])
        return results

    monkeypatch.setattr(extractor, "cv2", FakeCV2)
    monkeypatch.setattr(extractor, "SourceVideoReader", Reader)
    monkeypatch.setattr(extractor, "detect_people_batch", detector)
    monkeypatch.setattr(extractor, "SHOT_FIRST_SHORT_SHOT_MIN_FRAMES", 1)
    monkeypatch.setattr(extractor, "CLIP_SCENE_CUT_MERGE_WINDOW_FRAMES", 0)
    records = [{
        "frame_index": index, "detections": [], "candidate": None,
        "candidate_valid": False, "mound_candidate_count": -1,
        "scene_cut_score": 0.41 if index in {3, 6} else np.nan,
        "scene_cut": False, "pts": index, "timestamp_sec": index / 30,
        "time_base_num": 1, "time_base_den": 30, "detector_coverage": False,
        "shot_id": -1, "tracking_id_switch_risk": "unknown",
    } for index in range(9)]
    probes = {index: np.full((16, 16, 3), index, dtype=np.uint8) for index in range(9)}

    scene_scorer = SceneScorer()
    updated, evidence = extractor.run_shot_first_detection(
        tmp_path / "source.mp4", records, 100, 100, {"video_id": "clip"},
        probe_cache=probes, scene_classifier=scene_scorer,
    )

    assert scene_scorer.scored_pixels
    assert all(index < 6 for index in scene_scorer.scored_pixels)
    assert any(index < 3 for index in scene_scorer.scored_pixels)
    assert any(3 <= index < 6 for index in scene_scorer.scored_pixels)
    np.testing.assert_array_equal(
        evidence["detector_coverage_mask"], [False, False, False, True, True, True, False, False, False]
    )
    assert evidence["shots"][0]["clip_scene_class"] == "studio"
    assert evidence["shots"][0]["candidate_reason"] == "clip_confident_studio_scene"
    assert evidence["shots"][1]["clip_scene_class"] == "field"
    assert evidence["shots"][2]["clip_scene_class"] == "not_scored_no_person_candidate"
    assert updated[3]["scene_cut"] is True
    assert any(evidence["shots"][0]["sampled_person_counts"])
    assert updated[3]["detections"]


def test_candidate_selection_is_recall_first_for_a_single_visible_person():
    shot = {"shot_id": 0, "start_frame": 0, "end_frame": 6,
            "short_shot": False, "boundary_uncertain": False}
    sample = {index: [{"confidence": 0.8}] for index in (0, 3, 6)}
    result = evaluate_shot_candidates([shot], sample)[0]
    assert result["candidate"] is True
    assert result["candidate_reason"] == "person_detected_in_representative_frame"
    assert result["candidate_review_required"] is False
    assert result["dense_fallback_required"] is False


def test_ambiguous_multi_person_or_short_scene_requires_dense_review_fallback():
    shot = {"shot_id": 2, "start_frame": 10, "end_frame": 12,
            "short_shot": True, "boundary_uncertain": True}
    sample = {10: [{"confidence": 0.9}, {"confidence": 0.8}], 11: [], 12: []}
    result = evaluate_shot_candidates([shot], sample)[0]
    assert result["candidate"] is True
    assert result["candidate_review_required"] is True
    assert result["dense_fallback_required"] is True


def test_camera_view_stays_unknown_without_manual_review():
    result = infer_camera_view([[100, 100, 250, 600]], width=1280, height=720)
    assert result == {
        "camera_view": "unknown", "source": "unknown", "confidence": 0.0,
        "reason": "person_box_geometry_does_not_distinguish_broadcast_angle",
    }
    closeup = infer_camera_view([[200, 0, 900, 700]], width=1280, height=720)
    assert closeup["camera_view"] == "unknown"
    assert closeup["source"] == "unknown"
    assert "crop_and_zoom_are_unverified" in closeup["reason"]
    manual = infer_camera_view([], width=1280, height=720, manual_view="center_field")
    assert manual["camera_view"] == "center_field"
    assert manual["source"] == "manual"
    assert reviewed_manual_camera_view({"camera_view": "side", "camera_view_source": "manual"}) == "side"
    assert reviewed_manual_camera_view({"camera_view": "side", "camera_view_source": "model"}) is None


def test_person_ranking_uses_roi_as_evidence_but_does_not_exclude_outside_candidates():
    detections = [
        {"person_id": 0, "box": np.asarray([500, 200, 700, 650]), "confidence": 0.75},
    ]
    ranked = person_candidate_scores(detections, width=1280, height=720,
                                    mound_roi=(0.05, 0.62, 0.65, 1.0))
    assert len(ranked) == 1
    assert ranked[0][1] is detections[0]
    assert anchor_is_ambiguous(ranked) is False


def test_non_contiguous_frames_and_non_monotone_pts_are_rejected():
    with pytest.raises(ValueError, match="non-contiguous"):
        segment_shots([{"frame_index": 1, "pts": 10}], cut_threshold=0.5)
    with pytest.raises(ValueError, match="PTS"):
        segment_shots([{"frame_index": 0, "pts": 10}, {"frame_index": 1, "pts": 10}],
                      cut_threshold=0.5)


def test_shot_first_detection_trace_states_sparse_coverage_explicitly(monkeypatch, tmp_path):
    from timeseriesdataset import timeseriesdataset as extractor
    from timeseriesdataset.raw_dataset_support import validate_detection_payload

    monkeypatch.setattr(extractor, "DETECTION_DIR", tmp_path)
    monkeypatch.setattr(extractor, "MODEL_REVISIONS", {
        "detector_model": "synthetic", "detector_processor": "synthetic",
        "pose_model": "synthetic", "pose_processor": "synthetic",
    })
    detections = [{
        "person_id": 0,
        "box": np.asarray([20, 10, 60, 90], dtype=np.float32),
        "confidence": 0.9,
    }]
    candidate = detections[0]
    records = [
        {"detections": detections, "candidate": candidate, "candidate_valid": True,
         "mound_candidate_count": 0, "scene_cut_score": np.nan, "scene_cut": False,
         "pts": 100, "timestamp_sec": 100 / 30, "time_base_num": 1, "time_base_den": 30,
         "shot_id": 0},
        {"detections": [], "candidate": None, "candidate_valid": False,
         "mound_candidate_count": -1, "scene_cut_score": 0.9, "scene_cut": True,
         "pts": 101, "timestamp_sec": 101 / 30, "time_base_num": 1, "time_base_den": 30,
         "shot_id": 1},
    ]
    evidence = {
        "detector_coverage_mask": np.asarray([True, False]),
        "sampled_frame_mask": np.asarray([True, True]),
        "candidate_shot_count": 1,
        "shots": [
            {"shot_id": 0, "start_frame": 0, "end_frame": 0, "start_pts": 100,
             "end_pts": 100, "candidate": True, "candidate_reason": "sampled_person"},
            {"shot_id": 1, "start_frame": 1, "end_frame": 1, "start_pts": 101,
             "end_pts": 101, "candidate": False, "candidate_reason": "no_person"},
        ],
    }
    path = extractor.save_detection_trace(
        "synthetic", records, 100, 100, 30.0, {"video_id": "synthetic"},
        expected_fingerprint="a" * 64,
        reader_metadata={"time_base_num": 1, "time_base_den": 30,
                         "decoder_backend": "synthetic", "codec_name": "synthetic"},
        shot_first_evidence=evidence,
    )
    with np.load(path, allow_pickle=False) as archive:
        payload = {key: archive[key].copy() for key in archive.files}
    assert str(payload["trace_scope"].item()) == "shot_selected_shots"
    np.testing.assert_array_equal(payload["frame_indices"], [0, 1])
    np.testing.assert_array_equal(payload["pts"], [100, 101])
    np.testing.assert_array_equal(payload["detector_coverage_mask"], [True, False])
    assert payload["provisional_track_id_by_frame"].shape == (2,)
    assert payload["tracking_status_by_frame"].shape == (2,)
    validate_detection_payload(payload, expected_video_id="synthetic",
                               expected_fingerprint="a" * 64)

    ambiguous_payload = {key: value.copy() for key, value in payload.items()}
    ambiguous_payload["provisional_track_id_by_frame"] = np.asarray([0, -1], dtype=np.int32)
    ambiguous_payload["tracking_status_by_frame"] = np.asarray(
        ["ambiguous_person_match", "shot_not_selected"]
    )
    with pytest.raises(ValueError, match="Ambiguous person matches"):
        validate_detection_payload(ambiguous_payload, expected_video_id="synthetic",
                                   expected_fingerprint="a" * 64)

    payload["detector_coverage_mask"] = np.asarray([False, False])
    with pytest.raises(ValueError, match="outside detector coverage"):
        validate_detection_payload(payload, expected_video_id="synthetic",
                                   expected_fingerprint="a" * 64)


def test_close_person_matches_are_left_unassigned_and_recorded_for_review(monkeypatch):
    from timeseriesdataset import timeseriesdataset as extractor

    box = np.asarray([30, 10, 70, 90], dtype=np.float32)
    detections = [
        {"person_id": 0, "box": box.copy(), "confidence": 0.9},
        {"person_id": 1, "box": box.copy(), "confidence": 0.9},
    ]
    records = [{
        "frame_index": index, "pts": index, "timestamp_sec": index / 30,
        "scene_cut": False, "detections": [dict(item, box=item["box"].copy()) for item in detections],
        "candidate": None, "candidate_valid": False, "detector_coverage": True,
    } for index in range(3)]
    evidence = {"shots": [{
        "shot_id": 0, "start_frame": 0, "end_frame": 2, "candidate": True,
        "candidate_review_required": True,
    }]}

    extractor._shot_first_assign_tracks(
        records, evidence, 100, 100, "synthetic",
        {"video_id": "synthetic", "camera_view": "unknown", "camera_view_source": "unknown"},
    )

    assert evidence["tracking_id_switch_risk"] == "high"
    assert evidence["tracking_switch_frames"] == [0, 2]
    assert records[0]["candidate"] is None
    assert records[2]["candidate"] is None
    assert records[0]["tracking_status"] == "ambiguous_person_match"
    assert records[2]["tracking_status"] == "ambiguous_person_match"
    assert records[1]["provisional_track_id"] == 0


def test_shot_first_runs_dense_detection_only_inside_proposed_scene(monkeypatch, tmp_path):
    from timeseriesdataset import timeseriesdataset as extractor

    class FakeCV2:
        COLOR_BGR2RGB = 1
        INTER_AREA = 2

        @staticmethod
        def cvtColor(frame, conversion):
            return frame.copy()

        @staticmethod
        def resize(frame, size, interpolation=None):
            return np.zeros((size[1], size[0], 3), dtype=np.uint8)

    class Reader:
        frame_count = 6

        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def close(self):
            pass

        def iter_frames(self):
            for index in range(self.frame_count):
                yield {"frame_index": index, "pts": index,
                       "timestamp_sec": index / 30,
                       "time_base_num": 1, "time_base_den": 30,
                       "frame_bgr": np.full((100, 100, 3), index, dtype=np.uint8)}

    def detector(frames):
        result = []
        for frame in frames:
            index = int(frame[0, 0, 0])
            if index <= 2:
                result.append([{"person_id": 0,
                                "box": np.asarray([35, 10, 65, 95], dtype=np.float32),
                                "confidence": 0.9}])
            else:
                result.append([])
        return result

    monkeypatch.setattr(extractor, "cv2", FakeCV2)
    monkeypatch.setattr(extractor, "SourceVideoReader", Reader)
    monkeypatch.setattr(extractor, "detect_people_batch", detector)
    records = []
    for index in range(6):
        records.append({
            "frame_index": index,
            "detections": [], "candidate": None, "candidate_valid": False,
            "mound_candidate_count": -1, "scene_cut_score": 0.9 if index == 3 else np.nan,
            "scene_cut": index == 3, "pts": index, "timestamp_sec": index / 30,
            "time_base_num": 1, "time_base_den": 30, "detector_coverage": False,
            "shot_id": -1, "tracking_id_switch_risk": "unknown",
        })
    monkeypatch.setattr(extractor, "SHOT_FIRST_SHORT_SHOT_MIN_FRAMES", 2)
    updated, evidence = extractor.run_shot_first_detection(
        tmp_path / "source.mp4", records, 100, 100, {"video_id": "clip"}
    )
    np.testing.assert_array_equal(evidence["detector_coverage_mask"], [True, True, True, False, False, False])
    assert evidence["candidate_shot_count"] == 1
    assert updated[0]["candidate"] is not None
    assert updated[1]["candidate"] is not None
    assert updated[2]["candidate"] is not None
    assert all(updated[index]["detections"] == [] for index in (3, 4, 5))

    probe_cache = {
        index: np.full((100, 100, 3), index, dtype=np.uint8)
        for index in range(6)
    }
    Reader.frame_count = 5
    with pytest.raises(RuntimeError, match="ended after 5 frames"):
        extractor.run_shot_first_detection(
            tmp_path / "source.mp4", records, 100, 100, {"video_id": "clip"},
            probe_cache=probe_cache,
        )

    Reader.frame_count = 6
    monkeypatch.setattr(extractor, "detect_people_batch", lambda frames: [])
    with pytest.raises(RuntimeError, match="proposal batch returned 0 results"):
        extractor.run_shot_first_detection(
            tmp_path / "source.mp4", records, 100, 100, {"video_id": "clip"},
            probe_cache=probe_cache,
        )

    calls = {"count": 0}

    def partial_dense_batch(frames):
        calls["count"] += 1
        detected = detector(frames)
        return detected if calls["count"] == 1 else detected[:-1]

    monkeypatch.setattr(extractor, "detect_people_batch", partial_dense_batch)
    with pytest.raises(RuntimeError, match="dense batch returned 2 results for 3 frames"):
        extractor.run_shot_first_detection(
            tmp_path / "source.mp4", records, 100, 100, {"video_id": "clip"},
            probe_cache=probe_cache,
        )

