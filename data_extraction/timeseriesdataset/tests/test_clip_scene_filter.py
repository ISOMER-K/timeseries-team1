from timeseriesdataset.clip_scene_filter import classify_clip_scene, classify_shot_scenes


def test_clip_scene_filter_separates_clear_studio_and_field_frames():
    studio = classify_clip_scene(0.295, 0.234)
    field = classify_clip_scene(0.220, 0.292)

    assert studio["scene_class"] == "studio"
    assert studio["pose_candidate"] is False
    assert field["scene_class"] == "field"
    assert field["pose_candidate"] is True
    assert field["pitch_action_status"] == "unverified"


def test_clip_scene_filter_keeps_ambiguous_shots_for_review():
    shot = {"shot_id": 0, "start_frame": 0, "end_frame": 2}
    result = classify_shot_scenes(
        [shot],
        [
            {"frame_index": 0, "studio_similarity": 0.250, "field_similarity": 0.240},
            {"frame_index": 1, "studio_similarity": 0.251, "field_similarity": 0.240},
            {"frame_index": 2, "studio_similarity": 0.249, "field_similarity": 0.241},
        ],
    )[0]

    assert result["clip_scene_class"] == "review"
    assert result["pose_candidate"] is True
    assert result["candidate_review_required"] is True


def test_clip_scene_filter_does_not_reject_mixed_shot_as_studio():
    shot = {"shot_id": 0, "start_frame": 0, "end_frame": 4}
    result = classify_shot_scenes(
        [shot],
        [
            {"frame_index": 0, "studio_similarity": 0.29, "field_similarity": 0.21},
            {"frame_index": 1, "studio_similarity": 0.29, "field_similarity": 0.21},
            {"frame_index": 2, "studio_similarity": 0.22, "field_similarity": 0.28},
            {"frame_index": 3, "studio_similarity": 0.21, "field_similarity": 0.29},
            {"frame_index": 4, "studio_similarity": 0.21, "field_similarity": 0.29},
        ],
    )[0]

    assert result["clip_scene_class"] == "review"
    assert result["pose_candidate"] is True
    assert result["candidate_review_required"] is True


def test_clip_scene_filter_handles_missing_similarity_as_review():
    result = classify_clip_scene(float("nan"), 0.29)

    assert result["scene_class"] == "review"
    assert result["pose_candidate"] is True
    assert result["candidate_review_required"] is True
