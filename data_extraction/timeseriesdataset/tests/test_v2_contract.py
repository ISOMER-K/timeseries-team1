from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def _module(name: str):
    """Fail as an assertion while a requested v2 module has not been added yet."""
    spec = importlib.util.find_spec(name)
    assert spec is not None, f"required v2 implementation module is missing: {name}"
    return importlib.import_module(name)


def test_statcast_raw_zone_validation_keeps_the_original_codes():
    zones = _module("timeseriesdataset.v2.zones")

    expected_codes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]
    assert zones.STATCAST_ZONE_CODES == tuple(expected_codes)
    assert all(zones.is_valid_statcast_zone(code) for code in expected_codes)
    assert not zones.is_valid_statcast_zone(10)
    assert not zones.is_valid_statcast_zone(None)
    assert not zones.is_valid_statcast_zone(1.5)


def test_omitted_filters_select_all_and_explicit_legacy_filter_is_narrow():
    config = _module("timeseriesdataset.v2.config")
    all_rows = config.DatasetFilters()
    legacy = config.DatasetFilters.legacy_gerrit_cole()
    rows = [
        {"pitcher_mlbam_id": 1, "pitcher": "Alex Smith", "p_throws": "L", "pitch_type": "SL", "season": 2024},
        {"pitcher_mlbam_id": 2, "pitcher": "Alex Smith", "p_throws": "R", "pitch_type": "FF", "season": 2023},
    ]

    assert [config.matches_filters(row, all_rows) for row in rows] == [True, True]
    assert [config.matches_filters(row, legacy) for row in rows] == [False, False]


def test_catalog_keeps_venue_name_separate_from_mlb_venue_id():
    catalog = _module("timeseriesdataset.v2.catalog")

    pitch = catalog._pitch(
        {"pitcher": "Alex Smith", "pitch": "FF", "video_link": "https://example.test/1",
         "venue": "Example Park"},
        "pitch-1", None, None, {"method": "source_row_fallback"}, "row-1", "revision-1", "now",
    )

    assert pitch["venue_mlb_id"] is None
    assert pitch["venue_name_source"] == "Example Park"
    assert "venues" in catalog.PRIMARY_KEYS


def test_statcast_normalizer_preserves_raw_zone_and_separates_physics():
    enrichment = _module("timeseriesdataset.v2.enrichment")

    normalized = enrichment.normalize_statcast_record({
        "game_pk": 700001,
        "play_id": "pitch-a",
        "pitcher": 101,
        "batter": 202,
        "pitch_type": "FF",
        "p_throws": "L",
        "stand": "R",
        "zone": 14,
        "plate_x": -0.45,
        "plate_z": 2.2,
        "sz_top": 3.4,
        "sz_bot": 1.5,
        "release_speed": 96.2,
        "release_spin_rate": 2300,
        "description": "Called Strike",
    }, source_record_id="statcast-row-9", game_date="2026-04-02")

    assert normalized["labels"]["zone_statcast_raw"] == "14"
    assert "zone_class_index" not in normalized["labels"]
    assert "zone_mapping_version" not in normalized["labels"]
    assert normalized["labels"]["zone_field_status"] == "observed"
    assert normalized["labels"]["plate_crossing_reference"] == "middle_of_plate"
    assert normalized["labels"]["plate_x_ft"] == -0.45
    assert normalized["pitch_physics"]["release_speed_mph"] == 96.2
    assert normalized["labels"]["description"] == "Called Strike"
    assert "release_speed_mph" not in normalized["labels"]

    post_2025 = enrichment.normalize_statcast_record(
        {"zone": 11}, source_record_id="statcast-row-2026", game_date="2026-04-02",
    )
    assert post_2025["labels"]["plate_crossing_reference"] == "middle_of_plate"
    unknown_date = enrichment.normalize_statcast_record(
        {"zone": 11}, source_record_id="statcast-row-unknown", game_date=None,
    )
    assert unknown_date["labels"]["plate_crossing_reference"] == "unknown"


def test_invalid_zone_is_not_repaired_into_a_valid_label():
    enrichment = _module("timeseriesdataset.v2.enrichment")

    for raw_zone in (10, 15, None, "not-a-zone"):
        record = enrichment.normalize_statcast_record(
            {"zone": raw_zone}, source_record_id="invalid-zone", game_date=None
        )
        expected_raw = str(raw_zone) if raw_zone is not None else None
        assert record["labels"]["zone_statcast_raw"] == expected_raw
        assert "zone_class_index" not in record["labels"]
        assert record["labels"]["label_status"] in {"invalid", "source_missing"}


def test_mlb_feed_zone_is_not_mislabeled_as_statcast_zone():
    enrichment = _module("timeseriesdataset.v2.enrichment")

    record = enrichment.normalize_statcast_record(
        {"zone": 14, "plate_x": 0.2, "plate_z": 2.1},
        source_record_id="game_1#play_id=p1",
        game_date="2025-06-01",
        source_dataset="mlb_statsapi_play_by_play",
    )

    assert record["labels"]["zone_statcast_raw"] is None
    assert "zone_class_index" not in record["labels"]
    assert record["labels"]["zone_mlb_feed_raw"] == "14"
    assert record["labels"]["label_source"] == "mlb_statsapi_play_by_play"
    assert record["labels"]["zone_field_status"] == "not_requested"
    assert record["labels"]["plate_x_ft"] is None
    assert record["labels"]["plate_x_mlb_feed_raw"] == 0.2
    assert record["labels"]["plate_crossing_reference"] == "unknown"
    assert record["labels"]["coordinate_perspective"] == "unknown"


def test_ambiguous_statcast_join_never_returns_a_label_record():
    enrichment = _module("timeseriesdataset.v2.enrichment")
    pitch = {"game_pk": 700001, "play_id": "same-play", "pitcher_mlbam_id": 11}
    candidates = [
        {"game_pk": 700001, "play_id": "same-play", "pitcher": 11, "zone": 1},
        {"game_pk": 700001, "play_id": "same-play", "pitcher": 11, "zone": 14},
    ]

    result = enrichment.match_statcast_pitch(pitch, candidates)
    assert result["join_status"] == "join_ambiguous"
    assert result["record"] is None


def test_exact_statcast_join_crosschecks_conflicting_pitcher_before_labeling():
    enrichment = _module("timeseriesdataset.v2.enrichment")
    pitch = {"game_pk": 700001, "play_id": "pitch-1", "pitcher_mlbam_id": 11}
    candidate = {"game_pk": "700001", "play_id": "pitch-1", "pitcher": 12, "zone": 1}

    result = enrichment.match_statcast_pitch(pitch, [candidate])

    assert result["join_status"] == "join_ambiguous"
    assert result["record"] is None
    assert result["join_evidence"]["mismatches"] == ["pitcher"]


def test_fallback_statcast_join_accepts_mlb_feed_pitcher_id_alias():
    enrichment = _module("timeseriesdataset.v2.enrichment")

    result = enrichment.match_statcast_pitch(
        {"game_pk": 700001, "at_bat_number": 3, "pitch_number": 2, "pitcher_mlbam_id": 22},
        [{"game_pk": "700001", "at_bat_number": 3, "pitch_number": 2,
          "pitcher_mlbam_id": 22, "zone": 14}],
    )

    assert result["join_status"] == "matched_crosschecked"
    assert result["record"]["zone"] == 14


def test_mlb_feed_flattener_uses_requested_game_pk_when_feed_omits_it():
    enrichment = _module("timeseriesdataset.v2.enrichment")
    feed = {"allPlays": [{"atBatIndex": 3, "matchup": {"pitcher": {"id": 11}, "batter": {"id": 22},
                                    "pitchHand": {"code": "L"}, "batSide": {"code": "R"}},
                          "playEvents": [{"isPitch": True, "playId": "p1", "pitchNumber": 1,
                                          "pitchData": {"coordinates": {"pX": 0.2, "pZ": 2.4}, "zone": 11}}]}]}

    rows = list(enrichment.iter_mlb_pitch_events(feed, game_pk="700001"))

    assert rows[0]["game_pk"] == "700001"
    assert rows[0]["play_id"] == "p1"
    assert rows[0]["zone"] == 11
    assert rows[0]["pitcher_mlbam_id"] == 11


def test_stats_api_client_cache_only_and_fetch_are_deterministic(tmp_path: Path):
    enrichment = _module("timeseriesdataset.v2.enrichment")
    payload = {"allPlays": []}
    calls = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps(payload).encode()

    def opener(request, timeout):
        calls.append((request.full_url, timeout))
        return Response()

    client = enrichment.StatsApiClient(tmp_path, opener=opener, sleep=lambda _: None)
    assert client.get_game_play_by_play(700001)["allPlays"] == []
    assert client.get_game_play_by_play(700001, cache_only=True)["allPlays"] == []
    assert len(calls) == 1
    assert "game_700001.json" in str(tmp_path.rglob("game_700001.json").__next__())


def test_pre_release_export_uses_allowlist_and_excludes_outcome_fields():
    views = _module("timeseriesdataset.v2.views")
    source = {
        "pitcher_mlbam_id": 11,
        "p_throws": "L",
        "stand": "R",
        "balls": 2,
        "strikes": 1,
        "pitch_type_normalized": "FF",
        "zone_statcast_raw": 14,
        "plate_x_ft": 0.2,
        "plate_z_ft": 2.0,
        "release_speed_mph": 96.1,
        "description": "Called Strike",
    }

    exported = views.export_pre_release_features(source)
    assert exported == {
        "pitcher_mlbam_id": 11,
        "p_throws": "L",
        "stand": "R",
        "balls": 2,
        "strikes": 1,
    }
    with pytest.raises(ValueError, match="unsafe pre_release fields"):
        views.export_pre_release_features(source, allowed_fields=("zone_mlb_feed_raw",))
    with pytest.raises(ValueError, match="source timing and a verified release event"):
        views.export_pre_release_features({
            **source,
            "video_asset_id": "video-1",
            "pre_release_pose_uri": "raw/keypoints/video-1.npz",
        })


def test_derived_artifact_paths_are_versioned_and_coordinate_metadata_is_explicit(tmp_path: Path):
    derived = _module("timeseriesdataset.v2.derived")

    pose = derived.make_derived_artifact_metadata(
        tmp_path, "pose3d", version="triangulation-v2", video_asset_id="asset-1",
        status="not_run", coordinate_frame="unknown", coordinate_unit="unknown",
    )
    ball = derived.derived_artifact_path(
        tmp_path, "ball3d", version="trajectory-v1", pitch_uid="pitch-1",
    )

    assert Path(pose["path"]).as_posix().endswith("derived/pose3d/triangulation-v2/asset-1.npz")
    assert pose["status"] == "not_run"
    assert pose["coordinate_frame"] == "unknown"
    assert ball.as_posix().endswith("derived/ball3d/trajectory-v1/pitch-1.npz")
    with pytest.raises(ValueError, match="safe video_asset_id"):
        derived.derived_artifact_path(tmp_path, "pose3d", video_asset_id="../unsafe")


def test_hand_aware_pose_qc_requires_all_three_joints_and_preserves_sides():
    qc = _module("timeseriesdataset.v2.pose_qc")
    points = np.zeros((4, 17, 2), dtype=np.float32)
    scores = np.ones((4, 17), dtype=np.float32)
    # Left shoulder/elbow/wrist are present on 3 of 4 frames; right side all 4.
    scores[1, 5] = 0.0
    scores[2, 7] = 0.0
    scores[3, 9] = 0.0

    left = qc.compute_pose_qc(points, scores, throwing_hand="L")
    right = qc.compute_pose_qc(points, scores, throwing_hand="R")
    unknown = qc.compute_pose_qc(points, scores, throwing_hand=None)

    assert left["throwing_arm_joint_triplet_valid_ratio"] == 0.25
    assert left["glove_arm_joint_triplet_valid_ratio"] == 1.0
    assert right["throwing_arm_joint_triplet_valid_ratio"] == 1.0
    assert unknown["throwing_arm_joint_triplet_valid_ratio"] is None
    assert unknown["throwing_hand_status"] == "unknown"


def test_legacy_extractor_records_derived_hand_aware_qc_without_changing_raw_schema():
    extractor = _module("timeseriesdataset.timeseriesdataset")
    points = np.zeros((3, 17, 2), dtype=np.float32)
    scores = np.ones((3, 17), dtype=np.float32)
    scores[1, 6] = 0.0

    right = extractor.pose_qc_manifest_fields(
        points, scores, {"p_throws": "R", "camera_view": "center_field"},
        scene_cut_flags=[False, True, False],
    )
    unknown = extractor.pose_qc_manifest_fields(
        points, scores, {"camera_view": "unknown"},
    )

    assert right["throwing_arm"] == "right"
    assert right["throwing_arm_joint_triplet_valid_ratio"] == 2 / 3
    assert right["glove_arm_joint_triplet_valid_ratio"] == 1.0
    assert right["stride_leg"] == "left"
    assert right["pivot_leg"] == "right"
    assert right["pose_qc_scene_cut_count"] == 1
    assert right["tracking_id_switch_risk"] == "unknown"
    assert unknown["throwing_hand_status"] == "unknown"
    assert unknown["throwing_arm_joint_triplet_valid_ratio"] is None
    assert unknown["camera_view_review_required"] is True
    assert "throwing_arm_joint_triplet_valid_ratio" in extractor.RAW_MANIFEST_COLUMNS
    linked = extractor.manifest_pitch_identity_fields({
        "catalog_pitch_uid": "pitch-1", "catalog_video_asset_id": "asset-1",
    })
    assert linked["pitch_uid"] == "pitch-1"
    assert linked["video_asset_id"] == "asset-1"
    assert {"pitch_uid", "video_asset_id", "qc_decision", "qc_config_version",
            "pose_measurement_status", "extraction_execution"} <= set(extractor.RAW_MANIFEST_COLUMNS)


def test_raw_npz_backfill_links_without_rewriting_source_bytes(tmp_path: Path):
    backfill = _module("timeseriesdataset.v2.backfill")
    raw_path = tmp_path / "legacy.npz"
    np.savez_compressed(
        raw_path,
        schema_version=np.asarray("raw_pose_v2"),
        video_id=np.asarray("clip-1"),
        frame_indices=np.asarray([1, 4, 7], dtype=np.int32),
        pts=np.asarray([10, 29, 52], dtype=np.int64),
        time_base_num=np.asarray(1, dtype=np.int64),
        time_base_den=np.asarray(100, dtype=np.int64),
        timestamps_sec=np.asarray([0.10, 0.29, 0.52], dtype=np.float64),
        original_fps=np.asarray(120.0, dtype=np.float64),
        resolution=np.asarray([1920, 1080], dtype=np.int32),
        original_frame_count=np.asarray(240, dtype=np.int32),
        declared_frame_count=np.asarray(240, dtype=np.int32),
        resolved_video_url=np.asarray("https://example.test/video.mp4"),
        video_sha256=np.asarray("video-hash"),
        keypoints_xy=np.zeros((3, 17, 2), dtype=np.float32),
        keypoint_scores=np.ones((3, 17), dtype=np.float32),
    )
    before = raw_path.read_bytes()

    result = backfill.inspect_legacy_raw(raw_path, pitch_uid="pitch-1", video_asset_id="asset-1")

    assert result["status"] == "linked"
    assert result["pitch_uid"] == "pitch-1"
    assert result["video_asset_id"] == "asset-1"
    assert result["raw_file_sha256"]
    assert result["fps_reported"] == 120.0
    assert (result["width_px"], result["height_px"]) == (1920, 1080)
    assert result["time_base_num"] == 1 and result["time_base_den"] == 100
    assert result["frame_count_decoded"] == 240
    assert result["sha256"] == "video-hash"
    assert raw_path.read_bytes() == before


def test_backfill_resolves_catalog_pitch_and_asset_keys_without_guessing():
    backfill = _module("timeseriesdataset.v2.backfill")
    pitches = [
        {"pitch_uid": "pitch-a", "game_pk": "700001", "play_id": "same-play", "pitcher_mlbam_id": "11"},
        {"pitch_uid": "pitch-b", "game_pk": "700002", "play_id": "same-play", "pitcher_mlbam_id": "22"},
    ]
    assets = [{"video_asset_id": "video-canonical-a", "pitch_uid": "pitch-a",
               "source_url": "https://example.test/a.mp4"}]
    resolved, summary = backfill.resolve_manifest_catalog_ids(
        [
            {"game_pk": "700001", "play_id": "same-play", "pitcher_mlbam_id": "11",
             "video_link": "https://example.test/a.mp4"},
            {"play_id": "same-play"},
        ],
        pitches,
        assets,
    )

    assert resolved[0]["pitch_uid"] == "pitch-a"
    assert resolved[0]["video_asset_id"] == "video-canonical-a"
    assert resolved[0]["catalog_identity_status"] == "resolved"
    assert resolved[1]["pitch_uid"] is None
    assert resolved[1]["catalog_identity_status"] == "ambiguous"
    assert summary["resolved"] == 1
    assert len(summary["unresolved"]) == 1


def test_distribution_report_emits_all_thirteen_zone_bins_and_missing_counts(tmp_path: Path):
    reporting = _module("timeseriesdataset.v2.reporting")
    report = reporting.build_dataset_report(
        pitches=[{"pitch_uid": "p1", "pitcher_mlbam_id": 1, "pitch_type_normalized": "FF", "season": 2025}],
        labels=[{"pitch_uid": "p1", "zone_statcast_raw": 1, "label_status": "observed"}],
        video_assets=[{"video_asset_id": "a1", "camera_view": "unknown"}],
        joins=[{"pitch_uid": "p1", "join_status": "unmatched"}],
    )
    path = reporting.write_validation_report(report, tmp_path / "validation_report.json")
    loaded = json.loads(path.read_text())

    assert set(loaded["zone_distribution"]) == {"1", "2", "3", "4", "5", "6", "7", "8", "9", "11", "12", "13", "14"}
    assert loaded["zone_distribution"]["1"] == 1
    assert loaded["missing_counts"]["zone_statcast_raw"] == 0
    assert loaded["join_status_counts"]["unmatched"] == 1


def test_cli_metadata_dry_run_does_not_download_or_start_gpu(capsys):
    cli = _module("timeseriesdataset.v2.cli")

    assert cli.main(["metadata", "--dry-run", "--pitcher-ids", "11,12"]) == 0
    metadata = json.loads(capsys.readouterr().out)
    assert metadata["network_access"] is False
    assert metadata["gpu_inference"] is False
    assert metadata["filters"]["pitcher_ids"] == ["11", "12"]



def test_duplicate_pitcher_names_remain_distinct_by_mlbam_id():
    metadata = _module("timeseriesdataset.v2.metadata")
    first = {"game_pk": 700001, "play_id": "p1", "pitcher_mlbam_id": 11, "pitcher": "Alex Smith (R)"}
    second = {"game_pk": 700001, "play_id": "p2", "pitcher_mlbam_id": 22, "pitcher": "Alex Smith (R)"}

    uid_a = metadata.pitch_identity(first, "row-1")[0]
    uid_b = metadata.pitch_identity(second, "row-2")[0]

    assert uid_a != uid_b


def test_source_name_filter_is_order_insensitive_and_honors_comma_format():
    config = _module("timeseriesdataset.v2.config")
    filters = config.DatasetFilters(pitcher_names=("Cole, Gerrit",))

    assert config.matches_filters({"pitcher": "Gerrit Cole"}, filters)


def test_disk_backed_source_index_supports_exact_and_fallback_join_keys():
    import sqlite3

    streaming = _module("timeseriesdataset.v2.streaming_enrichment")
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE source_records (source_id INTEGER PRIMARY KEY, game_pk TEXT, play_id TEXT,
                                     at_bat_number TEXT, pitch_number TEXT, pitcher TEXT, payload TEXT NOT NULL);
        CREATE INDEX source_exact ON source_records(game_pk, play_id);
        CREATE INDEX source_fallback ON source_records(game_pk, at_bat_number, pitch_number, pitcher);
    """)
    streaming._load_source_index(db, [
        {"game_pk": 700001, "playId": "p1", "pitcher": 11, "zone": 14},
        {"game_pk": 700001, "at_bat_number": 3, "pitch_number": 2, "pitcher_id": 22, "zone": 1},
    ])

    exact = streaming._lookup_candidates(db, {"game_pk": 700001, "play_id": "p1"})
    fallback = streaming._lookup_candidates(
        db, {"game_pk": 700001, "at_bat_number": 3, "pitch_number": 2, "pitcher_mlbam_id": 22},
    )

    assert [row["zone"] for row in exact] == [14]
    assert [row["zone"] for row in fallback] == [1]
    db.close()


def test_statcast_csv_iterator_preserves_extra_source_columns_and_row_identity(tmp_path: Path):
    enrichment = _module("timeseriesdataset.v2.enrichment")
    source = tmp_path / "sample.csv"
    source.write_text("game_pk,zone,custom_field\n700001,14,keep-me\n", encoding="utf-8")

    row = next(iter(enrichment.iter_statcast_csv(source)))

    assert row["game_pk"] == "700001"
    assert row["zone"] == "14"
    assert row["custom_field"] == "keep-me"
    assert row["source_record_id"] == "sample.csv#line=2"


def test_legacy_extractor_keeps_multiple_video_assets_and_general_pitchers():
    import pandas as pd

    extractor = _module("timeseriesdataset.timeseriesdataset")
    metadata = pd.DataFrame([
        {"pitcher": "Alex Smith (R)", "pitcher_mlbam_id": 11, "p_throws": "R", "pitch": "FF",
         "play_id": "same-play", "game_pk": 700001, "at_bat_number": 2, "pitch_number": 1,
         "date": "2025-06-01", "video_link": "https://example.test/one.mp4"},
        {"pitcher": "Alex Smith (R)", "pitcher_mlbam_id": 11, "p_throws": "R", "pitch": "FF",
         "play_id": "same-play", "game_pk": 700001, "at_bat_number": 2, "pitch_number": 1,
         "date": "2025-06-01", "video_link": "https://example.test/two.mp4"},
        {"pitcher": "Alex Smith (R)", "pitcher_mlbam_id": 22, "p_throws": "R", "pitch": "SL",
         "play_id": "same-play", "game_pk": 700002, "at_bat_number": 2, "pitch_number": 1,
         "date": "2025-06-01", "video_link": "https://example.test/other-player.mp4"},
    ])

    candidates, _ = extractor.build_candidate_manifest(metadata)
    filtered, _ = extractor.build_candidate_manifest(metadata, pitcher_ids=["22"])

    assert len(candidates) == 3
    assert candidates["video_id"].nunique() == 3
    assert "play-same-play" in set(candidates["video_id"])
    assert any(value.startswith("play-same-play-v") for value in candidates["video_id"])
    assert filtered["pitcher_id_value"].tolist() == ["22"]
