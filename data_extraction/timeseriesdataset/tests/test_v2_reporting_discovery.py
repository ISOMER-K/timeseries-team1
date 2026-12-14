import json
import numpy as np

from timeseriesdataset.v2 import cli
from timeseriesdataset.v2.enrichment import StatsApiClient
from timeseriesdataset.v2.reporting import build_dataset_report
from timeseriesdataset.v2.enrichment import match_statcast_pitch


def _feed(game_pk=700001):
    return {
        "gamePk": game_pk,
        "allPlays": [{
            "about": {"atBatIndex": 0},
            "matchup": {"pitcher": {"id": 11}},
            "playEvents": [{"isPitch": True, "playId": "play-1", "pitchNumber": 1, "index": 1}],
        }],
    }


def test_missing_game_ids_do_not_stop_discovery_and_missing_dates_are_source_dates(monkeypatch, tmp_path):
    from timeseriesdataset.v2 import catalog

    rows = [
        {"game_pk": None, "play_id": "play-1", "game_date": "2025-06-01"},
        {"game_pk": "700001", "play_id": "play-2", "game_date": "2025-06-01"},
        {"game_pk": "", "play_id": "play-3", "game_date": "bad"},
    ]
    monkeypatch.setattr(catalog, "iter_parquet_rows", lambda *_args, **_kwargs: iter(rows))
    assert list(cli._iter_distinct_game_ids(tmp_path / "pitches.parquet")) == ["700001"]
    assert list(cli._iter_missing_game_dates(tmp_path / "pitches.parquet")) == ["2025-06-01"]


def test_cached_feed_discovery_includes_candidates_for_missing_catalog_game_pk(tmp_path):
    feed_dir = tmp_path / "source_snapshots" / "mlb_feed"
    feed_dir.mkdir(parents=True)
    (feed_dir / "game_700001.json").write_text(json.dumps(_feed()), encoding="utf-8")

    items = list(cli._iter_cached_mlb_feeds(tmp_path))

    assert len(items) == 1
    assert items[0][0] == "700001"
    assert items[0][1]["allPlays"][0]["playEvents"][0]["playId"] == "play-1"

    (feed_dir / "game_700002.json").write_text(json.dumps(_feed(700001)), encoding="utf-8")
    try:
        list(cli._iter_cached_mlb_feeds(tmp_path))
    except ValueError as exc:
        assert "conflicts with its filename" in str(exc)
    else:
        raise AssertionError("a feed with mismatched cached game identity must be rejected")


def test_schedule_feed_is_validated_and_cached_without_external_access_after_first_fetch(tmp_path):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps({"dates": [{"games": [{"gamePk": 700001}, {"gamePk": None}]}]}).encode()

    requests = []

    def opener(request, timeout):
        requests.append((request.full_url, timeout))
        return Response()

    client = StatsApiClient(tmp_path, opener=opener, sleep=lambda _seconds: None)
    first = client.get_schedule("2025-06-01")
    second = client.get_schedule("2025-06-01", cache_only=True)

    assert first == second
    assert len(requests) == 1
    assert "schedule?sportId=1&date=2025-06-01" in requests[0][0]
    assert cli._scheduled_game_ids(first) == ["700001"]


def test_online_restoration_indexes_every_scheduled_candidate_before_matching(monkeypatch, tmp_path):
    from timeseriesdataset.v2 import catalog

    monkeypatch.setattr(catalog, "iter_parquet_rows", lambda *_args, **_kwargs: iter([
        {"game_pk": None, "play_id": "play-1", "game_date": "2025-06-01"},
    ]))

    def feed(game_pk):
        payload = _feed(game_pk)
        payload["allPlays"][0]["matchup"]["batter"] = {"id": 22}
        return payload

    class Client:
        def __init__(self):
            self.fetched = []
            self.queried_dates = []

        def get_game_play_by_play(self, game_pk, *, cache_only=False):
            self.fetched.append((str(game_pk), cache_only))
            return feed(int(game_pk))

        def get_schedule(self, game_date):
            self.queried_dates.append(game_date)
            return {"dates": [{"games": [{"gamePk": 700001}, {"gamePk": 700002}]}]}

    client = Client()
    stats = {}
    candidates = list(cli._iter_statsapi_records(
        tmp_path, tmp_path / "catalog/pitches.parquet", client, online=True, stats=stats,
    ))
    match = match_statcast_pitch({"play_id": "play-1"}, candidates)

    assert client.queried_dates == ["2025-06-01"]
    assert {row["game_pk"] for row in candidates} == {700001, 700002}
    assert stats["online_schedule_dates"] == 1
    assert stats["online_game_feeds"] == 2
    assert match["join_status"] == "join_ambiguous"
    assert match["record"] is None


def test_report_counts_exact_statcast_matches_and_only_temporally_verified_training(tmp_path):
    import json

    raw = tmp_path / "pitch.npz"
    np.savez_compressed(
        raw,
        timestamps_sec=np.asarray([0.0, 0.01, 0.02, 0.03]),
        pts=np.asarray([0, 1, 2, 3], dtype=np.int64),
        keypoints_xy=np.ones((4, 17, 2), dtype=np.float32),
        keypoint_scores=np.ones((4, 17), dtype=np.float32),
    )
    common = {
        "pitch_uid": "pitch-1", "video_asset_id": "asset-1", "video_id": "clip-1",
        "status": "success", "extraction_complete": True, "keypoint_file": str(raw),
        "pose_measurement_status": "measured", "qc_decision": "pass",
        "release_detection_status": "verified", "temporal_validation_status": "passed",
        "release_event_frame": 3, "release_event_timestamp_sec": 0.03,
        "release_event_manual_review_status": "verified",
        "release_event_evidence_json": json.dumps({
            "source_video_asset_id": "asset-1",
            "release_event": {"source_video_asset_id": "asset-1", "manual_review_status": "verified",
                              "frame_index": 3, "timestamp_sec": 0.03},
        }),
        "extraction_execution": "checkpoint_reused",
    }
    report = build_dataset_report(
        pitches=[{"pitch_uid": "pitch-1", "game_pk": "700001", "play_id": "play-1",
                  "pitcher_mlbam_id": "11", "pitch_type_normalized": "FF",
                  "p_throws": "R", "season": "2025"}],
        labels=[{"pitch_uid": "pitch-1", "zone_statcast_raw": 14, "plate_x_ft": 0.1,
                 "plate_z_ft": 2.0, "label_status": "observed", "label_source": "statcast"}],
        video_assets=[{"video_asset_id": "asset-1", "pitch_uid": "pitch-1", "camera_view": "center_field"}],
        joins=[{"pitch_uid": "pitch-1", "source_dataset": "baseballsavant_statcast",
                "join_status": "matched_exact", "join_method": "game_pk_play_id"}],
        raw_manifest=[common],
    )

    assert report["statcast_matching"]["matched_exact"] == 1
    assert report["zone_distribution"]["14"] == 1
    assert report["training_eligibility"]["usable_for_zone_training"] == 1
    assert report["counts"]["checkpoint_reused"] == 1

    common["temporal_validation_status"] = "unknown"
    unsafe = build_dataset_report(
        pitches=[{"pitch_uid": "pitch-1"}],
        labels=[{"pitch_uid": "pitch-1", "zone_statcast_raw": 14}],
        video_assets=[], joins=[], raw_manifest=[common],
    )
    assert unsafe["training_eligibility"]["usable_for_zone_training"] == 0
    assert unsafe["training_eligibility"]["exclusion_reason_counts"]["release_timing_not_verified"] == 1
