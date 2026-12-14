"""Offline exact-pitch fixtures: no external API or source files are required."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from timeseriesdataset.v2.enrichment import (
    enrich_pitch_records, iter_mlb_pitch_events, iter_statcast_csv, match_statcast_pitch,
)
from timeseriesdataset.v2.streaming_enrichment import _load_source_index, _lookup_candidates


def _feed(*, game=700001, index=0, play_id="pitch-a", pitcher=11, batter=22):
    return {
        "gamePk": game,
        "gameData": {"datetime": {"officialDate": "2025-06-01"}},
        "allPlays": [{
            "about": {"atBatIndex": index, "inning": 1, "halfInning": "top"},
            "matchup": {"pitcher": {"id": pitcher}, "batter": {"id": batter},
                        "pitchHand": {"code": "L"}, "batSide": {"code": "R"}},
            "playEvents": [{"isPitch": True, "playId": play_id, "pitchNumber": 1,
                            "index": 1, "count": {"balls": 1, "strikes": 0, "outs": 0},
                            "pitchData": {"zone": 14, "coordinates": {"pX": 0.1, "pZ": 2.0}}}],
        }],
    }


def _index():
    db = sqlite3.connect(":memory:")
    db.execute("""CREATE TABLE source_records (source_id INTEGER PRIMARY KEY, game_pk TEXT,
                  play_id TEXT, at_bat_number TEXT, pitch_number TEXT, pitcher TEXT, payload TEXT NOT NULL)""")
    return db


def test_unique_statsapi_play_id_restores_game_and_preserves_raw_index():
    records = list(iter_mlb_pitch_events(_feed()))
    result = enrich_pitch_records(
        [{"pitch_uid": "p1", "play_id": "pitch-a", "game_date": "2025-06-01",
          "pitcher_mlbam_id": "11", "at_bat_number": 1}],
        records, source_name="mlb_statsapi_play_by_play",
    )
    assert result["pitch_updates"][0]["game_pk"] == "700001"
    assert result["pitch_updates"][0]["statsapi_at_bat_index"] == 0
    assert result["pitch_updates"][0]["at_bat_number"] == 1
    assert result["joins"][0]["join_method"] == "statsapi_play_id_restore_game_pk"
    assert result["labels"][0]["zone_statcast_raw"] is None
    assert result["labels"][0]["zone_mlb_feed_raw"] == "14"
    evidence = json.loads(result["joins"][0]["join_evidence_json"])
    assert evidence["restored_game_pk"] == "700001"
    assert evidence["statsapi_at_bat_index"] == 0


def test_arbitrary_statcast_play_id_cannot_restore_missing_game():
    result = match_statcast_pitch({"play_id": "pitch-a"}, [
        {"game_pk": 700001, "play_id": "pitch-a", "zone": 1},
    ])
    assert result["record"] is None
    assert result["join_evidence"]["reason"] == "unverified_game_identity"


@pytest.mark.parametrize("conflict,field", [
    ({"pitcher_mlbam_id": 12}, "pitcher"),
    ({"batter_mlbam_id": 23}, "batter"),
    ({"game_date": "2025-06-02"}, "game_date"),
    ({"pitch_number": 2}, "pitch_number"),
    ({"at_bat_number": 2}, "at_bat_number"),
])
def test_play_id_restoration_crosschecks_observed_identity(conflict, field):
    pitch = {"play_id": "pitch-a", **conflict}
    result = match_statcast_pitch(pitch, iter_mlb_pitch_events(_feed()))
    assert result["record"] is None
    assert result["join_status"] == "join_ambiguous"
    assert field in result["join_evidence"]["mismatches"]


def test_play_id_collision_across_games_cannot_be_resolved_by_pitcher_filter():
    records = [*iter_mlb_pitch_events(_feed()), *iter_mlb_pitch_events(_feed(game=700002, pitcher=99))]
    result = match_statcast_pitch({"play_id": "pitch-a", "pitcher_mlbam_id": 11}, records)
    assert result["record"] is None
    assert result["join_status"] == "join_ambiguous"
    assert result["join_evidence"]["candidate_count"] == 2


def test_missing_and_conflicting_identities_enter_review_queue():
    result = enrich_pitch_records(
        [{"pitch_uid": "missing", "play_id": "no-such-play"},
         {"pitch_uid": "conflict", "game_pk": 700002, "play_id": "pitch-a"}],
        iter_mlb_pitch_events(_feed()), source_name="mlb_statsapi_play_by_play",
    )
    assert result["labels"] == []
    assert {row["pitch_uid"] for row in result["review_queue"]} == {"missing", "conflict"}


def test_incomplete_statsapi_sequence_keeps_index_unmapped_and_requests_review():
    records = list(iter_mlb_pitch_events(_feed(index=3)))
    assert records[0]["statsapi_at_bat_index"] == 3
    assert records[0]["at_bat_number"] is None
    result = enrich_pitch_records(
        [{"pitch_uid": "p1", "play_id": "pitch-a"}], records,
        source_name="mlb_statsapi_play_by_play",
    )
    assert result["pitch_updates"][0]["game_pk"] == "700001"
    assert "at_bat_number" not in result["pitch_updates"][0]
    assert result["review_queue"][0]["review_reason"] == "unverified_at_bat_numbering"


def test_duplicate_statsapi_indexes_never_receive_one_based_numbering():
    feed = _feed()
    feed["allPlays"].append(_feed(play_id="pitch-b")["allPlays"][0])
    rows = list(iter_mlb_pitch_events(feed))
    assert [row["at_bat_number"] for row in rows] == [None, None]


def test_independently_observed_at_bat_number_is_preserved_on_conflict():
    feed = _feed()
    feed["allPlays"][0]["at_bat_number"] = 7
    record = next(iter(iter_mlb_pitch_events(feed)))
    assert record["at_bat_number"] == 7
    result = match_statcast_pitch({"game_pk": 700001, "play_id": "pitch-a"}, [record])
    assert result["record"] is None
    assert result["join_status"] == "join_ambiguous"


def test_fallback_cannot_match_a_different_play_or_hide_a_pitcher_collision():
    pitch = {"game_pk": 700001, "play_id": "pitch-a", "at_bat_number": 1,
             "pitch_number": 1, "pitcher_mlbam_id": 11}
    base = {"game_pk": 700001, "at_bat_number": 1, "pitch_number": 1, "pitcher": 11}
    assert match_statcast_pitch(pitch, [{**base, "play_id": "pitch-b"}])["record"] is None
    result = match_statcast_pitch(pitch, [base, {**base, "pitcher": 99}])
    assert result["record"] is None
    assert result["join_status"] == "join_ambiguous"


def test_sqlite_lookup_retains_play_only_collisions_and_fallback_conflicts():
    db = _index()
    try:
        _load_source_index(db, [
            *iter_mlb_pitch_events(_feed()), *iter_mlb_pitch_events(_feed(game=700002, pitcher=99)),
            {"game_pk": 700003, "at_bat_number": 1, "pitch_number": 1, "pitcher": 11},
            {"game_pk": 700003, "at_bat_number": 1, "pitch_number": 1, "pitcher": 99},
        ])
        assert len(_lookup_candidates(db, {"play_id": "pitch-a"})) == 2
        assert len(_lookup_candidates(db, {"game_pk": 700003, "at_bat_number": 1,
                                           "pitch_number": 1, "pitcher_mlbam_id": 11})) == 2
    finally:
        db.close()


def test_local_statcast_csv_matches_only_after_verified_pbp_identity(tmp_path: Path):
    source = tmp_path / "statcast.csv"
    source.write_text("game_pk,at_bat_number,pitch_number,pitcher,batter,game_date,zone,plate_x,plate_z\n"
                      "700001,1,1,11,22,2025-06-01,14,0.1,2.0\n", encoding="utf-8")
    pitch = {"pitch_uid": "p1", "play_id": "pitch-a"}
    first = enrich_pitch_records([pitch], iter_mlb_pitch_events(_feed()), source_name="mlb_statsapi_play_by_play")
    resolved = {**pitch, **first["pitch_updates"][0]}
    second = enrich_pitch_records([resolved], iter_statcast_csv(source), source_name="baseballsavant_statcast")
    assert second["labels"][0]["zone_statcast_raw"] == "14"
    assert second["labels"][0]["plate_x_ft"] == 0.1
    assert second["labels"][0]["source_record_id"] == "statcast.csv#line=2"


def test_streaming_recovery_persists_identity_then_matches_local_csv(tmp_path: Path):
    pytest.importorskip("pyarrow")
    from timeseriesdataset.v2.catalog import _write_stream, iter_parquet_rows
    from timeseriesdataset.v2.streaming_enrichment import enrich_catalog_streaming

    _write_stream(tmp_path / "catalog/pitches.parquet", "pitches", [
        {"pitch_uid": "p1", "play_id": "pitch-a"},
        {"pitch_uid": "missing", "play_id": "missing"},
    ], 16)
    feed_report = enrich_catalog_streaming(tmp_path, iter_mlb_pitch_events(_feed()),
                                           source_name="mlb_statsapi_play_by_play", batch_size=1)
    assert feed_report["matched"] == 1
    recovered = {row["pitch_uid"]: row for row in iter_parquet_rows(tmp_path / "catalog/pitches.parquet")}
    assert recovered["p1"]["game_pk"] == "700001"
    assert recovered["p1"]["statsapi_at_bat_index"] == 0
    assert recovered["p1"]["at_bat_number"] == 1
    reviews = list(iter_parquet_rows(tmp_path / "qc/review_queue.parquet"))
    assert any(row["pitch_uid"] == "missing" for row in reviews)
    source = tmp_path / "statcast.csv"
    source.write_text("game_pk,at_bat_number,pitch_number,pitcher,batter,zone,plate_x,plate_z\n"
                      "700001,1,1,11,22,14,0.1,2.0\n", encoding="utf-8")
    report = enrich_catalog_streaming(tmp_path, iter_statcast_csv(source), batch_size=1)
    assert report["matched"] == 1
    labels = {row["pitch_uid"]: row for row in iter_parquet_rows(tmp_path / "catalog/labels.parquet")}
    assert labels["p1"]["zone_statcast_raw"] == "14"
    assert labels["p1"]["zone_mlb_feed_raw"] == "14"
    assert labels["p1"]["plate_x_mlb_feed_raw"] == 0.1
    assert labels["p1"]["plate_x_ft"] == 0.1


def test_fallback_requires_the_source_pitcher_to_be_observed():
    result = match_statcast_pitch(
        {"game_pk": 700001, "at_bat_number": 1, "pitch_number": 1, "pitcher_mlbam_id": 11},
        [{"game_pk": 700001, "at_bat_number": 1, "pitch_number": 1, "zone": 14}],
    )
    assert result["record"] is None


def test_play_id_match_requires_observed_source_game_identity():
    result = match_statcast_pitch(
        {"game_pk": 700001, "play_id": "pitch-a"}, [{"play_id": "pitch-a", "zone": 14}],
    )
    assert result["record"] is None


def test_crosscheck_evidence_only_claims_fields_observed_on_both_sides():
    result = match_statcast_pitch({"play_id": "pitch-a"}, iter_mlb_pitch_events(_feed()))
    assert result["join_evidence"]["crosschecks"] == []


def test_conflict_evidence_contains_the_source_ids_and_observed_values():
    result = match_statcast_pitch({"play_id": "pitch-a", "pitcher_mlbam_id": 99},
                                  iter_mlb_pitch_events(_feed()))
    assert result["join_evidence"]["candidate_identities"][0]["pitcher_mlbam_id"] == "11"
    assert result["join_evidence"]["candidate_identities"][0]["source_record_id"] == "game_700001#play_id=pitch-a"


@pytest.mark.parametrize("reverse", [False, True])
def test_label_merge_preserves_both_sources_and_their_provenance(reverse):
    from timeseriesdataset.v2 import enrichment

    statcast = enrichment.normalize_statcast_record(
        {"zone": 14, "plate_x": 0.1, "plate_z": 2.0, "custom_raw": "csv-only"},
        source_record_id="statcast.csv#line=2",
    )["labels"]
    feed = enrichment.normalize_statcast_record(
        {"zone": 11, "plate_x": -0.2, "plate_z": 2.2}, source_record_id="game_700001#play_id=pitch-a",
        source_dataset="mlb_statsapi_play_by_play",
    )["labels"]
    merge = getattr(enrichment, "_merge_label_records", None)
    assert callable(merge), "source-safe label merging is required"
    merged = merge(feed, statcast) if reverse else merge(statcast, feed)
    assert merged["zone_statcast_raw"] == "14"
    assert merged["zone_mlb_feed_raw"] == "11"
    assert merged["plate_x_ft"] == 0.1
    assert merged["plate_x_mlb_feed_raw"] == -0.2
    assert merged["label_source"] == "statcast"
    assert json.loads(merged["statcast_original_json"])["record"]["custom_raw"] == "csv-only"
    assert json.loads(merged["mlb_feed_original_json"])["source_record_id"] == "game_700001#play_id=pitch-a"


def test_statsapi_current_event_count_never_becomes_pre_pitch_context():
    row = next(iter(iter_mlb_pitch_events(_feed())))
    assert row["balls"] is None
    assert row["strikes"] is None
    assert row["outs_when_up"] is None
    assert row["statsapi_post_event_count"] == {"balls": 1, "strikes": 0, "outs": 0}


def test_statsapi_prior_observed_event_supplies_pre_pitch_count_with_provenance():
    feed = _feed()
    feed["allPlays"][0]["playEvents"].append({
        "isPitch": True, "playId": "pitch-b", "pitchNumber": 2, "index": 2,
        "count": {"balls": 1, "strikes": 1, "outs": 0},
    })
    rows = list(iter_mlb_pitch_events(feed))
    assert rows[1]["balls"] == 1
    assert rows[1]["strikes"] == 0
    assert rows[1]["outs_when_up"] == 0
    assert rows[1]["statsapi_pre_pitch_count_event_index"] == 1
    assert rows[1]["statsapi_post_event_count"] == {"balls": 1, "strikes": 1, "outs": 0}


def test_statsapi_count_is_unknown_across_a_missing_event_index():
    feed = _feed()
    feed["allPlays"][0]["playEvents"].append({
        "isPitch": True, "playId": "pitch-b", "pitchNumber": 2, "index": 3,
        "count": {"balls": 1, "strikes": 1, "outs": 0},
    })
    row = list(iter_mlb_pitch_events(feed))[1]
    assert row["balls"] is None
    assert row["strikes"] is None
