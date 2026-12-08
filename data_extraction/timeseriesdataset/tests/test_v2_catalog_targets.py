from timeseriesdataset.v2.config import DatasetFilters
from timeseriesdataset.v2.targets import build_catalog_extraction_targets
import json


def test_extraction_targets_are_sampled_from_catalog_pitch_ids_and_keep_all_assets():
    pitches = [
        {"pitch_uid": "pitch-a", "play_id": "play-a", "game_pk": "1", "pitcher_mlbam_id": "10",
         "pitcher_name_source": "Pitcher A (R)", "p_throws": "R", "pitch_type_normalized": "FF", "season": "2024"},
        {"pitch_uid": "pitch-b", "play_id": "play-b", "game_pk": "1", "pitcher_mlbam_id": "10",
         "pitcher_name_source": "Pitcher A (R)", "p_throws": "R", "pitch_type_normalized": "SL", "season": "2024"},
        {"pitch_uid": "pitch-c", "play_id": "play-c", "game_pk": "2", "pitcher_mlbam_id": "20",
         "pitcher_name_source": "Pitcher B (L)", "p_throws": "L", "pitch_type_normalized": "FF", "season": "2025"},
    ]
    assets = [
        {"video_asset_id": "asset-a1", "pitch_uid": "pitch-a", "source_url": "https://example.test/a1",
         "source_row_id": "source_rows_00000.parquet#row=2"},
        {"video_asset_id": "asset-a2", "pitch_uid": "pitch-a", "source_url": "https://example.test/a2",
         "source_row_id": "source_rows_00000.parquet#row=3"},
        {"video_asset_id": "asset-b", "pitch_uid": "pitch-b", "source_url": "https://example.test/b",
         "source_row_id": "source_rows_00000.parquet#row=4"},
        {"video_asset_id": "asset-c", "pitch_uid": "pitch-c", "source_url": "https://example.test/c",
         "source_row_id": "source_rows_00001.parquet#row=1"},
    ]
    filters = DatasetFilters(pitcher_ids=("10",), hands=("R",), pitch_types=("FF", "SL"),
                             seasons=("2024",), sample_limit=1, seed=19)

    targets, summary = build_catalog_extraction_targets(pitches, assets, filters)

    expected = min(("pitch-a", "pitch-b"), key=filters.sample_key)
    assert {row["pitch_uid"] for row in targets} == {expected}
    assert {row["pitch_uid"] for row in targets} == {row["pitch_uid"] for row in assets if row["pitch_uid"] == expected}
    assert summary["selected_pitch_count"] == 1
    assert summary["selected_video_asset_count"] == len(targets)
    assert all(row["source_url"].startswith("https://example.test/") for row in targets)


def test_catalog_targets_preserve_legacy_video_ids_for_primary_and_secondary_assets():
    pitches = [{"pitch_uid": "pitch-a", "play_id": "abc123", "game_pk": "700", "game_date": "2026-04-02",
                "pitcher_mlbam_id": "10", "pitcher_name_source": "Pitcher A (R)", "p_throws": "R",
                "pitch_type_raw": "FF", "pitch_type_normalized": "FF", "season": "2026"}]
    assets = [
        {"video_asset_id": "asset-2", "pitch_uid": "pitch-a", "source_url": "https://example.test/second",
         "source_row_id": "source_rows_00000.parquet#row=12"},
        {"video_asset_id": "asset-1", "pitch_uid": "pitch-a", "source_url": "https://example.test/first",
         "source_row_id": "source_rows_00000.parquet#row=4"},
    ]

    targets, _ = build_catalog_extraction_targets(pitches, assets, DatasetFilters())

    by_url = {row["source_url"]: row for row in targets}
    assert by_url["https://example.test/first"]["video_id"] == "play-abc123"
    assert by_url["https://example.test/first"]["pitch"] == "FF"
    assert by_url["https://example.test/first"]["pitcher_id_value"] == "10"
    assert by_url["https://example.test/first"]["catalog_pitch_uid"] == "pitch-a"
    assert by_url["https://example.test/first"]["catalog_video_asset_id"] == "asset-1"
    assert by_url["https://example.test/second"]["video_id"].startswith("play-abc123-v")


def test_targets_count_assets_without_source_urls_instead_of_extracting_them():
    pitches = [{"pitch_uid": "pitch-a", "play_id": "abc123", "pitch_type_normalized": "FF"}]
    assets = [
        {"video_asset_id": "asset-a", "pitch_uid": "pitch-a", "source_url": "https://example.test/video"},
        {"video_asset_id": "asset-b", "pitch_uid": "pitch-a", "source_url": None},
    ]

    targets, summary = build_catalog_extraction_targets(pitches, assets, DatasetFilters())

    assert [row["catalog_video_asset_id"] for row in targets] == ["asset-a"]
    assert summary["source_url_missing_count"] == 1


def test_first_extractable_asset_keeps_primary_id_and_source_rows_sort_numerically():
    pitches = [
        {"pitch_uid": "pitch-10", "play_id": "same-play", "source_row_id": "s#row=10"},
        {"pitch_uid": "pitch-2", "play_id": "same-play", "source_row_id": "s#row=2"},
    ]
    assets = [
        {"video_asset_id": "asset-missing", "pitch_uid": "pitch-2", "source_url": None,
         "source_row_id": "s#row=1"},
        {"video_asset_id": "asset-valid", "pitch_uid": "pitch-2", "source_url": "https://example.test/video",
         "source_row_id": "s#row=2"},
    ]

    targets, _ = build_catalog_extraction_targets(pitches, assets)

    assert len(targets) == 1
    assert targets[0]["catalog_pitch_uid"] == "pitch-2"
    assert targets[0]["video_id"] == "play-same-play"


def test_extract_dry_run_selects_from_catalog_without_loading_source_metadata(tmp_path, monkeypatch, capsys):
    import subprocess
    from timeseriesdataset.v2 import catalog, cli

    root = tmp_path / "dataset"
    (root / "catalog").mkdir(parents=True)
    (root / "catalog" / "pitches.parquet").touch()
    (root / "catalog" / "video_assets.parquet").touch()
    rows = {
        "pitches.parquet": [
            {"pitch_uid": "pitch-r", "play_id": "play-r", "pitcher_mlbam_id": "11",
             "pitcher_name_source": "Right (R)", "p_throws": "R", "pitch_type_normalized": "FF", "season": "2026"},
            {"pitch_uid": "pitch-l", "play_id": "play-l", "pitcher_mlbam_id": "22",
             "pitcher_name_source": "Left (L)", "p_throws": "L", "pitch_type_normalized": "SL", "season": "2026"},
        ],
        "video_assets.parquet": [
            {"video_asset_id": "asset-r", "pitch_uid": "pitch-r", "source_url": "https://example.test/r",
             "source_row_id": "source_rows_00000.parquet#row=1"},
            {"video_asset_id": "asset-l", "pitch_uid": "pitch-l", "source_url": "https://example.test/l",
             "source_row_id": "source_rows_00000.parquet#row=2"},
        ],
    }
    monkeypatch.setattr(catalog, "iter_parquet_rows", lambda path, **kwargs: iter(rows[path.name]))
    before = sorted(str(path.relative_to(root)) for path in root.rglob("*"))
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("extract process started")))

    assert cli.main(["extract", "--dataset-root", str(root), "--hands", "L", "--dry-run"]) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["target_source"] == "catalog/pitches.parquet + catalog/video_assets.parquet"
    assert report["selection"]["selected_pitch_count"] == 1
    assert report["selection"]["selected_video_asset_count"] == 1
    assert report["target_preview"][0]["catalog_pitch_uid"] == "pitch-l"
    assert report["environment"]["PICKLEBOT_RUN_METADATA"] == "0"
    assert report["skip_reasons"]["video_asset_missing_source_url"] == 0
    assert "extract" in report["execution_command"]
    assert sorted(str(path.relative_to(root)) for path in root.rglob("*")) == before
