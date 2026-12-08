"""PyArrow-backed end-to-end catalog smoke test using local synthetic sources."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from timeseriesdataset.v2.zones import STATCAST_ZONE_CODES


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _cli(*args: object) -> dict:
    completed = subprocess.run(
        [sys.executable, "-m", "timeseriesdataset.v2", *(str(arg) for arg in args)],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
    )
    if completed.returncode:
        raise AssertionError(
            f"CLI command failed ({completed.returncode}): {completed.args}\n{completed.stderr}"
        )
    return json.loads(completed.stdout)


def _write_statcast_csv(path: Path) -> None:
    fields = [
        "game_pk", "at_bat_number", "pitch_number", "pitcher", "batter",
        "game_date", "zone", "plate_x", "plate_z", "release_speed",
        "release_spin_rate", "release_pos_x", "release_pos_y", "release_pos_z",
        "vx0", "vy0", "vz0", "ax", "ay", "az",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, zone in enumerate(STATCAST_ZONE_CODES):
            writer.writerow({
                "game_pk": 700001, "at_bat_number": index + 1, "pitch_number": 1,
                "pitcher": 11, "batter": 22, "game_date": "2025-06-01", "zone": zone,
                "plate_x": round(index / 100, 2), "plate_z": 2.0,
                "release_speed": 95.0, "release_spin_rate": 2300,
                "release_pos_x": -1.5, "release_pos_y": 50.0, "release_pos_z": 6.0,
                "vx0": -5.0, "vy0": -130.0, "vz0": -4.0,
                "ax": 10.0, "ay": 30.0, "az": -20.0,
            })


def _write_cached_statsapi_feed(path: Path) -> None:
    plays = []
    for index, zone in enumerate(STATCAST_ZONE_CODES):
        plays.append({
            "about": {"atBatIndex": index, "inning": 1, "halfInning": "top"},
            "matchup": {
                "pitcher": {"id": 11}, "batter": {"id": 22},
                "pitchHand": {"code": "R"}, "batSide": {"code": "L"},
            },
            "playEvents": [{
                "isPitch": True, "playId": f"play-{index}", "pitchNumber": 1, "index": 1,
                "details": {"type": {"code": "FF"}, "description": "In play"},
                "pitchData": {"zone": zone, "coordinates": {"pX": 0.1, "pZ": 2.0},
                              "startSpeed": 95.0},
                "count": {"balls": 0, "strikes": 0, "outs": 0},
            }],
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "gamePk": 700001,
        "gameData": {"datetime": {"officialDate": "2025-06-01"}},
        "allPlays": plays,
    }), encoding="utf-8")


def test_full_pyarrow_cli_path_is_idempotent_and_preserves_research_readiness(tmp_path: Path):
    source = tmp_path / "picklebot_synthetic.parquet"
    statcast = tmp_path / "statcast_synthetic.csv"
    root = tmp_path / "dataset"
    rows = [{
        "pitcher": "Synthetic Pitcher (R)", "pitch": "FF", "video_link": f"https://example.test/{index}.mp4",
        "play_id": f"play-{index}", "pitcher_mlbam_id": "11", "batter_mlbam_id": "22",
        "p_throws": "R", "game_date": "2025-06-01", "pitch_number": 1,
    } for index in range(len(STATCAST_ZONE_CODES))]
    pq.write_table(pa.Table.from_pylist(rows), source)
    _write_statcast_csv(statcast)

    metadata = _cli("metadata", "--source", source, "--output", root, "--batch-size", 4)
    assert metadata["counts"]["pitches"] == len(STATCAST_ZONE_CODES)
    _write_cached_statsapi_feed(root / "source_snapshots/mlb_feed/game_700001.json")

    statsapi = _cli("enrich", "--dataset-root", root, "--cache-only")
    assert statsapi["matched"] == len(STATCAST_ZONE_CODES)
    statcast_result = _cli("enrich", "--dataset-root", root, "--offline", "--statcast-csv", statcast)
    assert statcast_result["matched"] == len(STATCAST_ZONE_CODES)

    pitches_path = root / "catalog/pitches.parquet"
    labels_path = root / "catalog/labels.parquet"
    joins_path = root / "catalog/joins.parquet"
    # These reads exercise the actual serialized Parquet catalogs, not Python mocks.
    pitches = pq.read_table(pitches_path).to_pylist()
    labels = pq.read_table(labels_path).to_pylist()
    assert len(pitches) == len(labels) == len(STATCAST_ZONE_CODES)
    assert all(row["game_pk"] == "700001" for row in pitches)
    assert sorted(int(row["statsapi_at_bat_index"]) for row in pitches) == list(range(13))
    assert {row["zone_statcast_raw"] for row in labels} == {str(code) for code in STATCAST_ZONE_CODES}
    assert all("zone_class_index" not in row and "zone_mapping_version" not in row for row in labels)
    assert "zone_class_index" not in pq.read_schema(labels_path).names
    assert not (root / "configs/zone_mapping_versions.json").exists()
    assert all(row["label_source"] == "statcast" for row in labels)
    assert all(row["zone_mlb_feed_raw"] is not None for row in labels)
    assert len(pq.read_table(joins_path).to_pylist()) == 2 * len(STATCAST_ZONE_CODES)

    # Repeat both enrichment passes. Row counts and observed fields must not duplicate or disappear.
    _cli("enrich", "--dataset-root", root, "--cache-only")
    _cli("enrich", "--dataset-root", root, "--offline", "--statcast-csv", statcast)
    assert pq.read_table(pitches_path).num_rows == 13
    assert pq.read_table(labels_path).num_rows == 13
    assert pq.read_table(joins_path).num_rows == 26
    assert {row["zone_statcast_raw"] for row in pq.read_table(labels_path).to_pylist()} == {
        str(code) for code in STATCAST_ZONE_CODES
    }

    validation = _cli("validate", "--dataset-root", root)
    assert validation["valid"] is True
    assert validation["counts"]["pitches"] == 13
    assert validation["counts"]["video_assets"] == 13
    assert validation["counts"]["labels"] == 13
    assert validation["counts"]["joins"] == 26
    current_generation = json.loads((root / "catalog_versions/CURRENT.json").read_text())
    generation_root = root / "catalog_versions" / current_generation["generation"]
    assert pq.read_table(generation_root / "catalog/pitches.parquet").num_rows == 13
    assert not (root / ".catalog_transaction.json").exists()

    # A pose-only measured sequence is analysis-ready; absent verified release time excludes prediction.
    asset = pq.read_table(root / "catalog/video_assets.parquet").to_pylist()[0]
    pose_path = root / "raw/synthetic_pose.npz"
    pose_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        pose_path,
        timestamps_sec=np.asarray([0.0, 0.1, 0.2]),
        pts=np.asarray([0, 1, 2], dtype=np.int64),
        keypoints_xy=np.ones((3, 17, 2), dtype=np.float32),
        keypoint_scores=np.ones((3, 17), dtype=np.float32),
    )
    manifest_path = root / "raw/manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "video_id", "pitch_uid", "video_asset_id", "keypoint_file", "status",
        "extraction_complete", "pose_measurement_status", "qc_decision", "qc_reasons",
        "camera_view", "tracking_id_switch_risk", "temporal_validation_status",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "video_id": "synthetic-video", "pitch_uid": pitches[0]["pitch_uid"],
            "video_asset_id": asset["video_asset_id"], "keypoint_file": str(pose_path),
            "status": "complete", "extraction_complete": "true", "pose_measurement_status": "measured",
            "qc_decision": "review", "qc_reasons": "camera_view_unknown | tracking_id_switch_risk_unknown",
            "camera_view": "unknown", "tracking_id_switch_risk": "unknown",
            "temporal_validation_status": "not_run",
        })

    report_output = root / "synthetic_report.json"
    report_summary = _cli("report", "--dataset-root", root, "--output", report_output)
    report = json.loads(report_output.read_text(encoding="utf-8"))
    assert report_summary["schema_validity"] == "valid"
    assert report["schema_validity"]["status"] == "valid"
    assert report["research_readiness"]["stages"]["raw_ready"]["count"] == 1
    assert report["research_readiness"]["stages"]["analysis_ready"]["count"] == 1
    assert report["research_readiness"]["stages"]["zone_analysis_ready"]["count"] == 13
    assert report["research_readiness"]["stages"]["pre_release_ready"]["count"] == 0
    assert "zone_class_index_mismatches" not in report["data_quality"]
    assert report["pose_quality"]["reason_counts"]["camera_view_unknown"] == 1
    assert report["pose_quality"]["reason_counts"]["tracking_id_switch_risk_unknown"] == 1
    assert report["camera_quality"]["unknown_view_rows"] == 1
    assert report["tracking_quality"]["unknown_risk_rows"] == 1
    assert report["validation_status"] != "valid"

    dry_run = _cli("extract", "--dataset-root", root, "--dry-run")
    assert dry_run["gpu_inference"] == "not_started"
    assert dry_run["selection"]["selected_pitch_count"] == 13
    print(json.dumps({
        "synthetic_pitch_rows": len(pitches),
        "statcast_join_rate": report["statcast_matching"]["verified_match_rate_per_catalog_pitch"],
        "exact_statcast_match_rate": report["statcast_matching"]["exact_match_rate_per_catalog_pitch"],
        "statcast_join_status_counts": report["statcast_matching"]["status_counts"],
        "schema_table_counts": validation["counts"],
        "zone_distribution": report["zone_distribution"],
        "readiness": report["research_readiness"]["stages"],
        "qc": report["pose_quality"],
        "dry_run_targets": dry_run["selection"]["selected_video_asset_count"],
    }, sort_keys=True))


def test_pilot_stratified_sampling_covers_hands_seasons_pitch_types_and_is_reproducible(tmp_path: Path):
    source = tmp_path / "picklebot_strata.parquet"
    rows = []
    for hand in ("R", "L"):
        for season in (2023, 2024):
            for pitch_type in ("FF", "SL", "CH"):
                for pitcher_id in ("101", "202"):
                    rows.append({
                        "play_id": f"play-{hand}-{season}-{pitch_type}-{pitcher_id}",
                        "pitcher_mlbam_id": pitcher_id,
                        "pitcher": f"Pitcher {pitcher_id} ({hand})",
                        "p_throws": hand,
                        "game_date": f"{season}-06-01",
                        "pitch_type": pitch_type,
                        "pitch": pitch_type,
                        "pitch_number": 1,
                        "video_link": f"https://example.test/{hand}-{season}-{pitch_type}-{pitcher_id}.mp4",
                    })
    pq.write_table(pa.Table.from_pylist(rows), source)

    samples = []
    for suffix in ("a", "b"):
        root = tmp_path / f"pilot-{suffix}"
        _cli("pilot", "--source", source, "--output", root, "--sample-limit", 12,
             "--seed", 42, "--sampling-strategy", "stratified")
        samples.append(pq.read_table(root / "catalog/pitches.parquet").to_pylist())

    strata = {(row["p_throws"], row["season"], row["pitch_type_normalized"]) for row in samples[0]}
    pitchers = {row["pitcher_mlbam_id"] for row in samples[0]}
    assert len(samples[0]) == 12
    assert len(strata) == 12
    assert {row["p_throws"] for row in samples[0]} == {"R", "L"}
    assert {row["season"] for row in samples[0]} == {"2023", "2024"}
    assert {row["pitch_type_normalized"] for row in samples[0]} == {"FF", "SL", "CH"}
    assert len(pitchers) == 2
    assert {row["pitch_uid"] for row in samples[0]} == {row["pitch_uid"] for row in samples[1]}

