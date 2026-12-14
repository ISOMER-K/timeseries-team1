"""Offline fixture for the observed-name/hand preflight gate."""
from pathlib import Path
import importlib.util
import pytest


@pytest.mark.parametrize("corruption", [None, "hand", "source_suffix", "invented_id"])
def test_name_queue_keeps_observed_hand_counts_and_null_ids(tmp_path, corruption):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = Path(__file__).resolve().parents[2] / "reports/name_queue_recovery_20261105/prepare_name_queue.py"
    spec = importlib.util.spec_from_file_location("name_queue_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pitches = [{"pitch_uid": "pitch-" + pitch, "play_id": pitch, "pitcher_name_source": "Ohtani, Shohei(R)",
                "pitcher_mlbam_id": None, "p_throws": "R", "pitch_type_normalized": pitch} for pitch in ("FF", "SI")]
    if corruption == "hand":
        pitches[0]["p_throws"] = "L"
    elif corruption == "source_suffix":
        pitches[0]["pitcher_name_source"] = "Ohtani, Shohei"
    elif corruption == "invented_id":
        pitches[0]["pitcher_mlbam_id"] = "unverified-id"
    assets = [{"pitch_uid": "pitch-" + pitch, "video_asset_id": "asset-" + pitch,
               "source_url": "https://example.invalid/?playId=" + pitch} for pitch in ("FF", "SI")]
    (tmp_path / "catalog").mkdir()
    pq.write_table(pa.Table.from_pylist(pitches), tmp_path / "catalog/pitches.parquet")
    pq.write_table(pa.Table.from_pylist(assets), tmp_path / "catalog/video_assets.parquet")
    if corruption:
        with pytest.raises(AssertionError):
            module.catalog_gate(tmp_path, "Shohei Ohtani", 2, 1, 1)
    else:
        result = module.catalog_gate(tmp_path, "Shohei Ohtani", 2, 1, 1)
        assert result["unique_video_urls"] == 2
        assert result["null_mlbam_ids"] == 2
        assert result["selection"]["selected_video_asset_count"] == 2
