from __future__ import annotations

from pathlib import Path

import pytest


def test_catalog_file_set_failure_rolls_back_all_targets(tmp_path: Path):
    from timeseriesdataset.v2.catalog_versions import commit_catalog_outputs

    root = tmp_path / "dataset"
    stage = tmp_path / "stage"
    old_pitches = root / "catalog/pitches.parquet"
    old_labels = root / "catalog/labels.parquet"
    old_pitches.parent.mkdir(parents=True)
    old_pitches.write_bytes(b"old-pitches")
    old_labels.write_bytes(b"old-labels")
    initial_pitches = stage / "initial/catalog/pitches.parquet"
    initial_labels = stage / "initial/catalog/labels.parquet"
    initial_pitches.parent.mkdir(parents=True)
    initial_pitches.write_bytes(b"old-pitches")
    initial_labels.write_bytes(b"old-labels")
    first_commit = commit_catalog_outputs(
        root,
        {"catalog/pitches.parquet": initial_pitches, "catalog/labels.parquet": initial_labels},
        _verify_snapshot=False,
    )
    current_before_failure = (root / "catalog_versions/CURRENT.json").read_bytes()

    new_pitches = stage / "catalog/pitches.parquet"
    new_labels = stage / "catalog/labels.parquet"
    new_pitches.parent.mkdir(parents=True)
    new_pitches.write_bytes(b"new-pitches")
    new_labels.write_bytes(b"new-labels")

    def fail_on_second_file(_source: Path, _target: Path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected replace failure")
        import os
        os.replace(_source, _target)

    calls = 0
    with pytest.raises(OSError, match="injected replace failure"):
        commit_catalog_outputs(
            root,
            {
                "catalog/pitches.parquet": new_pitches,
                "catalog/labels.parquet": new_labels,
            },
            _replace_target=fail_on_second_file,
            _verify_snapshot=False,
        )

    assert old_pitches.read_bytes() == b"old-pitches"
    assert old_labels.read_bytes() == b"old-labels"
    assert (root / "catalog_versions/CURRENT.json").read_bytes() == current_before_failure
    assert (root / "catalog_versions" / first_commit["generation"] / "catalog/pitches.parquet").read_bytes() == b"old-pitches"
    assert not (root / ".catalog_transaction.json").exists()


def test_catalog_reads_follow_current_generation_not_mutated_compatibility_file(tmp_path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from timeseriesdataset.v2.catalog import read_parquet_rows
    from timeseriesdataset.v2.catalog_versions import commit_catalog_outputs

    root = tmp_path / "dataset"
    staged = tmp_path / "stage/catalog/pitches.parquet"
    staged.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{"pitch_uid": "active"}]), staged)
    commit_catalog_outputs(root, {"catalog/pitches.parquet": staged}, _verify_snapshot=False)

    # Compatibility paths can be modified by an interrupted or external writer;
    # normal reads should use the immutable generation selected by CURRENT.json.
    canonical = root / "catalog/pitches.parquet"
    canonical.unlink()
    pq.write_table(pa.Table.from_pylist([{"pitch_uid": "stale"}]), canonical)

    assert read_parquet_rows(canonical) == [{"pitch_uid": "active"}]

