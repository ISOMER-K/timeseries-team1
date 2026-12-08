"""ID-safe readers for split manifests, scalar/context tables, and NPZ sequences."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .pipeline import validate_split_manifest
from .schema import map_raw_zones


@dataclass(frozen=True)
class DataPaths:
    scalar_csv: Path
    labels_csv: Path
    sequence_npz: Path
    manifest_csv: Path


@dataclass(frozen=True)
class SequenceRecord:
    video_id: str
    values: np.ndarray
    valid_mask: np.ndarray
    interp_mask: np.ndarray
    timestamps_sec: np.ndarray
    frame_indices: np.ndarray
    phase: np.ndarray
    rel_br: np.ndarray
    feature_names: tuple[str, ...]


class SequenceStore:
    """Flat, pitch-keyed view over the concatenated feature NPZ."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        required = {
            "video_id", "length", "X", "valid_mask", "interp_mask", "timestamps_sec",
            "frame_indices", "phase", "rel_br", "feature_names",
        }
        missing = sorted(required - arrays.keys())
        if missing:
            raise ValueError(f"features_ts.npz missing required arrays: {missing}")
        self.video_ids = arrays["video_id"].astype(str)
        lengths = arrays["length"].astype(np.int64)
        values = arrays["X"]
        valid = arrays["valid_mask"].astype(bool)
        interp = arrays["interp_mask"].astype(bool)
        frame_count, feature_count = values.shape
        if len(lengths) != len(self.video_ids) or int(lengths.sum()) != frame_count:
            raise ValueError("features_ts.npz video_id/length do not align with X")
        if np.any(lengths <= 0) or len(set(self.video_ids.tolist())) != len(self.video_ids):
            raise ValueError("features_ts.npz needs positive lengths and unique video_id values")
        if valid.shape != values.shape or interp.shape != values.shape:
            raise ValueError("features_ts.npz validity masks must match X shape")
        for name in ("timestamps_sec", "frame_indices", "phase", "rel_br"):
            if arrays[name].shape != (frame_count,):
                raise ValueError(f"features_ts.npz {name} must have one value per frame")
        feature_names = tuple(arrays["feature_names"].astype(str).tolist())
        if len(feature_names) != feature_count or len(set(feature_names)) != feature_count:
            raise ValueError("features_ts.npz feature_names do not match X columns")
        self.feature_names = feature_names
        self._arrays = arrays
        self._offsets: dict[str, tuple[int, int]] = {}
        offset = 0
        for video_id, length in zip(self.video_ids.tolist(), lengths.tolist()):
            self._offsets[video_id] = (offset, offset + int(length))
            offset += int(length)

    @classmethod
    def from_npz(cls, path: Path | str) -> "SequenceStore":
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        return cls(arrays)

    def get(self, video_id: str) -> SequenceRecord:
        if video_id not in self._offsets:
            raise KeyError(f"video_id {video_id!r} has no sequence in features_ts.npz")
        start, stop = self._offsets[video_id]
        a = self._arrays
        return SequenceRecord(
            video_id=video_id,
            values=a["X"][start:stop],
            valid_mask=a["valid_mask"][start:stop].astype(bool),
            interp_mask=a["interp_mask"][start:stop].astype(bool),
            timestamps_sec=a["timestamps_sec"][start:stop],
            frame_indices=a["frame_indices"][start:stop],
            phase=a["phase"][start:stop],
            rel_br=a["rel_br"][start:stop],
            feature_names=self.feature_names,
        )

    def contains(self, video_id: str) -> bool:
        return video_id in self._offsets


@dataclass(frozen=True)
class LinkedDataset:
    frame: pd.DataFrame
    sequences: SequenceStore


def _read_unique_csv(path: Path | str, key: str, name: str) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{name} not found: {path}")
    frame = pd.read_csv(path, dtype={"pitch_uid": "string", "video_id": "string", "game_pk": "string", "game_id": "string"})
    if key not in frame.columns:
        raise ValueError(f"{name} missing required key column {key!r}: {path}")
    if frame[key].isna().any() or frame[key].duplicated().any():
        raise ValueError(f"{name} must have non-null unique {key} values")
    frame[key] = frame[key].astype(str)
    return frame


def load_linked_dataset(paths: DataPaths) -> LinkedDataset:
    """Join locked split rows to feature/label tables and key sequences by video_id."""
    manifest = _read_unique_csv(paths.manifest_csv, "pitch_uid", "split manifest")
    validate_split_manifest(manifest)
    scalar = _read_unique_csv(paths.scalar_csv, "pitch_uid", "features_scalar.csv")
    labels = _read_unique_csv(paths.labels_csv, "pitch_uid", "labels_context.csv")
    for name, table in (("scalar", scalar), ("labels", labels)):
        if "video_id" not in table.columns or table["video_id"].isna().any() or table["video_id"].duplicated().any():
            raise ValueError(f"{name} rows need non-null unique video_id values")

    required_manifest = {"split", "pitch_uid", "video_id", "game_pk", "zone_source_raw"}
    if not required_manifest.issubset(manifest.columns):
        raise ValueError(f"manifest missing columns: {sorted(required_manifest - set(manifest.columns))}")
    if manifest["video_id"].isna().any() or manifest["video_id"].astype(str).duplicated().any():
        raise ValueError("video_id must be non-null and unique in the split manifest")
    for name, table in (("scalar", scalar), ("labels", labels)):
        indexed = table.set_index("pitch_uid")
        absent = sorted(set(manifest["pitch_uid"]) - set(indexed.index))
        if absent:
            raise ValueError(f"{name} table is missing {len(absent)} manifest pitches; first missing pitch_uid={absent[0]}")
        matched = indexed.loc[manifest["pitch_uid"].tolist()]
        for key in ("video_id",):
            if not np.array_equal(matched[key].astype(str).to_numpy(), manifest[key].astype(str).to_numpy()):
                raise ValueError(f"{name} {key} does not match split manifest for all pitch_uid values")
        if "game_pk" in matched.columns:
            if not np.array_equal(matched["game_pk"].astype(str).to_numpy(), manifest["game_pk"].astype(str).to_numpy()):
                raise ValueError(f"{name} game_pk does not match split manifest")
        if "game_id" in matched.columns:
            if not np.array_equal(matched["game_id"].astype(str).to_numpy(), manifest["game_pk"].astype(str).to_numpy()):
                raise ValueError(f"{name} game_id does not match split manifest game_pk")
        for key in ("season", "pitch_type"):
            if key in matched.columns and key in manifest.columns:
                if not np.array_equal(matched[key].astype(str).to_numpy(), manifest[key].astype(str).to_numpy()):
                    raise ValueError(f"{name} {key} does not match split manifest")
        if name == "labels" and "zone_source_raw" in matched.columns:
            label_zones = pd.to_numeric(matched["zone_source_raw"], errors="coerce").to_numpy()
            manifest_zones = pd.to_numeric(manifest["zone_source_raw"], errors="coerce").to_numpy()
            if not np.array_equal(label_zones, manifest_zones):
                raise ValueError("labels_context.csv raw zones do not match split manifest")
        if name == "labels" and "field_status" in matched.columns:
            if matched["field_status"].astype(str).str.lower().ne("observed").any():
                raise ValueError("labels_context.csv contains a zone label whose field_status is not observed")

    scalar_keep = scalar.drop(columns=[c for c in ("video_id", "game_id") if c in scalar.columns])
    labels_keep = labels.drop(columns=[c for c in ("video_id", "game_pk", "game_date", "season", "pitch_type", "zone_source_raw", "zone_id") if c in labels.columns])
    frame = manifest.merge(scalar_keep, on="pitch_uid", how="left", validate="one_to_one")
    frame = frame.merge(labels_keep, on="pitch_uid", how="left", validate="one_to_one", suffixes=("", "_label"))
    if frame["pitch_uid"].duplicated().any() or len(frame) != len(manifest):
        raise ValueError("feature joins changed the pitch-level manifest cardinality")
    frame["target"] = map_raw_zones(frame["zone_source_raw"].tolist())
    if "field_status" in frame.columns and frame["field_status"].astype(str).str.lower().ne("observed").any():
        raise ValueError("manifest includes a zone label whose field_status is not observed")

    sequences = SequenceStore.from_npz(paths.sequence_npz)
    missing_sequences = [video for video in frame["video_id"].astype(str) if not sequences.contains(video)]
    if missing_sequences:
        raise ValueError(f"features_ts.npz is missing {len(missing_sequences)} manifest sequences; first video_id={missing_sequences[0]}")
    return LinkedDataset(frame=frame, sequences=sequences)


def join_feature_table(
    frame: pd.DataFrame,
    feature_table_path: Path | str,
    feature_names: list[str],
    *,
    cutoff: str,
) -> pd.DataFrame:
    """Attach a precomputed S/U/T table by pitch_uid and verify all identifiers."""
    path = Path(feature_table_path)
    table = _read_unique_csv(path, "pitch_uid", str(path))
    if "video_id" not in table or table["video_id"].duplicated().any():
        raise ValueError(f"feature table needs unique video_id values: {path}")
    required = {"video_id", *feature_names}
    if not required.issubset(table.columns):
        raise ValueError(f"feature table missing columns: {sorted(required - set(table.columns))}")
    if "cutoff" in table.columns and set(table["cutoff"].dropna().astype(str).unique()) != {str(cutoff)}:
        raise ValueError(f"feature table cutoff does not match requested cutoff {cutoff!r}")
    indexed = table.set_index("pitch_uid")
    ids = frame["pitch_uid"].astype(str).tolist()
    absent = sorted(set(ids) - set(indexed.index))
    if absent:
        raise ValueError(f"feature table is missing {len(absent)} split pitches; first missing pitch_uid={absent[0]}")
    matched = indexed.loc[ids]
    if not np.array_equal(matched["video_id"].astype(str).to_numpy(), frame["video_id"].astype(str).to_numpy()):
        raise ValueError("feature table video_id does not match manifest for all pitch_uid values")
    if "game_id" in matched and not np.array_equal(matched["game_id"].astype(str).to_numpy(), frame["game_pk"].astype(str).to_numpy()):
        raise ValueError("feature table game_id does not match manifest game_pk")
    right = matched[feature_names].reset_index(drop=True)
    left = frame.reset_index(drop=True).copy()
    collisions = set(feature_names) & set(left.columns)
    if collisions:
        left = left.drop(columns=sorted(collisions))
    return pd.concat([left, right], axis=1)

