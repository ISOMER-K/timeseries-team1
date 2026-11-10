"""Train-fitted preparation of original-time RQ3 geometry sequences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

from dtw_prefix import transform_sequence_preprocessor


@dataclass(frozen=True)
class RealtimePreprocessor:
    """Train-only scaling/imputation for continuous R sequence channels."""

    center: np.ndarray
    scale: np.ndarray
    max_length: int
    include_time_features: bool
    geometry_channel_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    training_pitch_ids: tuple[str, ...]
    training_game_ids: tuple[str, ...]
    fit_scope: Mapping[str, object]

    @property
    def feature_names(self) -> tuple[str, ...]:
        geometry = self.geometry_channel_names
        joints = self.joint_names
        time_names = ("elapsed_seconds", "delta_t_seconds") if self.include_time_features else ()
        return (
            *geometry,
            *time_names,
            *(f"valid:{name}" for name in joints),
            *(f"interpolated:{name}" for name in joints),
            *(f"geometry_observed:{name}" for name in geometry),
            "padding_mask",
        )


def _sequence_arrays(record: Mapping, *, geometry_channels: int | None = None, joint_channels: int | None = None):
    geometry = np.asarray(record.get("geometry"), dtype=np.float64)
    elapsed = np.asarray(record.get("realtime_elapsed_seconds"), dtype=np.float64)
    delta_t = np.asarray(record.get("delta_t_seconds"), dtype=np.float64)
    timestamps = np.asarray(record.get("timestamps_sec"), dtype=np.float64)
    valid = np.asarray(record.get("joint_valid_mask"), dtype=bool)
    interpolated = np.asarray(record.get("joint_interpolated_mask"), dtype=bool)
    if geometry.ndim != 2 or not len(geometry) or (geometry_channels is not None and geometry.shape[1] != geometry_channels):
        raise ValueError("R geometry must be a non-empty frame-by-channel matrix with a stable channel count")
    if np.isinf(geometry).any() or not np.isfinite(geometry).any():
        raise ValueError("R geometry may contain NaNs but not infinities or a wholly missing sequence")
    length = len(geometry)
    if any(vector.shape != (length,) for vector in (elapsed, delta_t, timestamps)):
        raise ValueError("R timestamps, elapsed, and delta_t must match the unpadded geometry frames")
    if valid.ndim != 2 or valid.shape[0] != length or (joint_channels is not None and valid.shape[1] != joint_channels):
        raise ValueError("R per-joint valid mask has an inconsistent shape")
    if interpolated.shape != valid.shape or np.any(interpolated & ~valid):
        raise ValueError("R interpolated mask must be a subset of the valid-joint mask")
    if not np.isfinite(elapsed).all() or not np.isfinite(delta_t).all() or not np.isfinite(timestamps).all():
        raise ValueError("R time channels must be finite before padding")
    if abs(float(elapsed[0])) > 1e-8 or np.any(np.diff(elapsed) <= 0):
        raise ValueError("R elapsed_seconds must start at PKH and increase strictly")
    if np.any(delta_t < 0) or abs(float(delta_t[0])) > 1e-8:
        raise ValueError("R delta_t_seconds must be nonnegative and start at zero")
    if not np.allclose(delta_t[1:], np.diff(timestamps), rtol=0, atol=1e-8):
        raise ValueError("R delta_t_seconds must preserve original timestamp differences")
    if not np.allclose(np.diff(elapsed), np.diff(timestamps), rtol=0, atol=1e-8):
        raise ValueError("R elapsed_seconds must preserve the original time axis relative to PKH")
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("R timestamps_sec must be strictly increasing")
    names = tuple(str(value) for value in record.get("channel_names", ()))
    if names and len(names) != geometry.shape[1]:
        raise ValueError("R geometry channel names do not match the data")
    joints = tuple(str(value) for value in record.get("joint_names", ()))
    if joints and len(joints) != valid.shape[1]:
        raise ValueError("R joint names do not match the masks")
    return geometry, elapsed, delta_t, valid, interpolated, names, joints


def fit_train_realtime_preprocessor(
    train_records: Iterable[Mapping],
    *,
    max_length: int = 32,
    include_time_features: bool = True,
) -> RealtimePreprocessor:
    """Fit robust continuous-channel scaling using Train frames only."""
    rows = tuple(train_records)
    if not rows or any(str(row.get("split", "")).lower() != "train" for row in rows):
        raise ValueError("R preprocessing requires Train-only records")
    pitch_ids = tuple(str(row.get("pitch_uid", "")) for row in rows)
    game_ids = tuple(str(row.get("game_pk", "")) for row in rows)
    if any(not value for value in pitch_ids + game_ids):
        raise ValueError("R Train records require pitch_uid and game_pk")
    if len(pitch_ids) != len(set(pitch_ids)):
        raise ValueError("R Train records contain duplicate pitch_uid")
    if max_length < 1:
        raise ValueError("R fixed maximum sequence length must be positive")
    first = _sequence_arrays(rows[0])
    channel_names, joint_names = first[5], first[6]
    geometry_channels, joint_channels = first[0].shape[1], first[3].shape[1]
    if not channel_names:
        channel_names = tuple(f"geometry_{index:02d}" for index in range(geometry_channels))
    if not joint_names:
        joint_names = tuple(f"joint_{index:02d}" for index in range(joint_channels))
    continuous = []
    for record in rows:
        geometry, elapsed, delta_t, valid, interpolated, names, joints = _sequence_arrays(
            record, geometry_channels=geometry_channels, joint_channels=joint_channels,
        )
        if len(geometry) > max_length:
            raise ValueError("R sequence exceeds the predeclared padded maximum length")
        if names and names != channel_names:
            raise ValueError("R Train geometry channel names differ")
        if joints and joints != joint_names:
            raise ValueError("R Train role-joint order differs")
        continuous.append(
            np.column_stack((geometry, elapsed, delta_t))
            if include_time_features else geometry
        )
    stacked = np.concatenate(continuous, axis=0)
    if not np.isfinite(stacked[:, :geometry_channels]).any(axis=0).all():
        raise ValueError("R Train-only scaler has a geometry channel with no observed values")
    center = np.nanmedian(stacked, axis=0)
    quantile = np.nanquantile(stacked, [0.25, 0.75], axis=0)
    scale = quantile[1] - quantile[0]
    scale[~np.isfinite(scale) | (scale <= 1e-8)] = 1.0
    if not np.isfinite(center).all() or not np.isfinite(scale).all():
        raise ValueError("R Train-only scaler produced non-finite values")
    center.setflags(write=False)
    scale.setflags(write=False)
    return RealtimePreprocessor(
        center=center,
        scale=scale,
        max_length=max_length,
        include_time_features=include_time_features,
        geometry_channel_names=channel_names,
        joint_names=joint_names,
        training_pitch_ids=pitch_ids,
        training_game_ids=tuple(sorted(set(game_ids))),
        fit_scope={
            "split": "train",
            "training_pitch_count": len(rows),
            "training_game_count": len(set(game_ids)),
            "continuous_channel_fit": "Train frame median/IQR, geometry plus source elapsed_seconds/delta_t_seconds" if include_time_features else "Train frame median/IQR, geometry only; timing channels excluded",
            "missing_geometry": "Train medians impute NaN per geometry channel before scaling",
            "mask_channels": "unscaled binary valid/interpolated/geometry-observed/padding masks",
            "max_length": max_length,
            "evaluation_values_used": False,
        },
    )


def transform_realtime_sequence(preprocessor: RealtimePreprocessor, record: Mapping):
    """Build fixed padded R tensors while preserving source time and masks."""
    if str(record.get("split", "")).lower() not in {"train", "validation", "test"}:
        raise ValueError("R E4 transformation requires a recognized split record")
    geometry, elapsed, delta_t, valid, interpolated, names, joints = _sequence_arrays(
        record,
        geometry_channels=len(preprocessor.geometry_channel_names),
        joint_channels=len(preprocessor.joint_names),
    )
    if names and names != preprocessor.geometry_channel_names:
        raise ValueError("R geometry feature order differs from its Train preprocessor")
    if joints and joints != preprocessor.joint_names:
        raise ValueError("R role-joint order differs from its Train preprocessor")
    length = len(geometry)
    if length > preprocessor.max_length:
        raise ValueError("R sequence exceeds the predeclared padded maximum length")
    continuous = (
        np.column_stack((geometry, elapsed, delta_t))
        if preprocessor.include_time_features else geometry
    )
    filled = np.where(np.isfinite(continuous), continuous, preprocessor.center)
    scaled = (filled - preprocessor.center) / preprocessor.scale
    geometry_observed = np.isfinite(geometry).astype(np.float32)
    features = np.column_stack((
        scaled,
        valid.astype(np.float32),
        interpolated.astype(np.float32),
        geometry_observed,
        np.ones(length, dtype=np.float32),
    ))
    padded = np.zeros((preprocessor.max_length, features.shape[1]), dtype=np.float32)
    padded[:length] = features.astype(np.float32)
    frame_mask = np.zeros(preprocessor.max_length, dtype=bool)
    frame_mask[:length] = True
    if not np.isfinite(padded).all():
        raise FloatingPointError("R Train-fitted preprocessing produced non-finite values")
    if features.shape[1] != len(preprocessor.feature_names):
        raise RuntimeError("R feature channel name count differs from the constructed tensor")
    return {"features": padded, "frame_mask": frame_mask, "length": length}


def build_matched_d_sequence(sequence_preprocessor, aligned: Mapping, source_record: Mapping):
    """Add raw per-joint masks to a Train-scaled D alignment for matched R comparison."""
    if str(source_record.get("split", "")).lower() not in {"train", "validation", "test"}:
        raise ValueError("matched D model input requires a recognized split record")
    geometry = np.asarray(aligned.get("geometry"), dtype=np.float64)
    path = np.asarray(aligned.get("path"), dtype=np.int64)
    if geometry.ndim != 2 or geometry.shape[1] != len(sequence_preprocessor.center):
        raise ValueError("matched D geometry has an invalid shape")
    if geometry.ndim != 2 or path.ndim != 2 or path.shape[1] != 2:
        raise ValueError("matched D input requires geometry and a valid fitted path")
    raw_valid = np.asarray(source_record.get("joint_valid_mask"), dtype=bool)
    raw_interpolated = np.asarray(source_record.get("joint_interpolated_mask"), dtype=bool)
    if raw_valid.shape != raw_interpolated.shape or raw_valid.ndim != 2:
        raise ValueError("matched D requires per-joint valid/interpolated source masks")
    length = len(geometry)
    joint_names = tuple(str(value) for value in source_record.get("joint_names", ()))
    if not joint_names:
        joint_names = tuple(f"joint_{index:02d}" for index in range(raw_valid.shape[1]))
    valid = np.zeros((length, raw_valid.shape[1]), dtype=bool)
    interpolated = np.zeros_like(valid)
    for template_index in range(length):
        source_indices = path[path[:, 0] == template_index, 1]
        if not len(source_indices) or np.any(source_indices >= len(raw_valid)):
            raise ValueError("matched D path cannot map to the raw prefix masks")
        valid[template_index] = raw_valid[source_indices].any(axis=0)
        interpolated[template_index] = raw_interpolated[source_indices].any(axis=0)
    scaled_geometry = np.asarray(
        transform_sequence_preprocessor(sequence_preprocessor, aligned), dtype=np.float32,
    )
    geometry_observed = np.isfinite(geometry).astype(np.float32)
    padding = np.ones((length, 1), dtype=np.float32)
    features = np.column_stack((
        scaled_geometry,
        valid.astype(np.float32),
        interpolated.astype(np.float32),
        geometry_observed,
        padding,
    ))
    if not np.isfinite(features).all():
        raise FloatingPointError("matched D feature construction produced non-finite values")
    return {"features": features, "frame_mask": np.ones(length, dtype=bool), "length": length}


def transform_realtime_records(preprocessor: RealtimePreprocessor, records: Iterable[Mapping]):
    """Stack Train or Validation prefixes into fixed padded model arrays."""
    rows = tuple(records)
    if not rows:
        raise ValueError("R model input requires at least one prefix")
    transformed = [transform_realtime_sequence(preprocessor, row) for row in rows]
    return (
        np.stack([row["features"] for row in transformed]),
        np.stack([row["frame_mask"] for row in transformed]),
        np.asarray([row["length"] for row in transformed], dtype=np.int64),
    )
