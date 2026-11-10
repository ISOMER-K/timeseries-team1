"""Train-fitted, shared-mask preparation for original-time R and keypoint K."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

from prefix_data import ROLE_JOINTS


MAX_SEQUENCE_LENGTH = 32
TIME_CHANNELS = ("elapsed_seconds", "delta_t_seconds")


@dataclass(frozen=True)
class E5Preprocessor:
    representation: str
    include_time_features: bool
    center: np.ndarray
    scale: np.ndarray
    max_length: int
    continuous_names: tuple[str, ...]
    geometry_channel_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    training_pitch_ids: tuple[str, ...]
    training_game_ids: tuple[str, ...]
    fit_scope: Mapping[str, object]

    @property
    def feature_names(self) -> tuple[str, ...]:
        return (
            *self.continuous_names,
            *(f"valid:{joint}" for joint in self.joint_names),
            *(f"interpolated:{joint}" for joint in self.joint_names),
            *(f"observed:{joint}" for joint in self.joint_names),
            *(f"confidence_observed:{joint}" for joint in self.joint_names),
            "padding_mask",
        )


def _record_arrays(record: Mapping):
    geometry = np.asarray(record.get("geometry"), dtype=np.float64)
    keypoints = np.asarray(record.get("keypoints_normalized_xy"), dtype=np.float64)
    confidence = np.asarray(record.get("joint_confidence"), dtype=np.float64)
    valid = np.asarray(record.get("joint_valid_mask"), dtype=bool)
    interpolated = np.asarray(record.get("joint_interpolated_mask"), dtype=bool)
    observed = np.asarray(record.get("joint_observed_mask"), dtype=bool)
    confidence_observed = np.asarray(record.get("confidence_observed_mask"), dtype=bool)
    elapsed = np.asarray(record.get("realtime_elapsed_seconds"), dtype=np.float64)
    delta_t = np.asarray(record.get("delta_t_seconds"), dtype=np.float64)
    timestamps = np.asarray(record.get("timestamps_sec"), dtype=np.float64)
    if geometry.ndim != 2 or not len(geometry) or geometry.shape[1] == 0:
        raise ValueError("E5 R geometry must be a non-empty frame-by-channel matrix")
    if np.isinf(geometry).any() or not np.isfinite(geometry).any(axis=0).all():
        raise ValueError("E5 R geometry may contain NaNs but no infinities or wholly missing channels")
    length = len(geometry)
    if keypoints.shape != (length, len(ROLE_JOINTS), 2):
        raise ValueError("E5 K coordinates must preserve the 12 role joints and the R time axis")
    if np.isinf(keypoints).any():
        raise ValueError("E5 K normalized coordinates may contain NaNs but not infinities")
    expected_mask_shape = (length, len(ROLE_JOINTS))
    if any(mask.shape != expected_mask_shape for mask in (confidence, valid, interpolated, observed, confidence_observed)):
        raise ValueError("E5 confidence and joint masks must be frame-by-role-joint matrices")
    if np.isinf(confidence).any():
        raise ValueError("E5 source confidence may contain NaNs but not infinities")
    if np.any(interpolated & ~valid):
        raise ValueError("E5 interpolated mask must be a subset of post-QC valid mask")
    if np.any(observed & ~confidence_observed):
        raise ValueError("E5 source-observed mask must be a subset of confidence-observed mask")
    if any(vector.shape != (length,) for vector in (elapsed, delta_t, timestamps)):
        raise ValueError("E5 original elapsed/delta-t/timestamp channels must match the prefix frames")
    if not all(np.isfinite(vector).all() for vector in (elapsed, delta_t, timestamps)):
        raise ValueError("E5 original time channels must be finite")
    if abs(float(elapsed[0])) > 1e-8 or abs(float(delta_t[0])) > 1e-8:
        raise ValueError("E5 elapsed and delta_t must begin at PKH with delta_t zero")
    if np.any(np.diff(timestamps) <= 0) or np.any(np.diff(elapsed) <= 0) or np.any(delta_t < 0):
        raise ValueError("E5 original time must be strictly increasing with nonnegative delta_t")
    if not np.allclose(delta_t[1:], np.diff(timestamps), rtol=0, atol=1e-8):
        raise ValueError("E5 delta_t does not preserve source timestamps")
    if not np.allclose(np.diff(elapsed), np.diff(timestamps), rtol=0, atol=1e-8):
        raise ValueError("E5 elapsed does not preserve source timestamps")
    names = tuple(str(value) for value in record.get("channel_names", ()))
    if names and len(names) != geometry.shape[1]:
        raise ValueError("E5 geometry channel names do not match R features")
    joints = tuple(str(value) for value in record.get("joint_names", ()))
    if joints != ROLE_JOINTS:
        raise ValueError("E5 K features require the verified role-joint order")
    if not np.array_equal(valid.shape, observed.shape):
        raise ValueError("E5 joint masks differ in shape")
    return geometry, keypoints, confidence, valid, interpolated, observed, confidence_observed, elapsed, delta_t, timestamps, names, joints


def _continuous(record: Mapping, representation: str, include_time_features: bool):
    arrays = _record_arrays(record)
    geometry, keypoints, confidence, _, _, _, _, elapsed, delta_t, _, names, joints = arrays
    pose = geometry if representation == "R" else keypoints.reshape(len(keypoints), -1)
    pose_names = names if representation == "R" else tuple(
        f"{joint}:{axis}" for joint in joints for axis in ("x", "y")
    )
    if not pose_names:
        pose_names = tuple(f"geometry_{index:02d}" for index in range(pose.shape[1]))
    blocks = [pose]
    continuous_names = list(pose_names)
    if include_time_features:
        blocks.append(np.column_stack((elapsed, delta_t)))
        continuous_names.extend(TIME_CHANNELS)
    blocks.append(confidence)
    continuous_names.extend(f"confidence:{joint}" for joint in joints)
    return np.column_stack(blocks), tuple(continuous_names), arrays


def fit_train_e5_preprocessor(
    train_records: Iterable[Mapping],
    *,
    representation: str,
    include_time_features: bool,
    max_length: int = MAX_SEQUENCE_LENGTH,
) -> E5Preprocessor:
    """Fit median/IQR continuous imputation and scaling on Train frames only."""
    if representation not in {"R", "K"}:
        raise ValueError("E5 representation must be R or K")
    rows = tuple(train_records)
    if not rows or any(str(row.get("split", "")).lower() != "train" for row in rows):
        raise ValueError("E5 preprocessing requires Train-only records")
    if max_length < 1:
        raise ValueError("E5 maximum sequence length must be positive")
    pitch_ids = tuple(str(row.get("pitch_uid", "")) for row in rows)
    game_ids = tuple(str(row.get("game_pk", "")) for row in rows)
    if any(not value for value in pitch_ids + game_ids) or len(pitch_ids) != len(set(pitch_ids)):
        raise ValueError("E5 Train records require unique pitch IDs and nonempty game IDs")
    first_continuous, names, first_arrays = _continuous(rows[0], representation, include_time_features)
    joint_names = first_arrays[-1]
    geometry_names = first_arrays[-2] or tuple(f"geometry_{index:02d}" for index in range(first_arrays[0].shape[1]))
    stacked = []
    for row in rows:
        values, current_names, arrays = _continuous(row, representation, include_time_features)
        if current_names != names or arrays[-1] != joint_names:
            raise ValueError("E5 Train channel or role-joint ordering differs across pitches")
        if len(values) > max_length:
            raise ValueError("E5 prefix exceeds the predeclared padded maximum; no truncation is allowed")
        stacked.append(values)
    train_values = np.concatenate(stacked, axis=0)
    if not np.isfinite(train_values).any(axis=0).all():
        raise ValueError("E5 Train-only continuous scaler has a channel with no finite values")
    center = np.nanmedian(train_values, axis=0)
    quantiles = np.nanquantile(train_values, [0.25, 0.75], axis=0)
    scale = quantiles[1] - quantiles[0]
    scale[~np.isfinite(scale) | (scale <= 1e-8)] = 1.0
    if not np.isfinite(center).all() or not np.isfinite(scale).all():
        raise ValueError("E5 Train-only scaler produced non-finite center or scale")
    center.setflags(write=False)
    scale.setflags(write=False)
    return E5Preprocessor(
        representation=representation,
        include_time_features=bool(include_time_features),
        center=center,
        scale=scale,
        max_length=max_length,
        continuous_names=names,
        geometry_channel_names=geometry_names,
        joint_names=joint_names,
        training_pitch_ids=pitch_ids,
        training_game_ids=tuple(sorted(set(game_ids))),
        fit_scope={
            "split": "train",
            "training_pitch_count": len(pitch_ids),
            "training_game_count": len(set(game_ids)),
            "continuous_scaling": "Train frame median/IQR; NaNs imputed with Train medians",
            "feature_scope": "R geometry or K prefix-normalized xy_raw-derived A-style coordinates; source confidence; optional original elapsed/delta_t",
            "evaluation_values_used": False,
            "max_length": max_length,
        },
    )


def transform_e5_sequence(preprocessor: E5Preprocessor, record: Mapping) -> dict:
    """Transform one Train/Validation prefix without warping its original time axis."""
    split = str(record.get("split", "")).lower()
    if split not in {"train", "validation", "test"}:
        raise ValueError("E5 transformation requires a recognized split record")
    continuous, names, arrays = _continuous(record, preprocessor.representation, preprocessor.include_time_features)
    if names != preprocessor.continuous_names or arrays[-1] != preprocessor.joint_names:
        raise ValueError("E5 evaluation channels or role-joint order differ from Train")
    geometry, keypoints, confidence, valid, interpolated, observed, confidence_observed, *_ = arrays
    length = len(continuous)
    if length > preprocessor.max_length:
        raise ValueError("E5 prefix exceeds the predeclared padded maximum; no truncation is allowed")
    filled = np.where(np.isfinite(continuous), continuous, preprocessor.center)
    scaled = (filled - preprocessor.center) / preprocessor.scale
    features = np.column_stack((
        scaled,
        valid.astype(np.float32),
        interpolated.astype(np.float32),
        observed.astype(np.float32),
        confidence_observed.astype(np.float32),
        np.ones(length, dtype=np.float32),
    )).astype(np.float32)
    padded = np.zeros((preprocessor.max_length, features.shape[1]), dtype=np.float32)
    padded[:length] = features
    frame_mask = np.zeros(preprocessor.max_length, dtype=bool)
    frame_mask[:length] = True
    if not np.isfinite(padded).all() or features.shape[1] != len(preprocessor.feature_names):
        raise FloatingPointError("E5 transformation produced a non-finite or misnamed tensor")
    return {
        "features": padded,
        "frame_mask": frame_mask,
        "length": length,
        "elapsed_seconds": arrays[7].copy(),
        "delta_t_seconds": arrays[8].copy(),
        "joint_valid_mask": valid.copy(),
        "joint_interpolated_mask": interpolated.copy(),
        "joint_observed_mask": observed.copy(),
        "confidence_observed_mask": confidence_observed.copy(),
    }


def transform_e5_records(preprocessor: E5Preprocessor, records: Iterable[Mapping]):
    rows = tuple(records)
    if not rows:
        raise ValueError("E5 transformation requires at least one record")
    transformed = [transform_e5_sequence(preprocessor, row) for row in rows]
    return (
        np.stack([row["features"] for row in transformed]),
        np.stack([row["frame_mask"] for row in transformed]),
        np.asarray([row["length"] for row in transformed], dtype=np.int64),
    )
