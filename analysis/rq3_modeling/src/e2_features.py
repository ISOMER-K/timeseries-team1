"""Prefix-only static, unordered and geometry-change features for E2."""

from __future__ import annotations

import numpy as np


DISTANCE_PAIRS = (
    ("distance_shoulder_width", 0, 1),
    ("distance_hip_width", 6, 7),
    ("distance_glove_upper_arm", 0, 2),
    ("distance_glove_forearm", 2, 4),
    ("distance_throw_upper_arm", 1, 3),
    ("distance_throw_forearm", 3, 5),
    ("distance_lead_thigh", 6, 8),
    ("distance_lead_shank", 8, 10),
    ("distance_back_thigh", 7, 9),
    ("distance_back_shank", 9, 11),
)
ANGLE_TRIPLES = (
    ("angle_glove_elbow", 0, 2, 4),
    ("angle_throw_elbow", 1, 3, 5),
    ("angle_lead_knee", 6, 8, 10),
    ("angle_back_knee", 7, 9, 11),
    ("angle_lead_hip", 0, 6, 8),
    ("angle_back_hip", 1, 7, 9),
)
GEOMETRY_NAMES = tuple(item[0] for item in DISTANCE_PAIRS) + tuple(item[0] for item in ANGLE_TRIPLES) + ("distance_torso",)
SUMMARY_NAMES = ("mean", "std", "min", "max", "q10", "q50", "q90")
GEOMETRY_CHANGE_NAMES = (
    "net_change", "total_absolute_change", "mean_step_change",
    "positive_change_total", "negative_change_total",
)
TIME_RATE_NAMES = ("signed_rate_per_sec", "absolute_rate_per_sec", "positive_rate_per_sec", "negative_rate_per_sec")


def geometry_channels(normalized_xy: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    """Convert prefix-local normalized 2D joints into same-frame angles/distances."""
    xy = np.asarray(normalized_xy, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    if xy.ndim != 3 or xy.shape[1:] != (12, 2) or mask.shape != xy.shape[:2]:
        raise ValueError("normalized_xy and valid must have shapes (frames, 12, 2) and (frames, 12)")
    if not np.isfinite(xy[mask]).all():
        raise ValueError("valid normalized coordinates must be finite")
    values = np.full((len(xy), len(GEOMETRY_NAMES)), np.nan, dtype=np.float64)
    column = 0
    for _, left, right in DISTANCE_PAIRS:
        ok = mask[:, left] & mask[:, right]
        if ok.any():
            delta = xy[:, left] - xy[:, right]
            values[ok, column] = np.linalg.norm(delta[ok], axis=1)
        column += 1
    for _, left, center, right in ANGLE_TRIPLES:
        ok = mask[:, left] & mask[:, center] & mask[:, right]
        if ok.any():
            first = xy[:, left] - xy[:, center]
            second = xy[:, right] - xy[:, center]
            first_norm = np.linalg.norm(first, axis=1)
            second_norm = np.linalg.norm(second, axis=1)
            nonzero = ok & (first_norm > 1e-12) & (second_norm > 1e-12)
            cosine = np.full(len(xy), np.nan, dtype=np.float64)
            cosine[nonzero] = np.sum(first[nonzero] * second[nonzero], axis=1) / (
                first_norm[nonzero] * second_norm[nonzero]
            )
            values[nonzero, column] = np.arccos(np.clip(cosine[nonzero], -1.0, 1.0))
        column += 1
    shoulders_ok = mask[:, (0, 1)].all(axis=1)
    hips_ok = mask[:, (6, 7)].all(axis=1)
    torso_ok = shoulders_ok & hips_ok
    if torso_ok.any():
        shoulder_midpoint = xy[:, (0, 1)].mean(axis=1)
        hip_midpoint = xy[:, (6, 7)].mean(axis=1)
        values[torso_ok, column] = np.linalg.norm(
            shoulder_midpoint[torso_ok] - hip_midpoint[torso_ok], axis=1
        )
    if not np.isfinite(values[~np.isnan(values)]).all():
        raise FloatingPointError("geometry features contain invalid numeric values")
    return values, GEOMETRY_NAMES


def _finite_summary(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {name: float("nan") for name in SUMMARY_NAMES}
    quantiles = np.quantile(finite, [0.1, 0.5, 0.9])
    return {
        "mean": float(finite.mean()),
        "std": float(finite.std()),
        "min": float(finite.min()),
        "max": float(finite.max()),
        "q10": float(quantiles[0]),
        "q50": float(quantiles[1]),
        "q90": float(quantiles[2]),
    }


def _geometry_change(values: np.ndarray) -> dict[str, float]:
    finite_index = np.flatnonzero(np.isfinite(values))
    result = {name: float("nan") for name in GEOMETRY_CHANGE_NAMES}
    if len(finite_index) < 2:
        return result
    first, last = int(finite_index[0]), int(finite_index[-1])
    result["net_change"] = float(values[last] - values[first])
    adjacent = np.isfinite(values[:-1]) & np.isfinite(values[1:])
    if not adjacent.any():
        return result
    delta = np.diff(values)[adjacent]
    result["total_absolute_change"] = float(np.abs(delta).sum())
    result["mean_step_change"] = float(delta.mean())
    result["positive_change_total"] = float(np.maximum(delta, 0.0).sum())
    result["negative_change_total"] = float(np.minimum(delta, 0.0).sum())
    return result


def _time_rate(values: np.ndarray, times: np.ndarray) -> dict[str, float]:
    result = {name: float("nan") for name in TIME_RATE_NAMES}
    finite_index = np.flatnonzero(np.isfinite(values))
    if len(finite_index) < 2:
        return result
    first, last = int(finite_index[0]), int(finite_index[-1])
    elapsed_total = float(times[last] - times[first])
    if elapsed_total <= 0:
        raise ValueError("prefix timestamps must strictly increase within the PKH-to-FS window")
    result["signed_rate_per_sec"] = float((values[last] - values[first]) / elapsed_total)
    adjacent = np.isfinite(values[:-1]) & np.isfinite(values[1:])
    delta_t = np.diff(times)
    adjacent &= delta_t > 0
    if not adjacent.any():
        return result
    delta = np.diff(values)[adjacent]
    elapsed = float(delta_t[adjacent].sum())
    if elapsed <= 0:
        raise ValueError("valid geometry time deltas must have positive total duration")
    result["absolute_rate_per_sec"] = float(np.abs(delta).sum() / elapsed)
    result["positive_rate_per_sec"] = float(np.maximum(delta, 0.0).sum() / elapsed)
    result["negative_rate_per_sec"] = float(np.minimum(delta, 0.0).sum() / elapsed)
    return result


def extract_sut_features(prefix, duration_sec: float) -> dict[str, dict[str, float]]:
    """Build S, U, T_geometry, U+duration and T_full from the PKH→FS window.

    The prefix is already rebuilt after cropping at detected FS. Features only
    use source-PKH-to-FS frames. T_geometry is expressed per observed step and
    has no explicit duration or seconds-based rate; only T_full contains rates
    derived from timestamps.
    """
    xy = np.asarray(prefix.normalized_xy, dtype=np.float64)
    valid = np.asarray(prefix.valid, dtype=bool)
    times = np.asarray(prefix.timestamps_sec, dtype=np.float64)
    start = int(prefix.pkh_idx)
    stop = int(prefix.fs_idx)
    duration = float(duration_sec)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("E2 requires a positive source PKH-to-FS duration")
    if not 0 <= start <= stop < len(xy) or len(times) != len(xy):
        raise ValueError("prefix event indices or timestamp vector are invalid")
    window_xy = xy[start:stop + 1]
    window_valid = valid[start:stop + 1]
    window_times = times[start:stop + 1]
    if not np.isfinite(window_times).all() or not np.all(np.diff(window_times) > 0):
        raise ValueError("PKH-to-FS timestamps must be finite and strictly increasing")
    frame_values, names = geometry_channels(window_xy, window_valid)
    fs_values, _ = geometry_channels(xy[stop:stop + 1], valid[stop:stop + 1])
    static = {name: float(fs_values[0, index]) for index, name in enumerate(names)}
    unordered: dict[str, float] = {}
    temporal: dict[str, float] = {}
    time_rates: dict[str, float] = {}
    for index, name in enumerate(names):
        for summary_name, value in _finite_summary(frame_values[:, index]).items():
            unordered[f"{summary_name}_{name}"] = value
        for statistic, value in _geometry_change(frame_values[:, index]).items():
            temporal[f"{statistic}_{name}"] = value
        for statistic, value in _time_rate(frame_values[:, index], window_times).items():
            time_rates[f"{statistic}_{name}"] = value
    unordered_duration = unordered | {"duration_sec": duration}
    full_temporal = unordered | temporal | time_rates | {"duration_sec": duration}
    return {
        "S": static,
        "U": unordered,
        "T_geometry": temporal,
        "U_duration": unordered_duration,
        "T_full": full_temporal,
    }
