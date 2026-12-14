"""Prefix-first pose preparation for the retrospective detected-FS cutoff.

Only ``clean.xy_raw`` and ``clean.sc`` are accepted.  Arrays are cropped at FS
before confidence filtering, spike QC, short-gap interpolation, event anchoring,
or normalization.  Full-clip s2/s3 masks, coordinates, scales, and group fallbacks
are deliberately not inputs to this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


ROLE_JOINTS = (
    "glove_shoulder", "throw_shoulder", "glove_elbow", "throw_elbow",
    "glove_wrist", "throw_wrist", "lead_hip", "back_hip", "lead_knee",
    "back_knee", "lead_ankle", "back_ankle",
)
SHOULDERS = (0, 1)
HIPS = (6, 7)
LEAD_KNEE = 8


@dataclass(frozen=True)
class PrefixPose:
    """Reconstructed per-pitch FS prefix; no frames after ``fs_idx`` are kept."""

    normalized_xy: np.ndarray
    valid: np.ndarray
    interpolated: np.ndarray
    timestamps_sec: np.ndarray
    frame_indices: np.ndarray
    fs_idx: int
    pkh_idx: int
    onset_idx: int | None
    pkh_prefix_idx: int
    onset_prefix_idx: int | None
    origin_px: np.ndarray
    scale_px: float
    scale_source: str
    cutoff_frame: int
    cutoff_time_sec: float


def assert_cutoff_mapping(
    timestamps_sec: np.ndarray,
    frame_indices: np.ndarray,
    fs_idx: int,
    *,
    expected_frame: int | float | None = None,
    expected_time_sec: float | None = None,
    fps: float = 30.0,
) -> None:
    """Verify event frame/time against the per-pitch resampled raw arrays."""
    timestamps = np.asarray(timestamps_sec, dtype=np.float64)
    frames = np.asarray(frame_indices)
    if timestamps.ndim != 1 or frames.ndim != 1 or len(timestamps) != len(frames):
        raise ValueError("timestamps_sec and frame_indices must be equal-length vectors")
    if not 0 <= int(fs_idx) < len(timestamps) or int(fs_idx) != fs_idx:
        raise ValueError("fs_idx is not a valid local array index")
    if not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps) > 0):
        raise ValueError("timestamps_sec must be finite and strictly increasing")
    if not np.issubdtype(frames.dtype, np.integer):
        numeric = np.asarray(frames, dtype=np.float64)
        if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
            raise ValueError("frame_indices must contain finite integer frame numbers")
    observed_frame = int(frames[int(fs_idx)])
    if expected_frame is not None:
        if not np.isfinite(float(expected_frame)) or int(expected_frame) != float(expected_frame):
            raise ValueError("event FS frame must be a finite integer")
        if observed_frame != int(expected_frame):
            raise ValueError("FS event frame does not match clean.xy_raw frame_indices")
    if expected_time_sec is not None:
        if not np.isfinite(float(expected_time_sec)):
            raise ValueError("event FS time must be finite")
        if abs(float(timestamps[int(fs_idx)]) - float(expected_time_sec)) > (0.5 / fps + 1e-4):
            raise ValueError("FS event time does not match clean.xy_raw timestamps_sec")


def _torso_length(xy: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-frame shoulder-to-hip distance, available only from valid role joints."""
    shoulder_ok = valid[:, SHOULDERS].all(axis=1)
    hip_ok = valid[:, HIPS].all(axis=1)
    shoulder = np.mean(xy[:, SHOULDERS], axis=1)
    hip = np.mean(xy[:, HIPS], axis=1)
    torso = np.full(len(xy), np.nan, dtype=np.float64)
    ok = shoulder_ok & hip_ok
    torso[ok] = np.linalg.norm(shoulder[ok] - hip[ok], axis=1)
    return torso


def _interpolate_internal_gaps(
    xy: np.ndarray, valid: np.ndarray, timestamps_sec: np.ndarray,
    max_gap_frames: int, max_gap_sec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill short internal gaps using neighbors that are both inside the crop."""
    result = xy.copy()
    result_valid = valid.copy()
    interpolated = np.zeros(valid.shape, dtype=bool)
    n_frames, n_joints = valid.shape
    for joint in range(n_joints):
        missing = ~valid[:, joint]
        edges = np.diff(np.r_[False, missing, False].astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        for start, end in zip(starts, ends):
            gap = int(end - start)
            if start == 0 or end == n_frames or gap > max_gap_frames:
                continue
            left, right = start - 1, end
            if timestamps_sec[right] - timestamps_sec[left] > max_gap_sec:
                continue
            if not valid[left, joint] or not valid[right, joint]:
                continue
            for frame in range(start, end):
                weight = (frame - left) / (right - left)
                result[frame, joint] = result[left, joint] * (1 - weight) + result[right, joint] * weight
                result_valid[frame, joint] = True
                interpolated[frame, joint] = True
    return result, result_valid, interpolated


def prepare_fs_prefix(
    xy_raw: np.ndarray,
    scores: np.ndarray,
    timestamps_sec: np.ndarray,
    frame_indices: np.ndarray,
    fs_idx: int,
    *,
    event_pkh_idx: int,
    event_onset_idx: int | None = None,
    resample_method: str,
    joint_names: tuple[str, ...] | list[str] | np.ndarray,
    throws: str = "R",
    expected_fs_frame: int | float | None = None,
    expected_fs_time_sec: float | None = None,
    fps: float = 30.0,
    confidence_threshold: float = 0.3,
    outlier_torso_fraction: float = 0.3,
    max_gap_frames: int = 2,
    max_gap_sec: float = 0.07,
    stance_sec: float = 0.25,
    stance_valid_fraction: float = 0.8,
    onset_fraction: float = 0.1,
    onset_max_sec: float = 1.0,
    origin_search_frames: int = 2,
) -> PrefixPose:
    """Crop first at FS, then rebuild per-pitch QC, onset/PKH and normalization.

    FS, PKH, and onset indices are accepted only as retrospective event annotations
    from the source event table. The RQ2 handoff explicitly defines the PKH→FS
    window using those full-clip annotations. Their frames are not reused as pose
    values: all coordinates and masks are rebuilt from the cropped raw prefix.
    Existing ``frame_keep``, ``interpolated``, ``xy``, ``xy_unsmoothed``,
    ``torso_px``, ``pose.A``, ``origin_px`` and ``L_source`` are never consulted.
    """
    if str(resample_method) != "decimate_2":
        raise ValueError(f"unsupported resampling provenance: {resample_method!r}")
    if tuple(str(name) for name in joint_names) != ROLE_JOINTS:
        raise ValueError("joint_names do not match the required role-joint order")
    handedness = str(throws).upper()[:1]
    if handedness not in {"R", "L"}:
        raise ValueError("throws must be R or L")

    raw = np.asarray(xy_raw, dtype=np.float64)
    confidence = np.asarray(scores, dtype=np.float64)
    times = np.asarray(timestamps_sec, dtype=np.float64)
    frames = np.asarray(frame_indices)
    if raw.ndim != 3 or raw.shape[1:] != (len(ROLE_JOINTS), 2):
        raise ValueError("xy_raw must have shape (frames, 12, 2)")
    if confidence.shape != raw.shape[:2]:
        raise ValueError("scores must have shape (frames, 12)")
    if len(times) != len(raw) or len(frames) != len(raw):
        raise ValueError("xy_raw, scores, timestamps and frame_indices lengths differ")
    if int(fs_idx) != fs_idx or not 0 <= int(fs_idx) < len(raw):
        raise ValueError("fs_idx is not a valid local array index")
    if not np.isfinite(float(fps)) or fps <= 0:
        raise ValueError("fps must be a finite positive number")

    if int(event_pkh_idx) != event_pkh_idx or not 0 <= int(event_pkh_idx) <= int(fs_idx):
        raise ValueError("source PKH event must be an integer index at or before FS")
    source_onset = None
    if event_onset_idx is not None and np.isfinite(float(event_onset_idx)):
        if int(event_onset_idx) != float(event_onset_idx) or not 0 <= int(event_onset_idx) <= int(event_pkh_idx):
            raise ValueError("source onset event must be an integer index at or before PKH")
        source_onset = int(event_onset_idx)

    stop = int(fs_idx) + 1
    # Crop before any data-dependent mask, scale estimate, interpolation, or QC.
    xy = raw[:stop].copy()
    score_prefix = confidence[:stop].copy()
    time_prefix = times[:stop].copy()
    frame_prefix = frames[:stop].copy()
    assert_cutoff_mapping(
        time_prefix,
        frame_prefix,
        int(fs_idx),
        expected_frame=expected_fs_frame,
        expected_time_sec=expected_fs_time_sec,
        fps=float(fps),
    )
    valid = np.isfinite(xy).all(axis=2) & np.isfinite(score_prefix) & (score_prefix >= confidence_threshold)
    xy[~valid] = np.nan
    torso = _torso_length(xy, valid)
    finite_torso = torso[np.isfinite(torso) & (torso > 0)]
    if len(finite_torso) < max(3, int(round(0.1 * fps))):
        raise ValueError("prefix has insufficient valid torso samples for per-pitch QC")
    qc_scale = float(np.median(finite_torso))

    # A centered spike rule may use both neighbors only after the FS crop exists.
    for joint in range(len(ROLE_JOINTS)):
        for frame in range(1, len(xy) - 1):
            if not (valid[frame - 1, joint] and valid[frame, joint] and valid[frame + 1, joint]):
                continue
            before = np.linalg.norm(xy[frame, joint] - xy[frame - 1, joint])
            after = np.linalg.norm(xy[frame, joint] - xy[frame + 1, joint])
            neighbors = np.linalg.norm(xy[frame - 1, joint] - xy[frame + 1, joint])
            nearest = min(before, after)
            if nearest > outlier_torso_fraction * qc_scale and neighbors < 0.5 * nearest:
                valid[frame, joint] = False
                xy[frame, joint] = np.nan

    xy, valid, interpolated = _interpolate_internal_gaps(
        xy, valid, time_prefix, int(max_gap_frames), float(max_gap_sec)
    )
    torso = _torso_length(xy, valid)
    hip_ok = valid[:, HIPS].all(axis=1)
    shoulder_ok = valid[:, SHOULDERS].all(axis=1)
    knee_ok = valid[:, LEAD_KNEE]
    event_ok = hip_ok & knee_ok & np.isfinite(torso)
    knee_height = np.full(len(xy), np.nan, dtype=np.float64)
    if event_ok.any():
        hip_y = np.mean(xy[:, HIPS, 1], axis=1)
        scale_for_event = float(np.median(torso[event_ok]))
        if scale_for_event <= 0:
            raise ValueError("prefix torso scale is nonpositive")
        knee_height[event_ok] = (hip_y[event_ok] - xy[event_ok, LEAD_KNEE, 1]) / scale_for_event
    pkh_candidates = np.flatnonzero(np.isfinite(knee_height))
    if not len(pkh_candidates):
        raise ValueError("prefix has no valid lead-knee/hip samples for PKH")
    pkh_prefix = int(pkh_candidates[np.argmax(knee_height[pkh_candidates])])

    # Rebuild event candidates from the prefix for a leakage diagnostic only.
    onset_prefix: int | None = None
    pre = knee_height[:pkh_prefix]
    pre_valid = pre[np.isfinite(pre)]
    min_pre = int(round(0.2 * fps))
    if len(pre_valid) >= min_pre and np.isfinite(knee_height[pkh_prefix]):
        baseline = float(np.nanpercentile(pre, 10))
        amplitude = float(knee_height[pkh_prefix] - baseline)
        below = np.flatnonzero(pre < baseline + onset_fraction * amplitude)
        if len(below) and (time_prefix[pkh_prefix] - time_prefix[below[-1]]) <= onset_max_sec:
            onset_prefix = int(below[-1])

    scale_source = "pkh_prefix"
    scale = float("nan")
    if source_onset is not None:
        stance_start = max(0, source_onset - int(round(stance_sec * fps)))
        stance_slice = slice(stance_start, source_onset + 1)
        stance_values = torso[stance_slice]
        stance_valid = np.isfinite(stance_values)
        if len(stance_values) and stance_valid.mean() >= stance_valid_fraction:
            scale = float(np.nanmedian(stance_values))
            scale_source = "stance_prefix"
    if not np.isfinite(scale) or scale <= 0:
        radius = int(round(0.1 * fps))
        source_pkh = int(event_pkh_idx)
        pkh_values = torso[max(0, source_pkh - radius):min(len(torso), source_pkh + radius + 1)]
        pkh_values = pkh_values[np.isfinite(pkh_values) & (pkh_values > 0)]
        if len(pkh_values):
            scale = float(np.median(pkh_values))
            scale_source = "pkh_prefix"
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("prefix has no valid per-pitch normalization scale")

    origin_frame = int(event_pkh_idx)
    if not hip_ok[origin_frame]:
        candidates = [
            index
            for distance in range(1, int(origin_search_frames) + 1)
            for index in (int(event_pkh_idx) - distance, int(event_pkh_idx) + distance)
            if 0 <= index < len(xy) and hip_ok[index]
        ]
        if not candidates:
            raise ValueError("no valid pelvis center at PKH or within the prefix search window")
        origin_frame = candidates[0]
    origin = np.mean(xy[origin_frame, HIPS], axis=0)
    normalized = (xy - origin) / scale
    normalized[..., 1] *= -1
    if handedness == "L":
        normalized[..., 0] *= -1

    valid &= np.isfinite(normalized).all(axis=2)
    normalized[~valid] = np.nan
    return PrefixPose(
        normalized_xy=normalized.astype(np.float32),
        valid=valid,
        interpolated=interpolated,
        timestamps_sec=time_prefix,
        frame_indices=frame_prefix,
        fs_idx=int(fs_idx),
        pkh_idx=int(event_pkh_idx),
        onset_idx=source_onset,
        pkh_prefix_idx=pkh_prefix,
        onset_prefix_idx=onset_prefix,
        origin_px=origin.astype(np.float64),
        scale_px=scale,
        scale_source=scale_source,
        cutoff_frame=int(frame_prefix[-1]),
        cutoff_time_sec=float(time_prefix[-1]),
    )
