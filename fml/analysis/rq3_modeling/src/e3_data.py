"""Build PKH-to-detected-FS geometry sequences for E3 without using Test labels."""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from e1_data import E1Data
from e2_data import EVENT_REL, RUN_REL, _number, _read_events, _sha256
from e2_features import geometry_channels
from prefix_data import ROLE_JOINTS, prepare_fs_prefix


@dataclass(frozen=True)
class E3Data:
    records: tuple[dict, ...]
    input_hashes: tuple[dict, ...]
    n_no_fs_excluded: int
    no_fs_excluded_by_split: dict[str, int]
    test_target_values_parsed: int = 0


def build_prefix_geometry_sequence(
    xy_raw: np.ndarray,
    scores: np.ndarray,
    timestamps_sec: np.ndarray,
    frame_indices: np.ndarray,
    *,
    metadata: Mapping,
    event_pkh_idx: int,
    fs_idx: int,
    event_onset_idx: int | None,
    duration_sec: float,
    fps: float,
    resample_method: str,
    joint_names: tuple[str, ...] | list[str] | np.ndarray = ROLE_JOINTS,
    throws: str = "R",
    confidence_threshold: float = 0.3,
    expected_fs_frame: int | float | None = None,
    expected_fs_time_sec: float | None = None,
    source_pkh_time_sec: float | None = None,
) -> dict:
    """Crop at FS before pose QC, normalization, geometry and DTW sequence use."""
    required = ("pitch_uid", "video_id", "game_pk", "split")
    if any(not str(metadata.get(field, "")) for field in required):
        raise ValueError("E3 sequence metadata requires pitch_uid, video_id, game_pk, and split")
    split = str(metadata["split"]).lower()
    if split not in {"train", "validation", "test"}:
        raise ValueError("E3 prefix metadata must identify Train, Validation, or Test")
    raw_times = np.asarray(timestamps_sec, dtype=np.float64)
    pkh = int(event_pkh_idx)
    fs = int(fs_idx)
    duration = float(duration_sec)
    if pkh != event_pkh_idx or fs != fs_idx or not 0 <= pkh < fs < len(raw_times):
        raise ValueError("E3 requires ordered source PKH and detected-FS indices")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("E3 source PKH-to-FS duration must be finite and positive")
    pkh_time = float(raw_times[pkh]) if source_pkh_time_sec is None else float(source_pkh_time_sec)
    if not np.isfinite(pkh_time):
        raise ValueError("E3 source PKH time must be finite")
    raw_elapsed = raw_times[pkh:fs + 1] - pkh_time
    if not np.isfinite(raw_elapsed).all() or not np.all(np.diff(raw_elapsed) > 0):
        raise ValueError("E3 source prefix timestamps must be finite and strictly increasing")
    if abs(float(raw_elapsed[-1]) - duration) > 0.5 / float(fps) + 1e-4:
        raise ValueError("E3 source event duration differs from the original timestamp mapping")
    # Snap the last sample to the source event timestamp; event labels are allowed
    # only as retrospective cutoff metadata, while pose values remain crop-first.
    elapsed = raw_elapsed.copy()
    elapsed[0] = 0.0
    elapsed[-1] = duration

    prefix = prepare_fs_prefix(
        xy_raw,
        scores,
        raw_times,
        frame_indices,
        fs,
        event_pkh_idx=pkh,
        event_onset_idx=event_onset_idx,
        resample_method=resample_method,
        joint_names=joint_names,
        throws=throws,
        confidence_threshold=confidence_threshold,
        expected_fs_frame=expected_fs_frame,
        expected_fs_time_sec=expected_fs_time_sec,
        fps=float(fps),
    )
    frame_geometry, channel_names = geometry_channels(prefix.normalized_xy, prefix.valid)
    geometry = frame_geometry[pkh:fs + 1]
    if len(geometry) != len(elapsed):
        raise ValueError("E3 PKH-to-FS geometry and original timestamp lengths differ")
    if not np.isfinite(geometry[np.isfinite(geometry)]).all():
        raise ValueError("E3 geometry contains invalid numeric values")
    result = {
        "pitch_uid": str(metadata["pitch_uid"]),
        "video_id": str(metadata["video_id"]),
        "game_pk": str(metadata["game_pk"]),
        "split": split,
        "geometry": geometry.astype(np.float32),
        "elapsed_seconds": elapsed.astype(np.float64),
        "realtime_elapsed_seconds": (prefix.timestamps_sec[pkh:fs + 1] - prefix.timestamps_sec[pkh]).astype(np.float64),
        "timestamps_sec": prefix.timestamps_sec[pkh:fs + 1].astype(np.float64),
        "delta_t_seconds": np.r_[0.0, np.diff(prefix.timestamps_sec[pkh:fs + 1])].astype(np.float64),
        "joint_valid_mask": prefix.valid[pkh:fs + 1].astype(bool),
        "joint_interpolated_mask": prefix.interpolated[pkh:fs + 1].astype(bool),
        "keypoints_normalized_xy": prefix.normalized_xy[pkh:fs + 1].astype(np.float32),
        "joint_confidence": np.asarray(scores, dtype=np.float32)[pkh:fs + 1].copy(),
        "joint_observed_mask": (
            np.isfinite(np.asarray(xy_raw, dtype=np.float64)[pkh:fs + 1]).all(axis=2)
            & np.isfinite(np.asarray(scores, dtype=np.float64)[pkh:fs + 1])
            & (np.asarray(scores, dtype=np.float64)[pkh:fs + 1] >= float(confidence_threshold))
        ),
        "confidence_observed_mask": np.isfinite(np.asarray(scores, dtype=np.float64)[pkh:fs + 1]),
        "joint_names": tuple(joint_names),
        "duration_sec": duration,
        "channel_names": channel_names,
        "source_pkh_idx": pkh,
        "source_fs_idx": fs,
        "prefix_length": fs - pkh + 1,
        "prefix_scale_source": prefix.scale_source,
        "source_pkh_time_sec": pkh_time,
        "source_fs_time_sec": pkh_time + duration,
    }
    return result


def load_e3_sequences(delivery_root: Path, e1_data: E1Data) -> E3Data:
    """Reconstruct Train/Validation geometry from raw xy/sc after FS cropping."""
    if e1_data.test_target_values_parsed != 0:
        raise ValueError("E3 cannot load data after any Test target values were parsed")
    if any(record.get("split") not in {"train", "validation"} for record in e1_data.records):
        raise ValueError("E1 records supplied to E3 must contain Train/Validation only")
    delivery = Path(delivery_root)
    run_root = delivery / RUN_REL
    event_path = run_root / EVENT_REL.name
    eligible = [record for record in e1_data.records if record.get("duration_sec") is not None]
    wanted = {str(record["pitch_uid"]) for record in eligible}
    events = _read_events(event_path, wanted)
    records: list[dict] = []
    input_hashes: list[dict] = []
    for base in eligible:
        pitch_uid = str(base["pitch_uid"])
        event = events[pitch_uid]
        if event["video_id"] != base["video_id"] or event["game_id"] != str(base["game_pk"]):
            raise ValueError(f"E3 event video/game join differs from split membership for {pitch_uid}")
        pkh = _number(event["pkh_idx"], field="pkh_idx", pitch_uid=pitch_uid)
        fs = _number(event["fs_idx"], field="fs_idx", pitch_uid=pitch_uid)
        pkh_frame = _number(event["pkh_frame"], field="pkh_frame", pitch_uid=pitch_uid)
        fs_frame = _number(event["fs_frame"], field="fs_frame", pitch_uid=pitch_uid)
        t_pkh = _number(event["t_pkh"], field="t_pkh", pitch_uid=pitch_uid)
        t_fs = _number(event["t_fs"], field="t_fs", pitch_uid=pitch_uid)
        onset = _number(event["onset_idx"], field="onset_idx", pitch_uid=pitch_uid)
        if None in (pkh, fs, pkh_frame, fs_frame, t_pkh, t_fs):
            raise ValueError(f"E3 source PKH/FS mapping is incomplete for {pitch_uid}")
        if any(int(value) != value for value in (pkh, fs, pkh_frame, fs_frame)):
            raise ValueError(f"E3 source PKH/FS index or frame is not integer-valued for {pitch_uid}")
        duration = float(t_fs - t_pkh)
        if pkh < 0 or fs <= pkh or duration <= 0:
            raise ValueError(f"E3 source PKH/FS ordering or duration is invalid for {pitch_uid}")
        if not math.isclose(duration, float(base["duration_sec"]), rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"E3 event duration differs from approved E1 metadata for {pitch_uid}")
        clean_path = run_root / "clean" / f"{base['video_id']}.npz"
        with np.load(clean_path, allow_pickle=False) as clean:
            raw = clean["xy_raw"]
            scores = clean["sc"]
            times = clean["timestamps_sec"]
            frames = clean["frame_indices"]
            method = str(clean["resample_method"].item())
            joints = tuple(clean["joint_names"].astype(str).tolist())
            throws = str(clean["throws"].item())
            fps = float(clean["fps"].item())
        if method != "decimate_2" or joints != ROLE_JOINTS or throws != "R":
            raise ValueError(f"E3 clean input provenance or joint order differs for {pitch_uid}")
        if raw.ndim != 3 or raw.shape[1:] != (len(ROLE_JOINTS), 2) or scores.shape != raw.shape[:2]:
            raise ValueError(f"E3 clean xy_raw/sc schema differs for {pitch_uid}")
        if len(times) != len(raw) or len(frames) != len(raw) or (len(frames) > 1 and not np.all(np.diff(frames) == 2)):
            raise ValueError(f"E3 clean frame/timestamp mapping differs for {pitch_uid}")
        if not 0 <= int(pkh) < int(fs) < len(raw):
            raise ValueError(f"E3 source event indices exceed the clean raw sequence for {pitch_uid}")
        if int(frames[int(pkh)]) != int(pkh_frame) or int(frames[int(fs)]) != int(fs_frame):
            raise ValueError(f"E3 source event frame mapping differs from clean.xy_raw for {pitch_uid}")
        if abs(float(times[int(pkh)]) - float(t_pkh)) > 0.5 / fps + 1e-4:
            raise ValueError(f"E3 source PKH time differs from clean timestamps for {pitch_uid}")
        if abs(float(times[int(fs)]) - float(t_fs)) > 0.5 / fps + 1e-4:
            raise ValueError(f"E3 source FS time differs from clean timestamps for {pitch_uid}")
        built = build_prefix_geometry_sequence(
            raw,
            scores,
            times,
            frames,
            metadata=base,
            event_pkh_idx=int(pkh),
            fs_idx=int(fs),
            event_onset_idx=None if onset is None else int(onset),
            duration_sec=duration,
            fps=fps,
            resample_method=method,
            joint_names=joints,
            throws=throws,
            expected_fs_frame=int(fs_frame),
            expected_fs_time_sec=float(t_fs),
            source_pkh_time_sec=float(t_pkh),
        )
        # Labels and pre-pitch context are retained for the eventual classifier,
        # but the DTW template fit consumes only geometry/time/ID provenance.
        records.append(dict(base) | built)
        input_hashes.append({
            "split": base["split"],
            "pitch_uid": pitch_uid,
            "video_id": base["video_id"],
            "game_pk": base["game_pk"],
            "clean_npz_sha256": _sha256(clean_path),
            "resample_method": method,
            "source_pkh_idx": int(pkh),
            "source_fs_idx": int(fs),
            "source_pkh_frame": int(pkh_frame),
            "source_fs_frame": int(fs_frame),
            "duration_sec": duration,
            "prefix_length": int(built["prefix_length"]),
            "normalization_source": built["prefix_scale_source"],
        })
    return E3Data(
        records=tuple(records),
        input_hashes=tuple(input_hashes),
        n_no_fs_excluded=len(e1_data.records) - len(eligible),
        no_fs_excluded_by_split={
            split: sum(record["split"] == split and record.get("duration_sec") is None for record in e1_data.records)
            for split in ("train", "validation")
        },
        test_target_values_parsed=0,
    )
