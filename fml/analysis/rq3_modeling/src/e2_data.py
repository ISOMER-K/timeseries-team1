"""Load E2 Train/Validation features from cutoff-safe source prefixes."""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from e1_data import E1Data
from e2_features import extract_sut_features
from prefix_data import ROLE_JOINTS, prepare_fs_prefix


RUN_REL = Path("data/runs/gerrit_cole_v2")
EVENT_REL = RUN_REL / "s4_events.csv"


@dataclass(frozen=True)
class E2Data:
    records: tuple[dict, ...]
    input_hashes: tuple[dict, ...]
    n_event_rows: int
    n_prefixes_ready: int
    n_no_fs_excluded: int
    no_fs_excluded_by_split: dict[str, int]
    test_target_values_parsed: int = 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _number(raw: str, *, field: str, pitch_uid: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"invalid numeric {field} for {pitch_uid}: {raw!r}") from exc
    return value if math.isfinite(value) else None


def _read_events(path: Path, wanted: set[str]) -> dict[str, dict]:
    events: dict[str, dict] = {}
    required = {
        "pitch_uid", "video_id", "game_id", "pkh_idx", "pkh_frame", "fs_idx", "fs_frame",
        "onset_idx", "t_pkh", "t_fs", "fs_method",
    }
    with Path(path).open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"{path.name} has no header")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path.name} missing required fields: {', '.join(sorted(missing))}")
        for row in reader:
            pitch_uid = row.get("pitch_uid", "")
            if pitch_uid not in wanted:
                continue
            if pitch_uid in events:
                raise ValueError(f"duplicate event row for Train/Validation pitch {pitch_uid}")
            events[pitch_uid] = row
    if set(events) != wanted:
        raise ValueError(f"event rows cover {len(events)} of {len(wanted)} Train/Validation pitches")
    return events


def load_e2_records(delivery_root: Path, e1_data: E1Data) -> E2Data:
    """Rebuild every Train/Validation FS prefix, then derive S/U/T features.

    Only E1's approved Train and Validation records are supplied. The loader
    never opens Test manifests or label values.
    """
    delivery = Path(delivery_root)
    run_root = delivery / RUN_REL
    if len({record["pitch_uid"] for record in e1_data.records}) != len(e1_data.records):
        raise ValueError("E1 Train/Validation records contain duplicate pitch_uid values")
    eligible = [record for record in e1_data.records if record.get("duration_sec") is not None]
    by_pitch = {record["pitch_uid"]: record for record in eligible}
    events = _read_events(run_root / "s4_events.csv", set(by_pitch))
    built: list[dict] = []
    input_hashes: list[dict] = []
    for base in eligible:
        pitch_uid = base["pitch_uid"]
        event = events[pitch_uid]
        for field in ("video_id",):
            if event[field] != base[field]:
                raise ValueError(f"event {field} does not match Train/Validation manifest for {pitch_uid}")
        if event["game_id"] != base["game_pk"]:
            raise ValueError(f"event game_id does not match split manifest for {pitch_uid}")
        pkh = _number(event["pkh_idx"], field="pkh_idx", pitch_uid=pitch_uid)
        fs = _number(event["fs_idx"], field="fs_idx", pitch_uid=pitch_uid)
        pkh_frame = _number(event["pkh_frame"], field="pkh_frame", pitch_uid=pitch_uid)
        fs_frame = _number(event["fs_frame"], field="fs_frame", pitch_uid=pitch_uid)
        t_pkh = _number(event["t_pkh"], field="t_pkh", pitch_uid=pitch_uid)
        t_fs = _number(event["t_fs"], field="t_fs", pitch_uid=pitch_uid)
        onset = _number(event["onset_idx"], field="onset_idx", pitch_uid=pitch_uid)
        if None in (pkh, fs, pkh_frame, fs_frame, t_pkh, t_fs):
            raise ValueError(f"required source event marker is missing for {pitch_uid}")
        if any(int(value) != value for value in (pkh, fs, pkh_frame, fs_frame)):
            raise ValueError(f"source event indices/frames are not integers for {pitch_uid}")
        if pkh < 0 or fs < pkh or t_fs <= t_pkh:
            raise ValueError(f"source PKH/FS event markers are invalid for {pitch_uid}")
        duration_sec = float(t_fs - t_pkh)
        if base.get("duration_sec") is None or not math.isclose(
            duration_sec, float(base["duration_sec"]), rel_tol=0, abs_tol=1e-8
        ):
            raise ValueError(f"source PKH-to-FS duration differs between E1 and E2 for {pitch_uid}")
        clean_path = run_root / "clean" / f"{base['video_id']}.npz"
        if not clean_path.is_file():
            raise FileNotFoundError(f"missing clean source arrays for {pitch_uid}: {clean_path.name}")
        with np.load(clean_path, allow_pickle=False) as clean:
            raw = clean["xy_raw"]
            scores = clean["sc"]
            times = clean["timestamps_sec"]
            frames = clean["frame_indices"]
            method = str(clean["resample_method"].item())
            joint_names = tuple(clean["joint_names"].astype(str).tolist())
            throws = str(clean["throws"].item())
            fps = float(clean["fps"].item())
        if method != "decimate_2" or joint_names != ROLE_JOINTS or throws != "R":
            raise ValueError(f"clean source provenance/schema mismatch for {pitch_uid}")
        if raw.ndim != 3 or raw.shape[1:] != (12, 2) or scores.shape != raw.shape[:2]:
            raise ValueError(f"clean source xy_raw/sc schema mismatch for {pitch_uid}")
        if len(times) != len(raw) or len(frames) != len(raw):
            raise ValueError(f"clean source array lengths differ for {pitch_uid}")
        if len(frames) > 1 and not np.all(np.diff(frames) == 2):
            raise ValueError(f"clean source frame_indices are not decimate_2 for {pitch_uid}")
        if not 0 <= int(pkh) <= int(fs) < len(raw):
            raise ValueError(f"source event positions do not map within clean arrays for {pitch_uid}")
        if int(frames[int(pkh)]) != int(pkh_frame) or int(frames[int(fs)]) != int(fs_frame):
            raise ValueError(f"source PKH/FS frame mapping differs from clean arrays for {pitch_uid}")
        if abs(float(times[int(pkh)]) - float(t_pkh)) > 0.5 / fps + 1e-4:
            raise ValueError(f"source PKH time differs from clean timestamps for {pitch_uid}")
        if abs(float(times[int(fs)]) - float(t_fs)) > 0.5 / fps + 1e-4:
            raise ValueError(f"source FS time differs from clean timestamps for {pitch_uid}")
        prefix = prepare_fs_prefix(
            raw, scores, times, frames, int(fs),
            event_pkh_idx=int(pkh),
            event_onset_idx=None if onset is None else int(onset),
            resample_method=method,
            joint_names=joint_names,
            throws=throws,
            expected_fs_frame=int(fs_frame),
            expected_fs_time_sec=float(t_fs),
            fps=fps,
        )
        features = extract_sut_features(prefix, duration_sec=duration_sec)
        built.append(dict(base) | {"event_pkh_idx": int(pkh), "event_fs_idx": int(fs), "pose_features": features})
        input_hashes.append({
            "split": base["split"],
            "pitch_uid": pitch_uid,
            "video_id": base["video_id"],
            "clean_npz_sha256": _sha256(clean_path),
            "resample_method": method,
            "n_source_frames": len(raw),
            "pkh_idx": int(pkh),
            "fs_idx": int(fs),
            "pkh_frame": int(pkh_frame),
            "fs_frame": int(fs_frame),
            "duration_sec": duration_sec,
            "prefix_valid_fraction_pkh_fs": float(prefix.valid[int(pkh):int(fs) + 1].mean()),
            "normalization_source": prefix.scale_source,
        })
    return E2Data(
        records=tuple(built),
        input_hashes=tuple(input_hashes),
        n_event_rows=len(events),
        n_prefixes_ready=len(built),
        n_no_fs_excluded=len(e1_data.records) - len(eligible),
        no_fs_excluded_by_split={
            split: sum(record["split"] == split and record.get("duration_sec") is None for record in e1_data.records)
            for split in ("train", "validation")
        },
        test_target_values_parsed=e1_data.test_target_values_parsed,
    )
