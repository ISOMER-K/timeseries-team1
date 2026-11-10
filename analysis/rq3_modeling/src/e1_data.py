"""Load only approved E1 Train and Validation targets and pre-pitch metadata."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from baselines import PRE_PITCH_CONTEXT_ALLOWLIST, validate_context_allowlist
from targets import encode_inside_outside, encode_zone


LABELS_REL = Path("data/labels/labels_context.csv")
EVENTS_REL = Path("data/runs/gerrit_cole_v2/s4_events.csv")
CONTEXT_ALLOWLIST = PRE_PITCH_CONTEXT_ALLOWLIST
CONTEXT_NUMERIC = ("balls", "strikes", "outs_when_up", "inning", "on_1b", "on_2b", "on_3b",
                   "home_score", "away_score", "bat_score", "fld_score")
CONTEXT_CATEGORICAL = ("stand", "p_throws", "inning_topbot")
MANIFESTS = (("train", "train_manifest_v1.csv"), ("validation", "validation_manifest_v1.csv"))


@dataclass(frozen=True)
class E1Data:
    records: tuple[dict, ...]
    context_features: tuple[str, ...]
    missing_context_features: tuple[str, ...]
    event_rows_found: int
    duration_rows: int
    test_target_values_parsed: int = 0


def _read_csv(path: Path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"{path.name} has no header")
        yield reader.fieldnames
        yield from reader


def _finite_float(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"expected a numeric event field, found {value!r}") from exc
    return parsed if math.isfinite(parsed) else None


def _manifest_rows(split_directory: Path) -> tuple[list[dict], dict[str, dict]]:
    rows: list[dict] = []
    by_pitch: dict[str, dict] = {}
    for split, filename in MANIFESTS:
        path = Path(split_directory) / filename
        if not path.is_file():
            raise FileNotFoundError(f"required E1 manifest is missing: {path}")
        generated = _read_csv(path)
        fields = next(generated)
        required = {"split", "pitch_uid", "video_id", "game_pk", "zone_source_raw", "zone_id"}
        missing = required - set(fields)
        if missing:
            raise ValueError(f"{filename} missing columns: {', '.join(sorted(missing))}")
        seen_video: set[str] = set()
        for row in generated:
            pitch_id = row["pitch_uid"]
            if row["split"] != split:
                raise ValueError(f"{filename} contains a row marked {row['split']!r}")
            if not pitch_id or pitch_id in by_pitch:
                raise ValueError("Train/Validation manifest has an empty or duplicate pitch_uid")
            if row["video_id"] in seen_video:
                raise ValueError(f"{filename} contains a duplicate video_id")
            seen_video.add(row["video_id"])
            raw_zone = int(row["zone_source_raw"])
            zone_id = int(row["zone_id"])
            if encode_zone(raw_zone) != zone_id:
                raise ValueError(f"{filename} has an inconsistent fixed zone mapping for {pitch_id}")
            record = {
                "split": split,
                "pitch_uid": pitch_id,
                "video_id": row["video_id"],
                "game_pk": row["game_pk"],
                "zone_id": zone_id,
                "outside": encode_inside_outside(raw_zone),
            }
            rows.append(record)
            by_pitch[pitch_id] = record
    return rows, by_pitch


def _read_allowed_labels(path: Path, by_pitch: dict[str, dict]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    wanted = set(by_pitch)
    headers = None
    label_count = 0
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        headers = next(reader, None)
        if headers is None:
            raise ValueError(f"{path.name} has no header")
        positions = {name: index for index, name in enumerate(headers)}
        required = {"pitch_uid", "video_id", "game_pk", "zone_source_raw", "zone_id", "field_status"}
        missing_required = required - set(positions)
        if missing_required:
            raise ValueError(f"{path.name} missing columns: {', '.join(sorted(missing_required))}")
        context_columns = tuple(name for name in CONTEXT_ALLOWLIST if name in positions)
        missing_context = tuple(name for name in CONTEXT_ALLOWLIST if name not in positions)
        needed_positions = {name: positions[name] for name in (*required, *context_columns)}
        for row in reader:
            pitch_id = row[positions["pitch_uid"]]
            if pitch_id not in wanted:
                # In particular, do not index/parse target or context cells for Test pitches.
                continue
            if pitch_id in seen:
                raise ValueError(f"{path.name} contains duplicate Train/Validation target {pitch_id}")
            seen.add(pitch_id)
            target = by_pitch[pitch_id]
            for name in ("video_id", "game_pk"):
                if row[needed_positions[name]] != target[name]:
                    raise ValueError(f"label {name} does not match the approved manifest for {pitch_id}")
            raw_zone = int(row[needed_positions["zone_source_raw"]])
            zone_id = int(row[needed_positions["zone_id"]])
            field_status = row[needed_positions["field_status"]]
            if field_status != "observed":
                raise ValueError(f"label target for {pitch_id} is not observed: {field_status!r}")
            if encode_zone(raw_zone) != target["zone_id"] or zone_id != target["zone_id"]:
                raise ValueError(f"label zone does not match the approved manifest for {pitch_id}")
            target["context"] = {
                name: row[needed_positions[name]] for name in context_columns
            }
            label_count += 1
    if label_count != len(by_pitch):
        raise ValueError(f"found {label_count} Train/Validation labels for {len(by_pitch)} manifest rows")
    return context_columns, missing_context


def _read_event_durations(path: Path, by_pitch: dict[str, dict]) -> tuple[int, int]:
    requested = set(by_pitch)
    fields = None
    found: set[str] = set()
    duration_count = 0
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        fields = next(reader, None)
        if fields is None:
            raise ValueError(f"{path.name} has no header")
        positions = {name: index for index, name in enumerate(fields)}
        required = {"pitch_uid", "video_id", "pkh_idx", "fs_idx", "t_pkh", "t_fs"}
        missing = required - set(positions)
        if missing:
            raise ValueError(f"{path.name} missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            pitch_id = row[positions["pitch_uid"]]
            if pitch_id not in requested:
                continue
            if pitch_id in found:
                raise ValueError(f"{path.name} contains duplicate event rows for {pitch_id}")
            found.add(pitch_id)
            target = by_pitch[pitch_id]
            if row[positions["video_id"]] != target["video_id"]:
                raise ValueError(f"event video_id does not match the split manifest for {pitch_id}")
            pkh = _finite_float(row[positions["pkh_idx"]])
            fs = _finite_float(row[positions["fs_idx"]])
            t_pkh = _finite_float(row[positions["t_pkh"]])
            t_fs = _finite_float(row[positions["t_fs"]])
            if None in (pkh, fs, t_pkh, t_fs):
                target["duration_sec"] = None
                target["duration_missing_reason"] = "missing PKH or detected FS event"
                continue
            if int(pkh) != pkh or int(fs) != fs or int(pkh) < 0 or int(fs) < int(pkh):
                raise ValueError(f"event indices are invalid or out of order for {pitch_id}")
            duration = float(t_fs - t_pkh)
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"PKH-to-FS duration is not positive for {pitch_id}")
            target["duration_sec"] = duration
            target["duration_missing_reason"] = ""
            duration_count += 1
    if found != requested:
        raise ValueError(f"event rows found for {len(found)} of {len(requested)} Train/Validation pitches")
    return len(found), duration_count


def load_e1_records(delivery_root: Path, split_directory: Path) -> E1Data:
    """Join approved Train/Validation context, target and retrospective duration."""
    delivery = Path(delivery_root)
    split = Path(split_directory)
    records, by_pitch = _manifest_rows(split)
    context_columns, missing_context = _read_allowed_labels(delivery / LABELS_REL, by_pitch)
    event_rows, duration_rows = _read_event_durations(delivery / EVENTS_REL, by_pitch)
    numeric = tuple(name for name in CONTEXT_NUMERIC if name in context_columns)
    categorical = tuple(name for name in CONTEXT_CATEGORICAL if name in context_columns)
    context_features = (*numeric, *categorical)
    missing_context = tuple(missing_context)
    validate_context_allowlist(context_features)
    for record in records:
        if "context" not in record:
            raise ValueError(f"missing pre-pitch context for {record['pitch_uid']}")
        record["numeric_context"] = {name: record["context"][name] for name in numeric}
        record["categorical_context"] = {name: record["context"][name] for name in categorical}
    return E1Data(
        records=tuple(records),
        context_features=tuple(context_features),
        missing_context_features=missing_context,
        event_rows_found=event_rows,
        duration_rows=duration_rows,
    )
