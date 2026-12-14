#!/usr/bin/env python3
"""Exploratory multi-pitcher RQ3 follow-up using frozen inputs and game splits.

The runner consumes isolated, externally enriched dataset copies plus the
existing preprocessing outputs.  It does not alter the input archives.  Test
targets are loaded only after all target-free Test predictions have been
written.  The report still records that an earlier source-coverage preflight
inspected pooled target counts, so these scores are exploratory rather than a
new confirmatory test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve()
RQ3_ROOT = HERE.parents[1]
SRC = RQ3_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from baselines import (  # noqa: E402
    MixedFeatureEncoder,
    classification_metrics,
    fit_multinomial_logistic,
    frequency_prior,
)
from dtw_prefix import (  # noqa: E402
    build_d_dplus_inputs,
    fit_train_dtw_template,
    fit_train_sequence_preprocessor,
    transform_prefix_sequence,
    transform_sequence_preprocessor,
)
from e2_features import extract_sut_features  # noqa: E402
from e2_pipeline import _build_input_matrices  # noqa: E402
from e3_data import build_prefix_geometry_sequence  # noqa: E402
from e3_pipeline import _fit_torch_model  # noqa: E402
from e5_realtime import fit_train_e5_preprocessor, transform_e5_records  # noqa: E402
from prefix_data import ROLE_JOINTS  # noqa: E402
from targets import RAW_ZONE_ORDER, encode_inside_outside, encode_zone  # noqa: E402


ZONE_LABELS = tuple(range(13))
BINARY_LABELS = (0, 1)
ROLE_COCO17 = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
CONTEXT_NUMERIC = (
    "balls", "strikes", "outs_when_up", "inning", "on_1b", "on_2b", "on_3b",
    "home_score", "away_score", "bat_score", "fld_score",
)
CONTEXT_CATEGORICAL = ("stand", "p_throws", "inning_topbot")
TARGET_NAMES = ("zone_id", "outside")
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261119

# The follow-up shortlist is fixed from the previously frozen Cole RQ3 model
# families/representations before any Ohtani/Darvish performance is computed.
CONDITIONS = (
    {"model_id": "B1", "input_code": "NONE", "family": "frequency baseline"},
    {"model_id": "B2", "input_code": "C", "family": "context multinomial logistic"},
    {"model_id": "T05", "input_code": "C+U+T_geometry", "family": "Gaussian Naive Bayes"},
    {"model_id": "Q06", "input_code": "D", "family": "small TCN"},
    {"model_id": "Q06", "input_code": "D+", "family": "small TCN"},
    {"model_id": "Q06", "input_code": "R_time", "family": "small TCN"},
    {"model_id": "Q07", "input_code": "K_time", "family": "small GRU"},
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _read_selected_csv(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    """Read only requested cells; in particular, avoid target columns pre-score."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"empty CSV: {path}")
        positions = {name: index for index, name in enumerate(header)}
        missing = set(fields) - positions.keys()
        if missing:
            raise ValueError(f"{path.name} missing fields: {sorted(missing)}")
        return [
            {name: row[positions[name]] if positions[name] < len(row) else "" for name in fields}
            for row in reader
        ]


def _normal(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def _finite(value) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _game_split(game_pk: str, salt: str = "rq3_external_group_split_v1") -> str:
    bucket = int.from_bytes(hashlib.sha256(
        f"{salt}:{game_pk}".encode("utf-8")
    ).digest()[:8], "big") % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "validation"
    return "test"


def _read_parquet(path: Path, columns: list[str]) -> list[dict]:
    schema = pq.read_schema(path)
    missing = set(columns) - set(schema.names)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    return pq.read_table(path, columns=columns).to_pylist()


def _source_line(source_record_id: str, expected_file: Path) -> int:
    filename, marker, line = str(source_record_id).rpartition("#line=")
    if not marker or Path(filename).name != expected_file.name:
        raise ValueError(f"invalid Statcast source pointer: {source_record_id!r}")
    value = int(line)
    if value < 2:
        raise ValueError(f"invalid Statcast CSV line number: {source_record_id!r}")
    return value


def _read_source_line_map(path: Path) -> dict[str, int]:
    """Read target-blind pitch_uid -> official Statcast CSV row mappings."""
    mapping = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"pitch_uid", "source_line"}.issubset(reader.fieldnames):
            raise ValueError(f"{path.name} must contain pitch_uid and source_line")
        for row in reader:
            uid = str(row["pitch_uid"]).strip()
            line = int(row["source_line"])
            if not uid or line < 2 or uid in mapping:
                raise ValueError(f"invalid or duplicate source-line mapping: {uid!r} -> {line}")
            mapping[uid] = line
    return mapping


def _read_excluded_game_pks(path: Path) -> set[str]:
    """Read game groups whose targets were already accessed in an earlier Test."""
    games = set()
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "game_pk" not in reader.fieldnames:
            raise ValueError(f"{path.name} must contain game_pk")
        for row in reader:
            game = _normal(row.get("game_pk"))
            if not game or game in games:
                raise ValueError(f"invalid or duplicate excluded game_pk: {game!r}")
            games.add(game)
    return games


def _read_targets_by_source_line(
    csv_path: Path,
    records: list[dict],
    *,
    expected_by_uid: dict[str, dict],
) -> dict[str, dict[str, int]]:
    """Load zone values only for an explicitly supplied pitch-ID subset."""
    wanted_lines = {}
    for record in records:
        uid = record["pitch_uid"]
        line = _source_line(record["source_record_id"], csv_path)
        if line in wanted_lines:
            raise ValueError(f"duplicate Statcast source line assigned to multiple pitches: {line}")
        wanted_lines[line] = uid
    targets = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header is None or "zone" not in header:
            raise ValueError(f"{csv_path.name} has no zone column")
        pos = {name: header.index(name) for name in (
            "game_pk", "at_bat_number", "pitch_number", "pitcher", "pitch_type", "game_date", "zone"
        )}
        for line_number, row in enumerate(reader, start=2):
            uid = wanted_lines.get(line_number)
            if uid is None:
                continue
            expected = expected_by_uid[uid]
            checks = {
                "game_pk": expected["game_pk"],
                "at_bat_number": expected["at_bat_number"],
                "pitch_number": expected["pitch_number"],
                "pitcher": expected["pitcher_mlbam_id"],
                "pitch_type": expected["pitch_type"],
                "game_date": expected["game_date"],
            }
            mismatches = [name for name, value in checks.items() if _normal(row[pos[name]]) != _normal(value)]
            if mismatches:
                raise ValueError(f"final target source identity mismatch for {uid}: {mismatches}")
            raw_zone = _normal(row[pos["zone"]])
            zone_id = encode_zone(int(raw_zone))
            outside = encode_inside_outside(int(raw_zone))
            targets[uid] = {"zone_id": zone_id, "outside": outside, "zone_raw": int(raw_zone)}
    if set(targets) != set(wanted_lines.values()):
        raise ValueError("Statcast target rows were missing or duplicated in the requested subset")
    return targets


def _context_from_pitch(pitch: dict) -> tuple[dict, dict]:
    numeric = {}
    for name in ("balls", "strikes", "outs_when_up", "inning", "home_score", "away_score", "bat_score", "fld_score"):
        numeric[name] = _finite(pitch.get(name))
    # MLB PBP exposes runner MLBAM IDs, not a numeric occupancy value.
    # Encode only whether a base is occupied; never expose player identity.
    for name in ("on_1b", "on_2b", "on_3b"):
        value = pitch.get(name)
        numeric[name] = 1.0 if value is not None and str(value).strip() else 0.0
    categorical = {name: pitch.get(name) for name in CONTEXT_CATEGORICAL}
    return numeric, categorical


def _build_player_records(name: str, source: dict) -> tuple[list[dict], dict]:
    root = Path(source["dataset_root"])
    pre = Path(source["preprocess_root"])
    statcast = Path(source["statcast_csv"])
    source_line_map_path = Path(source["source_line_map"]) if source.get("source_line_map") else None
    prior_test_exclusion_path = (
        Path(source["prior_test_exclusion_file"]) if source.get("prior_test_exclusion_file") else None
    )
    required_paths = [root, pre, statcast]
    required_paths += [path for path in (source_line_map_path, prior_test_exclusion_path) if path]
    if not all(path.exists() for path in required_paths):
        raise FileNotFoundError(f"missing input for {name}: {required_paths}")

    candidate_rows = _read_selected_csv(
        root / "raw/manifest.csv",
        ("video_id", "pitch_uid", "play_id", "date", "pitch", "fps", "pitcher", "keypoint_file"),
    )
    candidates = {}
    for row in candidate_rows:
        if row["pitch_uid"] in candidates:
            raise ValueError(f"duplicate pitch_uid in {name} raw manifest: {row['pitch_uid']}")
        candidates[row["pitch_uid"]] = row

    pitches = {
        row["pitch_uid"]: row for row in _read_parquet(
            root / "catalog/pitches.parquet",
            ["pitch_uid", "play_id", "game_pk", "at_bat_number", "pitch_number",
             "pitcher_mlbam_id", "pitch_type_raw", "game_date", "balls", "strikes",
             "outs_when_up", "inning", "inning_topbot", "on_1b", "on_2b", "on_3b",
             "home_score", "away_score", "bat_score", "fld_score", "stand", "p_throws"],
        )
    }
    label_meta = {
        row["pitch_uid"]: row for row in _read_parquet(
            root / "catalog/labels.parquet",
            ["pitch_uid", "label_source", "label_status", "source_record_id", "source_version"],
        )
    }
    join_rows = _read_parquet(
        root / "catalog/joins.parquet", ["pitch_uid", "source_dataset", "join_status", "join_method"]
    )
    joins = defaultdict(dict)
    for row in join_rows:
        joins[row["pitch_uid"]][row["source_dataset"]] = row

    selection_rows = _read_selected_csv(pre / "s1_selection.csv", ("video_id", "keep", "carry_flags"))
    selected = {}
    for row in selection_rows:
        if row["video_id"] in selected:
            raise ValueError(f"duplicate selection video_id: {row['video_id']}")
        selected[row["video_id"]] = row
    event_rows = _read_selected_csv(
        pre / "s3_events.csv",
        ("video_id", "fps", "fail", "pkh_idx", "fs_idx", "onset_idx", "br_idx",
         "t_pkh", "t_fs", "pkh_frame", "fs_frame", "fs_method"),
    )
    events = {}
    for row in event_rows:
        if row["video_id"] in events:
            raise ValueError(f"duplicate event video_id: {row['video_id']}")
        events[row["video_id"]] = row

    # The candidate label source pointer carries an exact CSV line number.
    # Read identity fields only here; target values are not materialized.
    identity_fields = (
        "game_pk", "at_bat_number", "pitch_number", "pitcher", "pitch_type", "game_date",
    )
    statcast_lines = {}
    mapped_lines = _read_source_line_map(source_line_map_path) if source_line_map_path else None
    excluded_prior_test_games = (
        _read_excluded_game_pks(prior_test_exclusion_path) if prior_test_exclusion_path else set()
    )
    with statcast.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header is None or set(identity_fields) - set(header):
            raise ValueError(f"{statcast.name} lacks required identity fields")
        indexes = {field: header.index(field) for field in identity_fields}
        for line_number, row in enumerate(reader, start=2):
            statcast_lines[line_number] = {field: row[indexes[field]] for field in identity_fields}

    audit = Counter()
    eligible_meta = []
    for uid, candidate in candidates.items():
        audit["raw_candidate_pitches"] += 1
        if candidate["video_id"] not in selected or selected[candidate["video_id"]]["keep"].lower() != "true":
            audit["excluded_by_existing_preprocess_selection"] += 1
            continue
        pitch = pitches.get(uid)
        label = label_meta.get(uid)
        if not pitch or not label:
            audit["excluded_missing_catalog_metadata"] += 1
            continue
        if _normal(pitch.get("game_pk")) in excluded_prior_test_games:
            audit["excluded_game_with_previously_accessed_test_labels"] += 1
            continue
        if mapped_lines is not None:
            if uid not in mapped_lines:
                audit["excluded_statcast_identity_no_exact_match"] += 1
                continue
            source_record_id = f"{statcast.name}#line={mapped_lines[uid]}"
        else:
            if label.get("label_source") != "statcast" or label.get("label_status") != "observed":
                audit["excluded_target_join_not_observed"] += 1
                continue
            source_record_id = label.get("source_record_id")
        if not source_record_id:
            audit["excluded_missing_statcast_source_pointer"] += 1
            continue
        if joins[uid].get("mlb_statsapi_play_by_play", {}).get("join_status") != "matched_exact":
            audit["excluded_statsapi_identity_not_exact"] += 1
            continue
        if mapped_lines is None:
            statcast_status = joins[uid].get("baseballsavant_statcast", {}).get("join_status")
            if statcast_status not in {"matched_exact", "matched_crosschecked"}:
                audit["excluded_statcast_join_not_accepted"] += 1
                continue
        if _normal(pitch.get("play_id")) != _normal(candidate["play_id"]):
            audit["excluded_play_id_mismatch"] += 1
            continue
        line_number = _source_line(source_record_id, statcast)
        official = statcast_lines.get(line_number)
        if official is None:
            audit["excluded_statcast_source_line_missing"] += 1
            continue
        expected = {
            "game_pk": pitch.get("game_pk"),
            "at_bat_number": pitch.get("at_bat_number"),
            "pitch_number": pitch.get("pitch_number"),
            "pitcher": pitch.get("pitcher_mlbam_id"),
            "pitch_type": candidate.get("pitch"),
            "game_date": candidate.get("date"),
        }
        mismatch = [field for field in identity_fields if _normal(official[field]) != _normal(expected[field])]
        if mismatch:
            audit["excluded_statcast_identity_crosscheck_failed"] += 1
            audit["identity_crosscheck_fail_" + "+".join(mismatch)] += 1
            continue
        source_fps = _finite(candidate.get("fps"))
        if source_fps is None or source_fps <= 45:
            audit["excluded_not_original_high_fps_decimate_2"] += 1
            continue
        event = events.get(candidate["video_id"])
        if event is None:
            audit["excluded_missing_event_row"] += 1
            continue
        pkh, fs, br = (_finite(event.get(key)) for key in ("pkh_idx", "fs_idx", "br_idx"))
        t_pkh, t_fs = (_finite(event.get(key)) for key in ("t_pkh", "t_fs"))
        pkh_frame, fs_frame = (_finite(event.get(key)) for key in ("pkh_frame", "fs_frame"))
        if event.get("fail") or None in (pkh, fs, br, t_pkh, t_fs, pkh_frame, fs_frame) or not pkh < fs < br or t_fs <= t_pkh:
            audit["excluded_event_not_ordered_valid"] += 1
            continue
        prefix_length = int(fs - pkh + 1)
        if prefix_length < 5 or prefix_length > 32:
            audit["excluded_prefix_length_outside_5_32"] += 1
            continue
        game_pk = _normal(pitch.get("game_pk"))
        if not game_pk:
            audit["excluded_missing_game_pk"] += 1
            continue
        numeric_context, categorical_context = _context_from_pitch(pitch)
        eligible_meta.append({
            "pitch_uid": uid,
            "video_id": candidate["video_id"],
            "play_id": candidate["play_id"],
            "game_pk": game_pk,
            "game_date": _normal(candidate["date"]),
            "pitch_type": _normal(candidate["pitch"]),
            "pitcher_mlbam_id": _normal(pitch.get("pitcher_mlbam_id")),
            "at_bat_number": _normal(pitch.get("at_bat_number")),
            "pitch_number": _normal(pitch.get("pitch_number")),
            "source_record_id": source_record_id,
            "source_version": label.get("source_version"),
            "source_fps": source_fps,
            "carry_flags": selected[candidate["video_id"]].get("carry_flags", ""),
            "numeric_context": numeric_context,
            "categorical_context": categorical_context,
            "event": event,
            "keypoint_path": root / "raw/keypoints" / f"{candidate['video_id']}.npz",
        })
        audit["passed_identity_and_event_filters"] += 1

    if not eligible_meta:
        raise ValueError(f"{name} has no eligible sample after the frozen identity/event filters")
    split_salt = str(source.get("split_salt", "rq3_external_group_split_v1"))
    game_splits = {
        game: _game_split(game, split_salt)
        for game in sorted({row["game_pk"] for row in eligible_meta})
    }
    for row in eligible_meta:
        row["split"] = game_splits[row["game_pk"]]
    if len(game_splits) < 3 or set(game_splits.values()) != {"train", "validation", "test"}:
        raise ValueError(f"{name} game-hash split did not produce all three partitions")

    # Lock the model shortlist, game assignments and source identity before
    # loading any target values for this follow-up.
    game_lock = [{"game_pk": game, "split": split} for game, split in sorted(game_splits.items())]
    source_paths = [
        root / "raw/manifest.csv", root / "catalog/pitches.parquet",
        root / "catalog/labels.parquet", root / "catalog/joins.parquet",
        pre / "s1_selection.csv", pre / "s3_events.csv", statcast,
    ]
    if source_line_map_path:
        source_paths.append(source_line_map_path)
    if prior_test_exclusion_path:
        source_paths.append(prior_test_exclusion_path)
    source_hashes = {str(path.name): _sha256(path) for path in source_paths}
    lock = {
        "status": "FROZEN_BEFORE_FOLLOWUP_TEST_SCORING",
        "player": name,
        "split_rule": f"sha256('{split_salt}:' + game_pk) first 8 bytes modulo 100; <70 train, <85 validation, otherwise test",
        "game_assignments": game_lock,
        "eligible_pitch_uids": sorted(row["pitch_uid"] for row in eligible_meta),
        "conditions": [dict(item) for item in CONDITIONS],
        "targets": {"zone_id": list(RAW_ZONE_ORDER), "outside": "inside=0 for raw zones 1-9; outside=1 for raw zones 11-14"},
        "feature_rules": {
            "fs_prefix": "existing automatic PKH/FS event; source high-FPS only, decimate_2, 30fps; 5-32 PKH..FS frames",
            "event_scope": "retrospective event metadata; whole-clip automatic detector; no real-time claim",
            "quality_scope": "existing preprocess keep flag; manual review sheet was not adjudicated",
            "context": "PBP pre-pitch allowlist; runner MLBAM IDs converted to binary occupancy; no result or post-release fields",
            "train_only_fit": "all imputers/scalers, DTW template, class weights and model fits use Train+Validation only for final refit",
            "test_rule": "predict from features first; load Test zone values only after target-free predictions are saved",
        },
        "model_config": {"seed": 42, "epochs": 20, "batch_size": 64, "max_sequence_length": 32,
                         "dtw_template_length": 32, "dtw_medoid_candidates": 64, "dtw_dba_iterations": 2},
        "input_hashes": source_hashes,
        "prior_test_exposure_exclusion": {
            "game_pk_count": len(excluded_prior_test_games),
            "game_pks": sorted(excluded_prior_test_games),
            "reason": "whole games containing previously accessed E7 or superseded pilot Test pitches were excluded before this run's split lock, fitting, predictions, and target access",
        },
        "pooled_target_support_was_inspected_before_split_lock": True,
        "interpretation": "exploratory only; the pooled source-coverage audit inspected zone counts before this follow-up split was locked",
    }
    return eligible_meta, lock, dict(audit)


def _make_record(meta: dict) -> dict:
    path = meta["keypoint_path"]
    if not path.is_file():
        raise FileNotFoundError(f"missing pose file for {meta['pitch_uid']}: {path}")
    with np.load(path, allow_pickle=False) as pose:
        xy = np.asarray(pose["keypoints_xy"], dtype=np.float64)
        scores = np.asarray(pose["keypoint_scores"], dtype=np.float64)
        times = np.asarray(pose["timestamps_sec"], dtype=np.float64)
        frame_indices = np.asarray(pose["frame_indices"])
    if xy.ndim != 3 or xy.shape[1:] != (17, 2) or scores.shape != xy.shape[:2]:
        raise ValueError(f"COCO-17 pose schema mismatch: {meta['pitch_uid']}")
    xy, scores, times, frame_indices = (array[::2] for array in (xy, scores, times, frame_indices))
    event = meta["event"]
    pkh, fs = int(float(event["pkh_idx"])), int(float(event["fs_idx"]))
    if fs >= len(xy) or pkh < 0:
        raise ValueError(f"event index outside decimated source pose: {meta['pitch_uid']}")
    if int(frame_indices[pkh]) != int(float(event["pkh_frame"])) or int(frame_indices[fs]) != int(float(event["fs_frame"])):
        raise ValueError(f"event frame does not map to source timestamps: {meta['pitch_uid']}")
    fps = _finite(event.get("fps")) or float(1.0 / np.median(np.diff(times)))
    xy_role = xy[:, ROLE_COCO17, :]
    scores_role = scores[:, ROLE_COCO17]
    built = build_prefix_geometry_sequence(
        xy_role,
        scores_role,
        times,
        frame_indices,
        metadata={"pitch_uid": meta["pitch_uid"], "video_id": meta["video_id"],
                  "game_pk": meta["game_pk"], "split": meta["split"]},
        event_pkh_idx=pkh,
        fs_idx=fs,
        event_onset_idx=(int(float(event["onset_idx"])) if _finite(event.get("onset_idx")) is not None else None),
        duration_sec=float(event["t_fs"]) - float(event["t_pkh"]),
        fps=fps,
        resample_method="decimate_2",
        joint_names=ROLE_JOINTS,
        throws="R",
        expected_fs_frame=int(float(event["fs_frame"])),
        expected_fs_time_sec=float(event["t_fs"]),
        source_pkh_time_sec=float(event["t_pkh"]),
    )
    # Feed the exact PKH..FS prefix to the existing E2 scalar feature builder.
    prefix = SimpleNamespace(
        normalized_xy=built["keypoints_normalized_xy"],
        valid=built["joint_valid_mask"],
        timestamps_sec=built["timestamps_sec"],
        pkh_idx=0,
        fs_idx=built["prefix_length"] - 1,
    )
    features = extract_sut_features(prefix, built["duration_sec"])
    return {
        **meta,
        **built,
        "pose_features": features,
        "numeric_context": meta["numeric_context"],
        "categorical_context": meta["categorical_context"],
        "duration_sec": built["duration_sec"],
    }


def _split_counts(records: list[dict]) -> list[dict]:
    rows = []
    for split in ("train", "validation", "test"):
        subset = [record for record in records if record["split"] == split]
        rows.append({"split": split, "pitches": len(subset), "games": len({r["game_pk"] for r in subset}),
                     "seasons": ";".join(sorted({r["game_date"][:4] for r in subset}))})
    games = {split: {r["game_pk"] for r in records if r["split"] == split} for split in ("train", "validation", "test")}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = games[left] & games[right]
        if overlap:
            raise ValueError(f"game_pk split leak {left}/{right}: {sorted(overlap)[:3]}")
    ids = {split: {r["pitch_uid"] for r in records if r["split"] == split} for split in ("train", "validation", "test")}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if ids[left] & ids[right]:
            raise ValueError(f"pitch_uid split leak {left}/{right}")
    return rows


def _gaussian_nb_fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, n_classes: int):
    x_train = np.asarray(x_train, dtype=np.float64)
    x_test = np.asarray(x_test, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)
    if not np.isfinite(x_train).all() or not np.isfinite(x_test).all():
        raise ValueError("T05 requires finite imputed matrices")
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    present = counts > 0
    means = np.zeros((n_classes, x_train.shape[1]), dtype=np.float64)
    variances = np.ones_like(means)
    for cls in np.flatnonzero(present):
        subset = x_train[y_train == cls]
        means[cls] = subset.mean(axis=0)
        variances[cls] = subset.var(axis=0)
    epsilon = 1e-9 * max(float(np.var(x_train, axis=0).max()), 1e-12)
    variances += epsilon
    priors = np.full(n_classes, -np.inf, dtype=np.float64)
    priors[present] = np.log(counts[present] / counts.sum())
    logp = np.empty((len(x_test), n_classes), dtype=np.float64)
    for cls in range(n_classes):
        logp[:, cls] = priors[cls] - 0.5 * np.sum(
            np.log(2 * np.pi * variances[cls]) + (x_test - means[cls]) ** 2 / variances[cls], axis=1
        )
    logp -= np.max(logp, axis=1, keepdims=True)
    probability = np.exp(logp)
    probability /= probability.sum(axis=1, keepdims=True)
    return probability.argmax(axis=1), probability


def _context_matrices(dev: list[dict], test: list[dict]):
    train_rows = [row["numeric_context"] | row["categorical_context"] for row in dev]
    test_rows = [row["numeric_context"] | row["categorical_context"] for row in test]
    encoder = MixedFeatureEncoder.fit(
        train_rows, numeric_features=CONTEXT_NUMERIC, categorical_features=CONTEXT_CATEGORICAL
    )
    return encoder.transform(train_rows), encoder.transform(test_rows), encoder


def _bootstrap_metrics(y, pred, prob, games, labels):
    unique = sorted(set(games))
    if len(unique) < 2:
        raise ValueError("game-cluster bootstrap requires at least two Test games")
    indices = {game: np.flatnonzero(np.asarray(games) == game) for game in unique}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = {"macro_f1": [], "accuracy": [], "balanced_accuracy": [], "log_loss": []}
    for _ in range(BOOTSTRAP_REPLICATES):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        positions = np.concatenate([indices[game] for game in drawn])
        result = classification_metrics(
            np.asarray(y)[positions], np.asarray(pred)[positions], np.asarray(prob)[positions],
            labels=labels, probabilities_available=True,
        )
        for key in sampled:
            sampled[key].append(result[key])
    return {key: (float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975)))
            for key, values in sampled.items()}


def _paired_bootstrap_delta(y, pred_a, prob_a, pred_b, prob_b, games, labels):
    unique = sorted(set(games))
    indices = {game: np.flatnonzero(np.asarray(games) == game) for game in unique}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    deltas = []
    for _ in range(BOOTSTRAP_REPLICATES):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        positions = np.concatenate([indices[game] for game in drawn])
        metric_a = classification_metrics(np.asarray(y)[positions], np.asarray(pred_a)[positions],
                                          np.asarray(prob_a)[positions], labels=labels, probabilities_available=True)
        metric_b = classification_metrics(np.asarray(y)[positions], np.asarray(pred_b)[positions],
                                          np.asarray(prob_b)[positions], labels=labels, probabilities_available=True)
        deltas.append(metric_b["macro_f1"] - metric_a["macro_f1"])
    return float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975)), float(np.mean(np.asarray(deltas) > 0))


def _fit_predict_for_player(records: list[dict], dev_targets: dict[str, dict], output: Path, player: str):
    dev = [r for r in records if r["split"] in {"train", "validation"}]
    test = [r for r in records if r["split"] == "test"]
    if not dev or not test:
        raise ValueError(f"{player} needs nonempty development and Test records")
    if any(record["pitch_uid"] not in dev_targets for record in dev):
        raise ValueError(f"{player} development labels are incomplete")
    y_dev = {
        target: np.asarray([dev_targets[r["pitch_uid"]][target] for r in dev], dtype=np.int64)
        for target in TARGET_NAMES
    }
    context_train, context_test, context_encoder = _context_matrices(dev, test)
    predictions = {}
    feature_rows = []
    curve_rows = []
    fit_log = []

    def add(key, model_id, input_code, target, y_pred, prob, n_features, fit_seconds, note, config=None):
        labels = ZONE_LABELS if target == "zone_id" else BINARY_LABELS
        if prob.shape != (len(test), len(labels)):
            raise ValueError(f"probability shape mismatch for {player}/{model_id}/{input_code}/{target}")
        predictions[key] = {
            "player": player, "model_id": model_id, "input_code": input_code, "target": target,
            "pitch_uids": [r["pitch_uid"] for r in test],
            "game_pks": [r["game_pk"] for r in test],
            "y_pred": np.asarray(y_pred, dtype=np.int64), "probabilities": np.asarray(prob, dtype=np.float64),
        }
        feature_rows.append({"player": player, "model_id": model_id, "input_code": input_code,
                             "target": target, "n_input_features": int(n_features),
                             "test_support": len(test), "fit_scope": "Train+Validation only", "notes": note})
        fit_log.append({"player": player, "model_id": model_id, "input_code": input_code,
                        "target": target, "fit_seconds": round(float(fit_seconds), 4),
                        "status": "DONE", "notes": note})
        if config and config.get("epoch_train_losses"):
            curve_rows.extend({"player": player, "model_id": model_id, "input_code": input_code,
                               "target": target, "epoch": epoch, "train_loss": loss}
                              for epoch, loss in enumerate(config["epoch_train_losses"], start=1))

    # B1: empirical Train+Validation prior; no motion or context input.
    for target in TARGET_NAMES:
        labels = ZONE_LABELS if target == "zone_id" else BINARY_LABELS
        prior = frequency_prior(y_dev[target], len(labels))
        add((player, "B1", "NONE", target), "B1", "NONE", target,
            np.full(len(test), int(prior.argmax())), np.broadcast_to(prior, (len(test), len(labels))).copy(),
            0, 0.0, "Train+Validation class-frequency prior; no Test labels used")

    # B2: context-only multinomial logistic, with train-fitted scaling/encoding.
    for target in TARGET_NAMES:
        labels = ZONE_LABELS if target == "zone_id" else BINARY_LABELS
        start = time.perf_counter()
        model = fit_multinomial_logistic(context_train, y_dev[target], n_classes=len(labels),
                                         l2=1e-3, max_iter=3000, tolerance=1e-6)
        probability = model.predict_proba(context_test)
        elapsed = time.perf_counter() - start
        add((player, "B2", "C", target), "B2", "C", target, probability.argmax(axis=1), probability,
            context_encoder.n_features_out, elapsed,
            f"PBP pre-pitch context; custom NumPy logistic converged={model.converged}; iterations={model.n_iter}")

    # T05: E2 C+U+T_geometry feature path; train-only imputation and GaussianNB.
    matrix_records = [dict(r, split="train") for r in dev]
    matrix_records.extend(dict(r, split="validation") for r in test)
    t05_train, t05_test, t05_preprocessing, _ = _build_input_matrices(
        matrix_records, "C+U+T_geometry", (*CONTEXT_NUMERIC, *CONTEXT_CATEGORICAL)
    )
    for target in TARGET_NAMES:
        labels = ZONE_LABELS if target == "zone_id" else BINARY_LABELS
        start = time.perf_counter()
        pred, prob = _gaussian_nb_fit_predict(t05_train, y_dev[target], t05_test, len(labels))
        add((player, "T05", "C+U+T_geometry", target), "T05", "C+U+T_geometry", target,
            pred, prob, t05_train.shape[1], time.perf_counter() - start,
            "GaussianNB var_smoothing=1e-9; context/pose missing values fit on Train+Validation only")

    dev_sequence = [dict(r, split="train") for r in dev]
    test_sequence = [dict(r, split="test") for r in test]
    train_games = {r["game_pk"] for r in dev_sequence}
    test_games = {r["game_pk"] for r in test_sequence}
    if train_games & test_games:
        raise ValueError(f"{player} DTW/sequence fit game_pk overlaps Test")

    # One Train+Validation-only DTW template feeds the paired D and D+ inputs.
    template = fit_train_dtw_template(
        dev_sequence, evaluation_records=test_sequence, template_length=32,
        medoid_candidate_count=64, dba_iterations=2, window_fraction=0.2,
    )
    aligned_dev = [transform_prefix_sequence(template, row) for row in dev_sequence]
    aligned_test = [transform_prefix_sequence(template, row) for row in test_sequence]
    for representation in ("D", "D+"):
        pre = fit_train_sequence_preprocessor(aligned_dev, representation=representation)
        x_dev = np.stack([transform_sequence_preprocessor(pre, row) for row in aligned_dev])
        x_test = np.stack([transform_sequence_preprocessor(pre, row) for row in aligned_test])
        for target in TARGET_NAMES:
            labels = ZONE_LABELS if target == "zone_id" else BINARY_LABELS
            start = time.perf_counter()
            pred, prob, config = _fit_torch_model("Q06", x_dev, y_dev[target], x_test, len(labels), seed=42)
            add((player, "Q06", representation, target), "Q06", representation, target,
                pred, prob, x_dev.shape[2], time.perf_counter() - start,
                f"Train+Validation-only DTW template/scaler; template_length={template.template_length}; TCN fixed 20 epochs",
                config)

    # R_time preserves the original frame order; K_time uses normalized role-joint xy.
    for representation, model_id in (("R", "Q06"), ("K", "Q07")):
        pre = fit_train_e5_preprocessor(dev_sequence, representation=representation,
                                        include_time_features=True, max_length=32)
        x_dev, mask_dev, _ = transform_e5_records(pre, dev_sequence)
        x_test, mask_test, _ = transform_e5_records(pre, test_sequence)
        input_code = "R_time" if representation == "R" else "K_time"
        for target in TARGET_NAMES:
            labels = ZONE_LABELS if target == "zone_id" else BINARY_LABELS
            start = time.perf_counter()
            pred, prob, config = _fit_torch_model(model_id, x_dev, y_dev[target], x_test, len(labels),
                                                  train_frame_mask=mask_dev, validation_frame_mask=mask_test,
                                                  seed=42)
            add((player, model_id, input_code, target), model_id, input_code, target,
                pred, prob, x_dev.shape[2], time.perf_counter() - start,
                f"Train+Validation-only scaler; original-time order; padded max=32; {model_id} fixed 20 epochs",
                config)
    return predictions, feature_rows, fit_log, curve_rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources-json", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    source_manifest = json.loads(args.sources_json.read_text(encoding="utf-8"))
    players = source_manifest.get("players", [])
    names = [row.get("name") for row in players]
    if not players or any(not name for name in names) or len(names) != len(set(names)):
        raise ValueError("source manifest must contain one or more uniquely named players")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    prepared = {}
    audit_rows = []
    quality_exclusion_rows = []
    locks = []
    split_rows = []
    # Freeze each player's game assignment and model shortlist before target access.
    for source in players:
        name = source["name"]
        metadata, lock, audit = _build_player_records(name, source)
        records = [_make_record(row) for row in metadata]
        # DTW cannot cross a frame with no finite geometry channels. Apply this
        # label-blind input-quality gate to the shared cohort before the split
        # lock and before loading any Test targets, so every model uses the
        # same pitch IDs. This also excludes unusable rows from non-DTW models
        # rather than silently changing the comparison support by model.
        quality_exclusions = []
        for record in records:
            empty_frames = np.flatnonzero(
                np.isfinite(np.asarray(record["geometry"], dtype=np.float64)).sum(axis=1) == 0
            )
            if len(empty_frames):
                quality_exclusions.append(record)
                quality_exclusion_rows.append({
                    "player": name,
                    "pitch_uid": record["pitch_uid"],
                    "game_pk": record["game_pk"],
                    "split": record["split"],
                    "empty_geometry_frame_indices": ";".join(str(int(x)) for x in empty_frames),
                    "rule": "exclude the whole pitch from every model if any PKH-FS frame has zero finite geometry channels",
                    "target_accessed": False,
                })
        excluded_ids = {row["pitch_uid"] for row in quality_exclusions}
        records = [row for row in records if row["pitch_uid"] not in excluded_ids]
        audit["excluded_geometry_frame_without_observations"] = len(quality_exclusions)
        audit["eligible_after_geometry_quality_gate"] = len(records)
        if not records:
            raise ValueError(f"{name} has no samples after the label-blind geometry quality gate")
        lock["eligible_pitch_uids"] = sorted(row["pitch_uid"] for row in records)
        retained_games = {row["game_pk"] for row in records}
        lock["game_assignments"] = [
            row for row in lock["game_assignments"] if row["game_pk"] in retained_games
        ]
        lock["input_quality_gate"] = {
            "rule": "exclude a pitch from all models if any PKH-FS frame has zero finite geometry channels",
            "excluded_pitch_count": len(quality_exclusions),
            "excluded_pitch_uids": sorted(excluded_ids),
            "based_on_test_targets": False,
            "applied_before_split_lock_and_target_access": True,
        }
        counts = _split_counts(records)
        for row in counts:
            row["player"] = name
            split_rows.append(row)
        for key, value in audit.items():
            audit_rows.append({"player": name, "audit_item": key, "count": value})
        prepared[name] = (source, records)
        locks.append(lock)
    global_lock = {
        "status": "FROZEN_BEFORE_FOLLOWUP_TEST_SCORING",
        "followup": "multi-pitcher exploratory RQ3 comparison",
        "shortlist_basis": "subset of previously frozen Cole E6 families/representations; no new-pitcher Test result informed the shortlist",
        "conditions": [dict(item) for item in CONDITIONS],
        "targets": list(TARGET_NAMES),
        "players": locks,
    }
    _write_json(output / "selection_lock.json", global_lock)
    _write_csv(output / "split_support.csv", split_rows)
    _write_csv(output / "input_audit.csv", audit_rows)
    _write_csv(output / "input_quality_exclusions.csv", quality_exclusion_rows,
               fields=["player", "pitch_uid", "game_pk", "split", "empty_geometry_frame_indices", "rule", "target_accessed"])

    all_predictions = {}
    feature_rows = []
    fit_rows = []
    curve_rows = []
    dev_targets_by_player = {}
    for source in players:
        name = source["name"]
        _, records = prepared[name]
        statcast = Path(source["statcast_csv"])
        dev = [r for r in records if r["split"] in {"train", "validation"}]
        expected = {r["pitch_uid"]: r for r in records}
        # Development labels are accessed only after the model/split lock exists.
        dev_targets = _read_targets_by_source_line(statcast, dev, expected_by_uid=expected)
        dev_targets_by_player[name] = dev_targets
        prediction_rows, features, fits, curves = _fit_predict_for_player(records, dev_targets, output, name)
        all_predictions.update(prediction_rows)
        feature_rows.extend(features)
        fit_rows.extend(fits)
        curve_rows.extend(curves)

    # Persist the target-free predictions before opening Test target cells.
    prediction_csv_rows = []
    for key in sorted(all_predictions):
        item = all_predictions[key]
        labels = ZONE_LABELS if item["target"] == "zone_id" else BINARY_LABELS
        for index, uid in enumerate(item["pitch_uids"]):
            row = {"player": item["player"], "model_id": item["model_id"], "input_code": item["input_code"],
                   "target": item["target"], "pitch_uid": uid, "game_pk": item["game_pks"][index],
                   "y_pred": int(item["y_pred"][index]), "truth_loaded": False}
            row.update({f"probability_{label}": float(item["probabilities"][index, pos])
                        for pos, label in enumerate(labels)})
            prediction_csv_rows.append(row)
    _write_csv(output / "test_predictions_target_free.csv", prediction_csv_rows)

    access_rows = []
    metrics_rows = []
    per_class_rows = []
    confusion_rows = []
    bootstrap_rows = []
    paired_rows = []
    for source in players:
        name = source["name"]
        _, records = prepared[name]
        test_records = [r for r in records if r["split"] == "test"]
        expected = {r["pitch_uid"]: r for r in records}
        test_targets = _read_targets_by_source_line(Path(source["statcast_csv"]), test_records,
                                                    expected_by_uid=expected)
        access_rows.append({"player": name, "test_target_pitches_read_after_predictions": len(test_targets),
                            "test_games": len({r["game_pk"] for r in test_records}),
                            "target_access_order": "after_test_predictions_target_free.csv was written"})
        y_by_target = {
            target: np.asarray([test_targets[r["pitch_uid"]][target] for r in test_records], dtype=np.int64)
            for target in TARGET_NAMES
        }
        game_ids = [r["game_pk"] for r in test_records]
        results_for_pairing = {}
        for key, item in all_predictions.items():
            if item["player"] != name:
                continue
            target = item["target"]
            labels = ZONE_LABELS if target == "zone_id" else BINARY_LABELS
            y = y_by_target[target]
            if item["pitch_uids"] != [r["pitch_uid"] for r in test_records]:
                raise ValueError(f"Test pitch order differs across candidates: {key}")
            pred = item["y_pred"]
            prob = item["probabilities"]
            result = classification_metrics(y, pred, prob, labels=labels, probabilities_available=True)
            intervals = _bootstrap_metrics(y, pred, prob, game_ids, labels)
            for metric_name, bounds in intervals.items():
                bootstrap_rows.append({"player": name, "model_id": item["model_id"],
                                       "input_code": item["input_code"], "target": target,
                                       "metric": metric_name, "ci_low": bounds[0], "ci_high": bounds[1],
                                       "replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
                                       "cluster": "game_pk"})
            row = {"player": name, "model_id": item["model_id"], "input_code": item["input_code"],
                   "target": target, "split": "test", "support": len(y),
                   "test_games": len(set(game_ids)), "accuracy": result["accuracy"],
                   "macro_f1": result["macro_f1"], "balanced_accuracy": result["balanced_accuracy"],
                   "log_loss": result["log_loss"], "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                   "bootstrap_seed": BOOTSTRAP_SEED,
                   "macro_f1_ci_low": intervals["macro_f1"][0], "macro_f1_ci_high": intervals["macro_f1"][1],
                   "accuracy_ci_low": intervals["accuracy"][0], "accuracy_ci_high": intervals["accuracy"][1],
                   "balanced_accuracy_ci_low": intervals["balanced_accuracy"][0],
                   "balanced_accuracy_ci_high": intervals["balanced_accuracy"][1],
                   "log_loss_ci_low": intervals["log_loss"][0], "log_loss_ci_high": intervals["log_loss"][1],
                   "inference_claim": "exploratory game-cluster bootstrap; Test scores not used for model changes"}
            metrics_rows.append(row)
            for class_row in result["per_class"]:
                raw_zone = RAW_ZONE_ORDER[class_row["class_id"]] if target == "zone_id" else None
                per_class_rows.append({"player": name, "model_id": item["model_id"],
                                       "input_code": item["input_code"], "target": target,
                                       "class_id": class_row["class_id"], "raw_zone": raw_zone, **class_row})
            for i, actual in enumerate(labels):
                for j, predicted in enumerate(labels):
                    confusion_rows.append({"player": name, "model_id": item["model_id"],
                                           "input_code": item["input_code"], "target": target,
                                           "true_class_id": actual,
                                           "true_raw_zone": (RAW_ZONE_ORDER[actual] if target == "zone_id" else ""),
                                           "predicted_class_id": predicted,
                                           "predicted_raw_zone": (RAW_ZONE_ORDER[predicted] if target == "zone_id" else ""),
                                           "count": int(result["confusion"][i, j])})
            results_for_pairing[(item["model_id"], item["input_code"], target)] = (y, pred, prob)

        # Paired differences on identical pitches and resampled Test games.
        pair_specs = (("B1", "NONE", "B2", "C"), ("Q06", "D", "Q06", "D+"),
                      ("Q06", "R_time", "Q07", "K_time"))
        for target in TARGET_NAMES:
            for left_model, left_input, right_model, right_input in pair_specs:
                left = results_for_pairing[(left_model, left_input, target)]
                right = results_for_pairing[(right_model, right_input, target)]
                low, high, positive = _paired_bootstrap_delta(
                    left[0], left[1], left[2], right[1], right[2], game_ids,
                    ZONE_LABELS if target == "zone_id" else BINARY_LABELS,
                )
                paired_rows.append({"player": name, "target": target,
                                    "left_model": left_model, "left_input": left_input,
                                    "right_model": right_model, "right_input": right_input,
                                    "delta_macro_f1_right_minus_left": classification_metrics(
                                        left[0], right[1], right[2],
                                        labels=ZONE_LABELS if target == "zone_id" else BINARY_LABELS,
                                        probabilities_available=True,
                                    )["macro_f1"] - classification_metrics(
                                        left[0], left[1], left[2],
                                        labels=ZONE_LABELS if target == "zone_id" else BINARY_LABELS,
                                        probabilities_available=True,
                                    )["macro_f1"],
                                    "bootstrap_ci_low": low, "bootstrap_ci_high": high,
                                    "bootstrap_fraction_positive": positive,
                                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                                    "bootstrap_seed": BOOTSTRAP_SEED})

    _write_csv(output / "test_metrics.csv", metrics_rows)
    _write_csv(output / "per_class_metrics.csv", per_class_rows)
    _write_csv(output / "confusion_matrices.csv", confusion_rows)
    _write_csv(output / "game_bootstrap_ci.csv", bootstrap_rows)
    _write_csv(output / "paired_comparisons.csv", paired_rows)
    _write_csv(output / "feature_lineage.csv", feature_rows)
    _write_csv(output / "fit_log.csv", fit_rows)
    _write_csv(output / "training_loss.csv", curve_rows)
    _write_csv(output / "test_access_audit.csv", access_rows)
    _write_json(output / "run_manifest.json", {
        "status": "COMPLETED_EXPLORATORY_FOLLOWUP",
        "runtime_python": sys.version,
        "runtime_platform": sys.platform,
        "source_manifest_sha256": _sha256(args.sources_json),
        "selection_lock_sha256": _sha256(output / "selection_lock.json"),
        "input_quality_exclusions_sha256": _sha256(output / "input_quality_exclusions.csv"),
        "test_predictions_sha256": _sha256(output / "test_predictions_target_free.csv"),
        "test_target_access": "Test zones were read after all target-free model predictions were written",
        "prior_test_exposure_exclusion": "all games containing any previously accessed E7 Test pitch or superseded pilot Test pitch were excluded before the new split, fit, and target access",
        "prior_exposure": "Pooled zone counts had been inspected during official-source coverage preflight before the follow-up split lock; results are exploratory",
        "test_retraining_or_tuning_after_score": False,
        "model_conditions": [dict(row) for row in CONDITIONS],
        "test_metrics_rows": len(metrics_rows),
        "test_per_class_rows": len(per_class_rows),
        "test_confusion_rows": len(confusion_rows),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
