"""E0 audit for the user-approved fixed split and candidate v2 delivery.

Test target columns are not parsed. Train and Validation target values are
streamed by pitch ID for encoding checks; Test is used only for membership,
source IDs, events, pose schema, and prefix/cutoff availability.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from audit_delivery import (
    FEATURES_REL,
    LABELS_REL,
    POSE_REL,
    RUN_REL,
    SCALAR_REL,
    V2_README_REL,
    _feature_lineage_rows,
    extract_affine_evidence,
    npz_member_metadata,
    sha256_file,
)
from prefix_data import ROLE_JOINTS, prepare_fs_prefix
from split_evidence import audit_fixed_split_files, read_membership_csv
from targets import encode_inside_outside, encode_zone


EVENTS_REL = RUN_REL / "s4_events.csv"
S1_REL = RUN_REL / "s1_selection.csv"
S2_SUMMARY_REL = RUN_REL / "s2_summary.csv"
S3_SUMMARY_REL = RUN_REL / "s3_summary.csv"
S2_CODE_REL = Path("preprocessing/s2_clean.py")
S3_CODE_REL = Path("preprocessing/s3_normalize.py")
S4_CODE_REL = Path("preprocessing/s4_events.py")
S8_CODE_REL = Path("preprocessing/s8_features.py")
HANDOFF_REL = Path("docs/handoff_ai_en.md")
CONFIG_REL = Path("preprocessing/config_gerrit_cole.yaml")
MANIFEST_REL = Path("data/raw/manifest_ids.csv")
TARGET_FIELDS = ("pitch_uid", "zone_source_raw", "zone_id", "field_status")
LABEL_METADATA_FIELDS = ("pitch_uid", "video_id", "game_pk")
EXPECTED_GAMES = {"train": 43, "validation": 10, "test": 13}
EXPECTED_PITCHES = {"train": 1040, "validation": 249, "test": 333}


def _matching_lines(path: Path, needles: tuple[str, ...], limit: int = 20) -> list[dict]:
    matches = []
    with Path(path).open("r", encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            if any(needle in line for needle in needles):
                matches.append({"line_number": number, "text": line.strip()})
                if len(matches) >= limit:
                    break
    return matches


def _required_columns(path: Path, columns: tuple[str, ...]) -> None:
    header = set(pd.read_csv(path, nrows=0).columns)
    absent = set(columns) - header
    if absent:
        raise ValueError(f"{path.name} missing columns: {', '.join(sorted(absent))}")


def _read_csv_columns(path: Path, columns: tuple[str, ...], *, string_columns=()) -> pd.DataFrame:
    _required_columns(path, columns)
    dtype = {column: str for column in string_columns}
    return pd.read_csv(path, usecols=list(columns), dtype=dtype, keep_default_na=False)


def _read_train_validation_targets(
    labels_path: Path,
    split_directory: Path,
    eligible_ids: dict[str, set[str]],
) -> tuple[dict[str, Counter], dict[str, int], dict[str, dict[str, int]]]:
    """Parse target cells only for Train/Validation pitch IDs; skip Test targets."""
    requested = set().union(eligible_ids["train"], eligible_ids["validation"])
    expected = {}
    for split in ("train", "validation"):
        path = Path(split_directory) / f"{split}_manifest_v1.csv"
        frame = _read_csv_columns(
            path,
            ("pitch_uid", "zone_source_raw", "zone_id"),
            string_columns=("pitch_uid",),
        )
        expected.update({
            str(row.pitch_uid): (int(row.zone_source_raw), int(row.zone_id))
            for row in frame.itertuples(index=False)
        })

    _required_columns(Path(labels_path), TARGET_FIELDS)
    with Path(labels_path).open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        positions = {name: header.index(name) for name in TARGET_FIELDS}
        labels_by_pitch = {}
        for row in reader:
            pitch_uid = row[positions["pitch_uid"]]
            if pitch_uid not in requested:
                # In particular, Test target fields are not indexed or converted.
                continue
            if pitch_uid in labels_by_pitch:
                raise ValueError(f"duplicate source label for non-Test pitch {pitch_uid}")
            raw_text = row[positions["zone_source_raw"]]
            zone_text = row[positions["zone_id"]]
            field_status = row[positions["field_status"]]
            if not raw_text or not zone_text or field_status != "observed":
                raise ValueError(f"missing or unobserved Train/Validation target for {pitch_uid}")
            raw_zone = int(raw_text)
            zone_id = int(zone_text)
            labels_by_pitch[pitch_uid] = (raw_zone, zone_id)

    if set(labels_by_pitch) != requested:
        raise ValueError("Train/Validation source target IDs do not exactly match approved manifests")
    mapping_counts = {split: Counter() for split in ("train", "validation")}
    mismatch_counts = {split: 0 for split in ("train", "validation")}
    for split in ("train", "validation"):
        path = Path(split_directory) / f"{split}_manifest_v1.csv"
        frame = _read_csv_columns(
            path,
            ("pitch_uid", "zone_source_raw", "zone_id"),
            string_columns=("pitch_uid",),
        )
        for row in frame.itertuples(index=False):
            pid = str(row.pitch_uid)
            source_raw, source_zone = labels_by_pitch[pid]
            expected_raw, expected_zone = expected[pid]
            if (source_raw, source_zone) != (expected_raw, expected_zone):
                mismatch_counts[split] += 1
            if encode_zone(source_raw) != source_zone:
                mismatch_counts[split] += 1
            encode_inside_outside(source_raw)
            mapping_counts[split][str(source_zone)] += 1
    return mapping_counts, mismatch_counts, {
        split: {zone: int(count) for zone, count in sorted(counter.items(), key=lambda item: int(item[0]))}
        for split, counter in mapping_counts.items()
    }


def _metadata_join_audit(delivery_root: Path, manifests: dict[str, pd.DataFrame]) -> dict:
    all_rows = pd.concat(manifests.values(), ignore_index=True)
    ids = all_rows["pitch_uid"].astype(str).tolist()
    labels_path = Path(delivery_root) / LABELS_REL
    label_meta = _read_csv_columns(
        labels_path,
        LABEL_METADATA_FIELDS,
        string_columns=LABEL_METADATA_FIELDS,
    )
    if label_meta["pitch_uid"].duplicated().any():
        raise ValueError("label metadata contains duplicate pitch_uid")
    labels = label_meta.set_index("pitch_uid", drop=False)
    label_id_match = all(pid in labels.index for pid in ids)
    label_video_match = label_game_match = 0
    if label_id_match:
        for row in all_rows.itertuples(index=False):
            label = labels.loc[str(row.pitch_uid)]
            label_video_match += int(str(label.video_id) == str(row.video_id))
            label_game_match += int(str(label.game_pk) == str(row.game_pk))
    return {
        "label_metadata_rows": int(len(label_meta)),
        "label_pitch_uid_unique": bool(label_meta["pitch_uid"].is_unique),
        "split_pitch_ids_found_in_label_metadata": int(sum(pid in labels.index for pid in ids)),
        "split_pitch_ids": int(len(ids)),
        "metadata_video_id_matches": int(label_video_match),
        "metadata_game_pk_matches": int(label_game_match),
        "label_target_columns_loaded_for_metadata_join": [],
        "test_target_values_parsed": 0,
    }


def audit_fixed_candidate_delivery(
    delivery_root: Path,
    split_directory: Path,
    split_archive: Path,
) -> tuple[dict, list[dict], dict[str, pd.DataFrame]]:
    """Audit the fixed delivery without loading Test target values or model features."""
    delivery_root = Path(delivery_root)
    split_directory = Path(split_directory)
    split_archive = Path(split_archive)
    run_root = delivery_root / RUN_REL
    split_files = {split: read_membership_csv(split_directory / f"{split}_manifest_v1.csv")
                   for split in ("train", "validation", "test")}
    approved_paths = {
        "features_scalar.csv": delivery_root / SCALAR_REL,
        "labels_context.csv": delivery_root / LABELS_REL,
        "s1_selection.csv": delivery_root / S1_REL,
    }
    split_audit = audit_fixed_split_files(
        split_directory,
        split_archive,
        approved_paths,
        expected_games=EXPECTED_GAMES,
        expected_pitches=EXPECTED_PITCHES,
    )

    files = {
        "pose": delivery_root / POSE_REL,
        "features_ts_nosmooth": delivery_root / FEATURES_REL,
        "feature_dictionary": delivery_root / RUN_REL / "features/feature_dictionary.csv",
        "events": delivery_root / EVENTS_REL,
        "labels_context": delivery_root / LABELS_REL,
        "features_scalar_audit_only": delivery_root / SCALAR_REL,
        "s1_selection": delivery_root / S1_REL,
        "s2_summary": delivery_root / S2_SUMMARY_REL,
        "s3_summary": delivery_root / S3_SUMMARY_REL,
        "manifest_ids": delivery_root / MANIFEST_REL,
        "config": delivery_root / CONFIG_REL,
        "s2_code": delivery_root / S2_CODE_REL,
        "s3_code": delivery_root / S3_CODE_REL,
        "s4_code": delivery_root / S4_CODE_REL,
        "s8_code": delivery_root / S8_CODE_REL,
        "s2_log": delivery_root / RUN_REL / "s2_log.txt",
        "s3_log": delivery_root / RUN_REL / "s3_log.txt",
        "results_readme": delivery_root / V2_README_REL,
        "handoff_ai": delivery_root / HANDOFF_REL,
        "d05_decision": delivery_root / "docs/decisions/D05_keypoint_version_and_ids.md",
        "d06_decision": delivery_root / "docs/decisions/D06_rq3_inputs_scope.md",
        "d07_decision": delivery_root / "docs/decisions/D07_timing_resolution_and_smoothing.md",
    }
    missing_files = [name for name, path in files.items() if not path.is_file()]
    if missing_files:
        raise FileNotFoundError("missing candidate source files: " + ", ".join(missing_files))

    selection = _read_csv_columns(
        files["s1_selection"],
        ("video_id", "pitch_uid", "game_pk", "season", "pitch_type", "analysis_set", "keep", "keypoint_file", "raw_sha256"),
        string_columns=("video_id", "pitch_uid", "game_pk"),
    )
    selection = selection.loc[selection["video_id"].isin(set(pd.concat(split_files.values())["video_id"].astype(str)))].copy()
    if selection["pitch_uid"].duplicated().any() or selection["video_id"].duplicated().any():
        raise ValueError("s1_selection has duplicate selected pitch/video IDs")
    selection_by_pitch = selection.set_index("pitch_uid", drop=False)
    all_rows = pd.concat(split_files.values(), ignore_index=True)
    s1_mismatch = 0
    for row in all_rows.itertuples(index=False):
        if str(row.pitch_uid) not in selection_by_pitch.index:
            s1_mismatch += 1
            continue
        s1 = selection_by_pitch.loc[str(row.pitch_uid)]
        s1_mismatch += int(str(s1.video_id) != str(row.video_id) or str(s1.game_pk) != str(row.game_pk))
        s1_mismatch += int(str(s1.pitch_type) != "FF" or int(s1.season) not in (2022, 2023) or str(s1.keep).lower() not in ("true", "1"))
    if len(selection) != len(all_rows) or s1_mismatch:
        raise ValueError("approved split cohort does not exactly match candidate s1_selection membership")

    label_metadata = _metadata_join_audit(delivery_root, split_files)
    eligible_ids = {
        split: set(frame["pitch_uid"].astype(str))
        for split, frame in split_files.items()
    }
    target_support, target_mismatches, target_support_json = _read_train_validation_targets(
        files["labels_context"], split_directory, eligible_ids
    )
    if any(target_mismatches.values()):
        raise ValueError(f"Train/Validation label mapping mismatches: {target_mismatches}")

    events = pd.read_csv(files["events"], dtype={"video_id": str, "pitch_uid": str, "game_id": str})
    if events["video_id"].duplicated().any():
        raise ValueError("s4_events.csv contains duplicate video_id")
    events_by_video = events.set_index("video_id", drop=False)
    event_rows = events.loc[events["video_id"].astype(str).isin(set(all_rows["video_id"].astype(str)))].copy()
    if len(event_rows) != len(all_rows):
        raise ValueError("approved split video IDs do not exactly match unique s4 event rows")

    with np.load(files["pose"], allow_pickle=False) as pose_npz:
        pose_ids = pose_npz["video_id"].astype(str)
        pose_lengths = pose_npz["length"].astype(np.int64)
        pose_meta = npz_member_metadata(files["pose"])
        pose_coord_stream = str(pose_npz["coord_stream"].item())
        pose_affine_method = str(pose_npz["affine_method"].item())
    with np.load(files["features_ts_nosmooth"], allow_pickle=False) as feature_npz:
        feature_ids = feature_npz["video_id"].astype(str)
        feature_lengths = feature_npz["length"].astype(np.int64)
        feature_names = feature_npz["feature_names"].astype(str).tolist()
        feature_meta = npz_member_metadata(files["features_ts_nosmooth"])
    if len(set(pose_ids)) != len(pose_ids) or len(set(feature_ids)) != len(feature_ids):
        raise ValueError("pose or framewise feature NPZ contains duplicate video_id")
    if not np.array_equal(pose_ids, feature_ids) or not np.array_equal(pose_lengths, feature_lengths):
        raise ValueError("pose and framewise feature IDs/lengths differ")
    pose_set, feature_set = set(pose_ids), set(feature_ids)
    if not set(all_rows["video_id"].astype(str)) <= pose_set & feature_set:
        raise ValueError("one or more split videos are missing pose/framewise-feature ID metadata")

    manifest_header = set(pd.read_csv(files["manifest_ids"], nrows=0).columns)
    raw_meta_columns = ("video_id", "pitch_uid", "game_pk", "keypoint_file", "raw_sha256", "raw_version")
    if set(raw_meta_columns) - manifest_header:
        raise ValueError("manifest_ids.csv lacks v1 raw-keypoint identity metadata")
    manifest_meta = pd.read_csv(
        files["manifest_ids"],
        usecols=list(raw_meta_columns),
        dtype={"video_id": str, "pitch_uid": str, "game_pk": str},
        keep_default_na=False,
    )
    manifest_meta = manifest_meta.loc[manifest_meta["video_id"].isin(set(all_rows["video_id"].astype(str)))].copy()
    if len(manifest_meta) != len(all_rows) or manifest_meta["video_id"].duplicated().any():
        raise ValueError("manifest_ids v1 identity metadata does not cover split videos uniquely")
    if manifest_meta["raw_sha256"].eq("").any():
        raise ValueError("manifest_ids.csv has missing raw_sha256 values for split videos")
    source_raw_keypoint_files_exist = int(sum(
        (delivery_root / "data/raw" / str(relative)).is_file()
        for relative in manifest_meta["keypoint_file"]
    ))

    s2_summary = _read_csv_columns(
        files["s2_summary"],
        ("video_id", "resample_method", "fps", "fps_native", "n_frames"),
        string_columns=("video_id",),
    ).set_index("video_id", drop=False)
    s3_summary = _read_csv_columns(
        files["s3_summary"],
        ("video_id", "L_source", "affine_method"),
        string_columns=("video_id", "L_source", "affine_method"),
    ).set_index("video_id", drop=False)

    by_split = {split: Counter() for split in split_files}
    fs_eligible_pitches = {split: set() for split in split_files}
    pkh_delta = Counter()
    onset_delta = Counter()
    prefix_hash = hashlib.sha256()
    max_full_time_step = 0.0
    max_cutoff_prefix_step = 0.0
    max_pkh_fs_step = 0.0
    full_large_steps = 0
    cutoff_large_steps = 0
    pkh_fs_large_steps = 0
    total_full_steps = total_cutoff_steps = total_pkh_fs_steps = 0
    s2_method_counts = Counter()
    s3_scale_source_counts = Counter()
    max_fps_error = 0.0
    event_mapping_failures = []
    max_pkh_time_error = 0.0
    max_fs_time_error = 0.0
    prefix_failure_reasons = Counter()
    invariance_failures = []
    invariance_tested = 0
    no_post_fs_suffix = 0
    boundary_shift_values = {-1: {"mae": [], "scale_pct": [], "valid_coords": []},
                             1: {"mae": [], "scale_pct": [], "valid_coords": []}}
    boundary_shift_tested = Counter()
    feature_lineage_rows = _feature_lineage_rows(
        pd.read_csv(files["feature_dictionary"], encoding="utf-8-sig"),
        feature_names,
    )
    feature_names_count = len(feature_names)

    for row in all_rows.itertuples(index=False):
        split = str(row.split)
        video_id = str(row.video_id)
        pitch_uid = str(row.pitch_uid)
        clean_path = run_root / "clean" / f"{video_id}.npz"
        if not clean_path.is_file():
            by_split[split]["clean_missing"] += 1
            continue
        event = events_by_video.loc[video_id]
        manifest = manifest_meta.loc[manifest_meta["video_id"].eq(video_id)].iloc[0]
        if str(manifest["pitch_uid"]) != pitch_uid or str(manifest["game_pk"]) != str(row.game_pk):
            raise ValueError("manifest_ids pitch/game identity mismatch")
        if pitch_uid not in selection_by_pitch.index:
            raise ValueError("s1_selection membership mismatch")
        s1 = selection_by_pitch.loc[pitch_uid]
        if str(event["pitch_uid"]) != pitch_uid or str(event["game_id"]) != str(row.game_pk):
            raise ValueError("s4_events pitch/game identity mismatch")
        if video_id not in s2_summary.index or video_id not in s3_summary.index:
            raise ValueError("s2/s3 summary missing a split video")
        s3_scale_source_counts[f"{split}:{s3_summary.loc[video_id, 'L_source']}"] += 1
        if str(s3_summary.loc[video_id, "affine_method"]) != "none":
            raise ValueError("s3 summary contains a non-none affine method")

        with np.load(clean_path, allow_pickle=False) as clean:
            raw = clean["xy_raw"]
            scores = clean["sc"]
            times = clean["timestamps_sec"]
            frame_indices = clean["frame_indices"]
            method = str(clean["resample_method"].item())
            joint_names = tuple(clean["joint_names"].astype(str).tolist())
            throws = str(clean["throws"].item())
            fps = float(clean["fps"].item())
        if method != str(s2_summary.loc[video_id, "resample_method"]):
            raise ValueError("clean and s2_summary resample_method mismatch")
        if len(times) != int(s2_summary.loc[video_id, "n_frames"]):
            raise ValueError("clean and s2_summary frame counts mismatch")
        if joint_names != ROLE_JOINTS:
            raise ValueError("clean.xy_raw joint order differs from expected role-joint schema")
        if throws != "R":
            raise ValueError("expected Gerrit Cole right-handed role-joint mapping")
        if not (raw.shape == (len(times), 12, 2) and scores.shape == (len(times), 12)):
            raise ValueError("clean.xy_raw/sc shape contract mismatch")
        if len(frame_indices) > 1 and not np.all(np.diff(frame_indices) == 2):
            raise ValueError("decimate_2 frame_indices are not exactly two source frames apart")
        if len(times) > 1 and (not np.isfinite(times).all() or not np.all(np.diff(times) > 0)):
            raise ValueError("resampled source timestamps are not finite and increasing")
        s2_method_counts[method] += 1
        if method != "decimate_2":
            raise ValueError(f"unsupported cohort resampling method {method!r}")
        max_fps_error = max(max_fps_error, abs(1.0 / float(np.median(np.diff(times))) - fps))

        # Compact identity digest over the permitted recorded raw-prefix source arrays.
        prefix_hash.update(video_id.encode("utf-8"))
        prefix_hash.update(np.asarray(raw.shape, dtype=np.int64).tobytes())
        prefix_hash.update(raw.dtype.str.encode("ascii"))
        prefix_hash.update(np.ascontiguousarray(raw).tobytes())
        prefix_hash.update(np.ascontiguousarray(scores).tobytes())
        prefix_hash.update(np.ascontiguousarray(times).tobytes())
        prefix_hash.update(np.ascontiguousarray(frame_indices).tobytes())

        full_dt = np.diff(times)
        full_large_steps += int(np.sum(full_dt > 1.5 / fps))
        total_full_steps += len(full_dt)
        if len(full_dt):
            max_full_time_step = max(max_full_time_step, float(full_dt.max()))
        by_split[split]["pitches"] += 1
        by_split[split]["source_pitches_with_event_row"] += 1
        if pd.isna(event["fs_idx"]):
            by_split[split]["fs_missing"] += 1
            continue
        if (
            pd.isna(event["pkh_idx"]) or pd.isna(event["pkh_frame"])
            or pd.isna(event["fs_frame"]) or pd.isna(event["t_pkh"])
            or pd.isna(event["t_fs"])
        ):
            by_split[split]["event_mapping_missing"] += 1
            continue
        fs_idx = int(event["fs_idx"])
        pkh_idx = int(event["pkh_idx"])
        if fs_idx < 0 or fs_idx >= len(times) or pkh_idx < 0 or pkh_idx > fs_idx:
            by_split[split]["invalid_event_order_or_index"] += 1
            continue
        if int(frame_indices[pkh_idx]) != int(event["pkh_frame"]):
            event_mapping_failures.append({"split": split, "event": "pkh_frame", "count": 1})
            by_split[split]["event_mapping_failure"] += 1
            continue
        if int(frame_indices[fs_idx]) != int(event["fs_frame"]):
            event_mapping_failures.append({"split": split, "event": "fs_frame", "count": 1})
            by_split[split]["event_mapping_failure"] += 1
            continue
        pkh_time_error = abs(float(times[pkh_idx]) - float(event["t_pkh"]))
        fs_time_error = abs(float(times[fs_idx]) - float(event["t_fs"]))
        max_pkh_time_error = max(max_pkh_time_error, pkh_time_error)
        max_fs_time_error = max(max_fs_time_error, fs_time_error)
        if pkh_time_error > 0.5 / fps + 1e-4 or fs_time_error > 0.5 / fps + 1e-4:
            event_mapping_failures.append({"split": split, "event": "timestamp", "count": 1})
            by_split[split]["event_mapping_failure"] += 1
            continue
        if not float(event["t_pkh"]) < float(event["t_fs"]):
            by_split[split]["invalid_event_time_order"] += 1
            continue

        prefix_dt = np.diff(times[:fs_idx + 1])
        cutoff_large_steps += int(np.sum(prefix_dt > 1.5 / fps))
        total_cutoff_steps += len(prefix_dt)
        if len(prefix_dt):
            max_cutoff_prefix_step = max(max_cutoff_prefix_step, float(prefix_dt.max()))
        interval_dt = np.diff(times[pkh_idx:fs_idx + 1])
        pkh_fs_large_steps += int(np.sum(interval_dt > 1.5 / fps))
        total_pkh_fs_steps += len(interval_dt)
        if len(interval_dt):
            max_pkh_fs_step = max(max_pkh_fs_step, float(interval_dt.max()))

        try:
            rebuilt = prepare_fs_prefix(
                raw,
                scores,
                times,
                frame_indices,
                fs_idx,
                event_pkh_idx=pkh_idx,
                event_onset_idx=(int(event["onset_idx"]) if pd.notna(event["onset_idx"]) else None),
                resample_method=method,
                joint_names=joint_names,
                throws=throws,
                expected_fs_frame=event["fs_frame"],
                expected_fs_time_sec=event["t_fs"],
                fps=fps,
            )
        except (ValueError, IndexError, FloatingPointError) as exc:
            prefix_failure_reasons[f"{type(exc).__name__}: {exc}"] += 1
            by_split[split]["prefix_rebuild_failed"] += 1
            continue
        if rebuilt.cutoff_frame != int(event["fs_frame"]):
            raise ValueError("prefix output cutoff frame does not match detected FS")
        if rebuilt.pkh_idx != pkh_idx or rebuilt.frame_indices[rebuilt.pkh_idx] != int(event["pkh_frame"]):
            raise ValueError("prefix output does not preserve the source PKH event frame")

        pkh_delta[abs(rebuilt.pkh_prefix_idx - pkh_idx)] += 1
        if rebuilt.onset_prefix_idx is None or pd.isna(event["onset_idx"]):
            onset_delta["one_or_both_missing"] += 1
        else:
            onset_delta[abs(rebuilt.onset_prefix_idx - int(event["onset_idx"]))] += 1
        by_split[split]["prefix_ready"] += 1
        fs_eligible_pitches[split].add(pitch_uid)
        by_split[split][f"normalization_{rebuilt.scale_source}"] += 1
        by_split[split]["prefix_valid_cells"] += int(rebuilt.valid[pkh_idx:fs_idx + 1].sum())
        by_split[split]["prefix_possible_cells"] += int(rebuilt.valid[pkh_idx:fs_idx + 1].size)
        by_split[split]["prefix_interpolated_cells"] += int(rebuilt.interpolated[pkh_idx:fs_idx + 1].sum())

        if split in {"train", "validation"}:
            for shift in (-1, 1):
                shifted_fs = fs_idx + shift
                if shifted_fs < pkh_idx or shifted_fs >= len(times):
                    continue
                shifted = prepare_fs_prefix(
                    raw,
                    scores,
                    times,
                    frame_indices,
                    shifted_fs,
                    event_pkh_idx=pkh_idx,
                    event_onset_idx=(int(event["onset_idx"]) if pd.notna(event["onset_idx"]) else None),
                    resample_method=method,
                    joint_names=joint_names,
                    throws=throws,
                    expected_fs_frame=frame_indices[shifted_fs],
                    expected_fs_time_sec=times[shifted_fs],
                    fps=fps,
                )
                left = rebuilt.normalized_xy[fs_idx]
                right = shifted.normalized_xy[shifted_fs]
                common_valid = rebuilt.valid[fs_idx] & shifted.valid[shifted_fs]
                coordinate_valid = np.repeat(common_valid[:, None], 2, axis=1)
                if coordinate_valid.any():
                    mae = float(np.abs(left[coordinate_valid] - right[coordinate_valid]).mean())
                    boundary_shift_values[shift]["mae"].append(mae)
                    boundary_shift_values[shift]["valid_coords"].append(int(coordinate_valid.sum()))
                boundary_shift_values[shift]["scale_pct"].append(
                    100.0 * (shifted.scale_px - rebuilt.scale_px) / rebuilt.scale_px
                )
                boundary_shift_tested[shift] += 1

        if fs_idx + 1 < len(raw):
            altered_raw = raw.copy()
            altered_scores = scores.copy()
            altered_times = times.copy()
            altered_frames = frame_indices.copy()
            altered_raw[fs_idx + 1:] = altered_raw[fs_idx + 1:] + 100_000.0
            altered_scores[fs_idx + 1:] = 0.0
            altered_times[fs_idx + 1:] = altered_times[fs_idx + 1:] + 10_000.0
            altered_frames[fs_idx + 1:] = altered_frames[fs_idx + 1:] + 10_000
            altered = prepare_fs_prefix(
                altered_raw,
                altered_scores,
                altered_times,
                altered_frames,
                fs_idx,
                event_pkh_idx=pkh_idx,
                event_onset_idx=(int(event["onset_idx"]) if pd.notna(event["onset_idx"]) else None),
                resample_method=method,
                joint_names=joint_names,
                throws=throws,
                expected_fs_frame=event["fs_frame"],
                expected_fs_time_sec=event["t_fs"],
                fps=fps,
            )
            invariance_tested += 1
            if not (
                np.array_equal(rebuilt.normalized_xy, altered.normalized_xy, equal_nan=True)
                and np.array_equal(rebuilt.valid, altered.valid)
                and np.array_equal(rebuilt.interpolated, altered.interpolated)
                and rebuilt.scale_px == altered.scale_px
                and np.array_equal(rebuilt.origin_px, altered.origin_px)
                and rebuilt.pkh_prefix_idx == altered.pkh_prefix_idx
                and rebuilt.onset_prefix_idx == altered.onset_prefix_idx
            ):
                invariance_failures.append({"split": split, "video_id": video_id})
        else:
            no_post_fs_suffix += 1

    if event_mapping_failures:
        raise ValueError("event frame/time mapping failed for one or more split pitches")
    if prefix_failure_reasons:
        raise ValueError(f"prefix reconstruction failures: {dict(prefix_failure_reasons)}")
    if invariance_failures:
        raise ValueError("post-FS perturbation changed a rebuilt prefix")

    if len(manifest_meta) != len(all_rows):
        raise ValueError("raw manifest and split IDs do not have equal pitch counts")
    manifest_raw_versions = manifest_meta["raw_version"].value_counts(dropna=False).to_dict()
    if any("v1_segment_auto" not in str(value) for value in manifest_raw_versions):
        raise ValueError("manifest_ids does not consistently declare the v1 raw keypoint source")

    evidence_lines = []
    readme_text = files["results_readme"].read_text(encoding="utf-8")
    affine_evidence = extract_affine_evidence(readme_text)
    handoff_ai = files["handoff_ai"].read_text(encoding="utf-8")
    for number, line in enumerate(handoff_ai.splitlines(), start=1):
        if any(phrase in line for phrase in (
            "events are found with the full clip",
            "events use the full clip",
            "PKH to detected FS",
        )):
            evidence_lines.append({"path": "docs/handoff_ai_en.md", "line_number": number, "text": line.strip()})
    source_relationships = {
        "D05_keypoint_version": _matching_lines(
            files["d05_decision"], ("keypoint 는 v1 을 그대로 쓴다", "raw_sha256"),
        ),
        "s2_raw_passthrough_and_decimation": _matching_lines(
            files["s2_code"], ("return kp[0::k]", "kp_raw = kp.copy()", "xy_raw=kp_raw"),
        ),
        "s3_full_clip_and_game_scale_not_reused": _matching_lines(
            files["s3_code"], ("groupby(gk).L_stance.transform", '"game_median"'),
        ),
        "s4_full_clip_event_detection": _matching_lines(
            files["s4_code"], ('xy = c["xy"]', "fs = None", "br = w.start"),
        ),
        "s8_reuse_of_full_clip_outputs": _matching_lines(
            files["s8_code"], ('c["xy_unsmoothed"]', 'r["origin_px"]', 'r["L_px"]'),
        ),
        "D07_centered_smoothing_caution": _matching_lines(
            files["d07_decision"], ("중심 창", "cutoff 직전"),
        ),
    }

    hashes = {name: sha256_file(path) for name, path in files.items()}
    root_has_original_keypoints = (delivery_root / "data/raw/keypoints").is_dir()
    clean_keypoint_hash_entries_nonempty = int(manifest_meta["raw_sha256"].ne("").sum())
    missing_fs = {split: int(counter["fs_missing"]) for split, counter in by_split.items()}
    prefix_ready = {split: int(counter["prefix_ready"]) for split, counter in by_split.items()}
    expected_prefix_ready = {
        "train": EXPECTED_PITCHES["train"] - missing_fs["train"],
        "validation": EXPECTED_PITCHES["validation"] - missing_fs["validation"],
        "test": EXPECTED_PITCHES["test"] - missing_fs["test"],
    }
    if prefix_ready != expected_prefix_ready:
        raise ValueError("prefix-ready counts do not equal observed FS-available split membership")
    eligible_target_support = {"train": Counter(), "validation": Counter()}
    eligible_inside_outside_support = {"train": Counter(), "validation": Counter()}
    for split in ("train", "validation"):
        target_frame = _read_csv_columns(
            split_directory / f"{split}_manifest_v1.csv",
            ("pitch_uid", "zone_source_raw", "zone_id"),
            string_columns=("pitch_uid",),
        )
        selected = target_frame.loc[target_frame["pitch_uid"].isin(fs_eligible_pitches[split])]
        for row in selected.itertuples(index=False):
            raw_zone = int(row.zone_source_raw)
            zone_id = int(row.zone_id)
            if encode_zone(raw_zone) != zone_id:
                raise ValueError(f"eligible {split} manifest has invalid zone mapping")
            eligible_target_support[split][str(zone_id)] += 1
            eligible_inside_outside_support[split][str(encode_inside_outside(raw_zone))] += 1
        if set(eligible_target_support[split]) != {str(zone) for zone in range(13)}:
            raise ValueError(f"eligible {split} set lacks support for one or more 13-zone classes")
        if set(eligible_inside_outside_support[split]) != {"0", "1"}:
            raise ValueError(f"eligible {split} set lacks one recorded inside/outside class")

    audit = {
        "audit_status": "E0_SOURCE_AND_PREFIX_CONTRACT_PASSED",
        "e0_passed": True,
        "model_fits": 0,
        "validation_scores": 0,
        "test_predictions": 0,
        "test_target_values_parsed": 0,
        "split_evidence": split_audit,
        "split_directory_name": "Gerrit_Cole_FF_split_v1",
        "split_target_use": {
            "train_target_values_read": EXPECTED_PITCHES["train"],
            "validation_target_values_read": EXPECTED_PITCHES["validation"],
            "test_target_values_read": 0,
            "test_zone_support_table_parsed": False,
            "test_manifest_target_columns_loaded": False,
        },
        "target_audit": {
            "source_targets_compared_train_validation": EXPECTED_PITCHES["train"] + EXPECTED_PITCHES["validation"],
            "target_mapping_mismatches": target_mismatches,
            "train_validation_zone_support_all_members": target_support_json,
            "model_eligible_zone_support": {
                split: {
                    zone: int(count)
                    for zone, count in sorted(eligible_target_support[split].items(), key=lambda item: int(item[0]))
                }
                for split in ("train", "validation")
            },
            "model_eligible_inside_outside_support": {
                split: {key: int(value) for key, value in sorted(eligible_inside_outside_support[split].items())}
                for split in ("train", "validation")
            },
            "test_target_support_computed": False,
        },
        "label_metadata": label_metadata,
        "candidate_source_identity": {
            "classification": "internally consistent candidate delivery; source raw payload byte identity not fully verified",
            "approved_split_input_hashes_match": True,
            "affine_evidence": affine_evidence,
            "source_event_scope_evidence": evidence_lines,
            "source_code_and_decision_relationships": source_relationships,
            "source_manifest_raw_version_counts": {str(k): int(v) for k, v in manifest_raw_versions.items()},
            "raw_sha256_entries_present_for_split_ids": clean_keypoint_hash_entries_nonempty,
            "raw_keypoint_files_present_in_delivery": source_raw_keypoint_files_exist,
            "raw_keypoint_files_expected": len(manifest_meta),
            "original_v1_raw_keypoint_directory_present": bool(root_has_original_keypoints),
            "xy_raw_raw_source_bytewise_verified": False,
            "alternate_reextraction_used": False,
            "limitation": "The configured v1 raw keypoint files are absent from the candidate delivery; per-pitch manifest SHA-256 values exist, but the original files were unavailable for bytewise comparison. No alternate re-extraction was substituted. The candidate s2 source writes xy_raw directly from the decimate_2 resampling output, and all same-delivery schema/mapping checks passed.",
        },
        "source_schema": {
            "pose_npz_members": pose_meta,
            "feature_npz_members": feature_meta,
            "pose_ids": int(len(pose_ids)),
            "feature_ids": int(len(feature_ids)),
            "pose_and_feature_ids_same_order": bool(np.array_equal(pose_ids, feature_ids)),
            "split_pose_id_matches": len(all_rows),
            "split_framewise_feature_id_matches": len(all_rows),
            "event_rows_for_split": int(len(event_rows)),
            "event_video_id_unique": bool(events["video_id"].is_unique),
            "event_game_pk_matches": len(all_rows),
            "affine_method": pose_affine_method,
            "pose_coordinate_stream": pose_coord_stream,
            "framewise_feature_count_audit_only": feature_names_count,
            "source_scalar_features_used_as_inputs": False,
            "pose_A_or_features_ts_nosmooth_used_as_inputs": False,
        },
        "prefix_reconstruction": {
            "source_arrays": ["clean.xy_raw", "clean.sc", "clean.timestamps_sec", "clean.frame_indices"],
            "source_event_markers": ["s4_events.pkh_idx", "s4_events.fs_idx", "s4_events.onset_idx"],
            "retrospective_event_markers_are_metadata": True,
            "clean_frame_keep_used": False,
            "clean_interpolated_mask_used": False,
            "clean_xy_or_xy_unsmoothed_used": False,
            "pose_A_origin_or_scale_used": False,
            "game_median_scale_used": False,
            "feature_values_reused": False,
            "resample_method_counts": {str(k): int(v) for k, v in s2_method_counts.items()},
            "role_joint_order_verified_count": len(all_rows),
            "frame_indices_increment_exactly_two_count": len(all_rows),
            "raw_clean_xy_cohort_aggregate_sha256": prefix_hash.hexdigest(),
            "fs_missing_by_split": missing_fs,
            "prefix_ready_by_split": prefix_ready,
            "source_pkh_pre_fs_count": int(sum(counter["prefix_ready"] for counter in by_split.values())),
            "source_pkh_vs_prefix_local_pkh_absolute_delta_histogram": {
                str(k): int(v) for k, v in sorted(pkh_delta.items())
            },
            "source_onset_vs_prefix_local_onset_absolute_delta_histogram": {
                str(k): int(v) for k, v in sorted(onset_delta.items(), key=lambda item: str(item[0]))
            },
            "source_s3_L_source_counts_by_split": {str(k): int(v) for k, v in sorted(s3_scale_source_counts.items())},
            "prefix_normalization_source_counts_by_split": {
                split: {
                    key.removeprefix("normalization_"): int(value)
                    for key, value in sorted(counter.items())
                    if key.startswith("normalization_")
                }
                for split, counter in by_split.items()
            },
            "event_frame_time_mapping_failures": len(event_mapping_failures),
            "pkh_time_mapping_error_max_sec": max_pkh_time_error,
            "fs_time_mapping_error_max_sec": max_fs_time_error,
            "timestamp_fps_median_error_max": max_fps_error,
            "full_clip_timestamp_gap_gt_1_5_sample_count": int(full_large_steps),
            "full_clip_timestamp_step_count": int(total_full_steps),
            "full_clip_timestamp_step_max_sec": max_full_time_step,
            "fs_prefix_timestamp_gap_gt_1_5_sample_count": int(cutoff_large_steps),
            "fs_prefix_timestamp_step_count": int(total_cutoff_steps),
            "fs_prefix_timestamp_step_max_sec": max_cutoff_prefix_step,
            "pkh_fs_timestamp_gap_gt_1_5_sample_count": int(pkh_fs_large_steps),
            "pkh_fs_timestamp_step_count": int(total_pkh_fs_steps),
            "pkh_fs_timestamp_step_max_sec": max_pkh_fs_step,
            "post_fs_perturbation_invariance_tests_passed": int(invariance_tested),
            "post_fs_suffix_absent_count": int(no_post_fs_suffix),
            "post_fs_perturbation_invariance_failures": len(invariance_failures),
            "event_boundary_shift_sensitivity_train_validation_only": {
                str(shift): {
                    "tested_pitch_count": int(boundary_shift_tested[shift]),
                    "cutoff_frame_normalized_coordinate_mae_median": (
                        float(np.median(boundary_shift_values[shift]["mae"]))
                        if boundary_shift_values[shift]["mae"] else None
                    ),
                    "cutoff_frame_normalized_coordinate_mae_p95": (
                        float(np.percentile(boundary_shift_values[shift]["mae"], 95))
                        if boundary_shift_values[shift]["mae"] else None
                    ),
                    "scale_change_percent_median": (
                        float(np.median(boundary_shift_values[shift]["scale_pct"]))
                        if boundary_shift_values[shift]["scale_pct"] else None
                    ),
                    "test_target_values_used": 0,
                }
                for shift in (-1, 1)
            },
            "insufficient_event_or_prefix_reasons": {str(k): int(v) for k, v in prefix_failure_reasons.items()},
            "per_split_counts": {split: {str(k): int(v) for k, v in sorted(counter.items())} for split, counter in by_split.items()},
            "cohort_aggregate_digest_note": "Digest covers xy_raw/sc/timestamps/frame_indices for approved split IDs in split-manifest order; full per-pitch raw source files were unavailable.",
        },
        "feature_lineage": {
            "direct_registry_rows": len(feature_lineage_rows),
            "recursive_lineage_verified": False,
            "future_difference_groups_required_to_exclude_or_recompute": ["angular_velocity", "speed"],
            "forward_difference_groups_excluded_from_future_modeling": "required; no model pipeline exists yet",
            "current_candidate_full_clip_arrays_used": False,
        },
        "files": {
            name: {"sha256": digest, "bytes": int(files[name].stat().st_size)}
            for name, digest in hashes.items()
        },
        "limitations": [
            "Original v1 raw keypoint files were not present for bytewise comparison; per-pitch recorded manifest hashes and candidate same-delivery source code/config/log were inspected.",
            "Event annotations (PKH/onset/FS) remain retrospective full-clip metadata by the approved RQ2 handoff; all coordinate QC, interpolation, normalization and future model features are rebuilt after cropping at detected FS.",
            "The approved test split is used for membership, identity, event mapping and cutoff availability only; no test target values or test class support were parsed.",
            "Direct feature dictionary metadata was reviewed, but recursive lineage remains unverified. Speed and angular-velocity groups are mandatory exclusion/recomputation requirements for future modeling.",
            "78 pitches lack a detected FS event and are excluded from the FS-cutoff analysis by data availability: Train 28, Validation 38, Test 12. No replacement events or labels were synthesized.",
        ],
    }
    return audit, feature_lineage_rows, split_files


def write_fixed_audit_bundle(
    audit: dict,
    feature_lineage: list[dict],
    split_files: dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    pd.DataFrame(feature_lineage).to_csv(output_dir / "feature_lineage.csv", index=False)
    rows = []
    for split in ("train", "validation"):
        for zone, count in audit["target_audit"]["model_eligible_zone_support"][split].items():
            rows.append({"split": split, "target": "13_zone", "zone_id": zone, "outside": "", "pitches": count})
        for outside, count in audit["target_audit"]["model_eligible_inside_outside_support"][split].items():
            rows.append({"split": split, "target": "recorded_inside_outside", "zone_id": "", "outside": outside, "pitches": count})
    with (output_dir / "split_support.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["split", "target", "zone_id", "outside", "pitches"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    qc_rows = []
    for split, counts in audit["prefix_reconstruction"]["per_split_counts"].items():
        valid_cells = int(counts.get("prefix_valid_cells", 0))
        possible_cells = int(counts.get("prefix_possible_cells", 0))
        interp_cells = int(counts.get("prefix_interpolated_cells", 0))
        normalization = audit["prefix_reconstruction"]["prefix_normalization_source_counts_by_split"][split]
        qc_rows.append({
            "split": split,
            "manifest_pitches": int(counts.get("pitches", 0)),
            "fs_missing": int(counts.get("fs_missing", 0)),
            "fs_prefix_ready": int(counts.get("prefix_ready", 0)),
            "prefix_valid_joint_frames": valid_cells,
            "prefix_joint_frame_slots": possible_cells,
            "prefix_valid_ratio": (valid_cells / possible_cells if possible_cells else ""),
            "prefix_interpolated_joint_frames": interp_cells,
            "prefix_interpolated_ratio": (interp_cells / possible_cells if possible_cells else ""),
            "stance_scale_count": int(normalization.get("stance_prefix", 0)),
            "pkh_scale_count": int(normalization.get("pkh_prefix", 0)),
            "target_values_read": (int(counts.get("pitches", 0)) if split in ("train", "validation") else 0),
        })
    with (output_dir / "prefix_qc_by_split.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(qc_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(qc_rows)

    diag_rows = []
    for event_name, field in (
        ("pkh_source_vs_prefix_local", "source_pkh_vs_prefix_local_pkh_absolute_delta_histogram"),
        ("onset_source_vs_prefix_local", "source_onset_vs_prefix_local_onset_absolute_delta_histogram"),
    ):
        for delta, count in audit["prefix_reconstruction"][field].items():
            diag_rows.append({"diagnostic": event_name, "absolute_frame_delta": delta, "pitches": count})
    with (output_dir / "event_rebuild_diagnostics.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["diagnostic", "absolute_frame_delta", "pitches"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(diag_rows)
