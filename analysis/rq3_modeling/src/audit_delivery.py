"""Read-only audit of the candidate Cole v2 delivery and fixed split evidence.

This module records evidence only. It does not fit models, generate predictions,
open a test manifest, or use full-motion alignment files as model inputs.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from targets import encode_inside_outside, encode_zone


RUN_REL = Path("data/runs/gerrit_cole_v2")
LABELS_REL = Path("data/labels/labels_context.csv")
POSE_REL = RUN_REL / "pose.npz"
FEATURES_REL = RUN_REL / "features/features_ts_nosmooth.npz"
DICTIONARY_REL = RUN_REL / "features/feature_dictionary.csv"
EVENTS_REL = RUN_REL / "s4_events.csv"
SCALAR_REL = RUN_REL / "features/features_scalar.csv"
V2_README_REL = Path("docs/results_README.md")
TRAIN_MEMBER_SUFFIX = "data/splits/Gerrit_Cole_FF_split_v1/train_manifest_v1.csv"

CONTEXT_ALLOWLIST = (
    "balls", "strikes", "outs_when_up", "stand", "p_throws", "inning", "inning_topbot",
    "on_1b", "on_2b", "on_3b", "home_score", "away_score", "bat_score", "fld_score",
)
FORWARD_GROUPS = {"speed", "angular_velocity"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def npz_member_metadata(path: Path) -> dict:
    """Return NPZ member shapes, dtypes and uncompressed size from NPY headers."""
    members = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith(".npy"):
                continue
            with archive.open(name) as raw:
                version = np.lib.format.read_magic(raw)
                if version == (1, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(raw)
                else:
                    shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(raw)
            shape = tuple(int(value) for value in shape)
            element_count = math.prod(shape) if shape else 1
            members[name[:-4]] = {
                "shape": list(shape),
                "dtype": np.dtype(dtype).name,
                "fortran_order": bool(fortran_order),
                "nbytes": int(element_count * np.dtype(dtype).itemsize),
            }
    return members


def extract_affine_evidence(readme_text: str) -> dict:
    """Extract explicit uncalibrated-coordinate statements from source text."""
    lines = readme_text.splitlines()
    relevant = [
        {"line_number": number, "text": line.strip()}
        for number, line in enumerate(lines, start=1)
        if "affine_method" in line or "A_uncal" in line
    ]
    return {
        "contains_affine_method_none": any(
            re.search(r"affine_method\s*=\s*`?\"?none\"?`?", item["text"], re.IGNORECASE)
            for item in relevant
        ),
        "contains_A_equals_A_uncal": any(
            re.search(r"`?A`?\s*=\s*`?A_uncal`?", item["text"], re.IGNORECASE)
            for item in relevant
        ),
        "line_numbers": [item["line_number"] for item in relevant],
        "source_lines": relevant,
    }


def _read_train_manifest(split_archive: Path):
    with zipfile.ZipFile(split_archive) as archive:
        candidates = [name for name in archive.namelist() if name.endswith(TRAIN_MEMBER_SUFFIX)]
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"expected one {TRAIN_MEMBER_SUFFIX} in split archive; found {len(candidates)}"
            )
        member = candidates[0]
        payload = archive.read(member)
    return pd.read_csv(io.BytesIO(payload)), member, payload, archive.namelist()


def _event_mapping_audit(train, events, pose_ids, lengths, frame_indices, timestamps):
    offsets = np.concatenate(([0], np.cumsum(lengths[:-1]))).astype(np.int64)
    ranges = {video_id: (int(offset), int(length)) for video_id, offset, length in zip(pose_ids, offsets, lengths)}
    event_train = events[events["video_id"].astype(str).isin(set(train["video_id"].astype(str)))].copy()
    if event_train["video_id"].duplicated().any():
        raise ValueError("training video_id maps to multiple event rows")
    by_video = event_train.set_index("video_id", drop=False)
    pkh_checked = fs_checked = pkh_frame_match = fs_frame_match = 0
    pkh_time_match = fs_time_match = 0
    pkh_missing = fs_missing = 0
    invalid_indices = []
    for row in train.itertuples(index=False):
        video_id = str(row.video_id)
        event = by_video.loc[video_id]
        offset, length = ranges[video_id]
        fps = float(event["fps"])
        tolerance = (0.5 / fps) + 1e-6 if fps > 0 else 0.017
        for prefix in ("pkh", "fs"):
            index_value = event[f"{prefix}_idx"]
            if pd.isna(index_value):
                if prefix == "pkh":
                    pkh_missing += 1
                else:
                    fs_missing += 1
                continue
            index = int(index_value)
            if index != float(index_value) or index < 0 or index >= length:
                invalid_indices.append({"video_id": video_id, "event": prefix, "index": str(index_value)})
                continue
            array_index = offset + index
            checked = frame_match = time_match = 0
            frame_value = event[f"{prefix}_frame"]
            time_value = event[f"t_{prefix}"]
            if pd.notna(frame_value):
                checked = 1
                frame_match = int(int(frame_indices[array_index]) == int(frame_value))
            if pd.notna(time_value):
                time_match = int(abs(float(timestamps[array_index]) - float(time_value)) <= tolerance)
            if prefix == "pkh":
                pkh_checked += checked
                pkh_frame_match += frame_match
                pkh_time_match += time_match
            else:
                fs_checked += checked
                fs_frame_match += frame_match
                fs_time_match += time_match
    return {
        "training_event_rows": int(len(event_train)),
        "pkh_missing": int(pkh_missing),
        "fs_missing": int(fs_missing),
        "fs_missing_method_counts": {
            str(key): int(value)
            for key, value in event_train.loc[event_train["fs_idx"].isna(), "fs_method"].value_counts(dropna=False).items()
        },
        "fs_missing_fail_counts": {
            str(key): int(value)
            for key, value in event_train.loc[event_train["fs_idx"].isna(), "fail"].value_counts(dropna=False).items()
        },
        "invalid_event_indices": invalid_indices,
        "pkh_frame_checked": int(pkh_checked),
        "pkh_frame_match": int(pkh_frame_match),
        "pkh_time_within_half_frame": int(pkh_time_match),
        "fs_frame_checked": int(fs_checked),
        "fs_frame_match": int(fs_frame_match),
        "fs_time_within_half_frame": int(fs_time_match),
        "fs_coverage_train": int(len(train) - fs_missing),
    }


def _feature_lineage_rows(dictionary, feature_names):
    feature_set = set(feature_names)
    rows = []
    for item in dictionary.to_dict(orient="records"):
        name = str(item.get("name", ""))
        kind = str(item.get("kind", ""))
        group = str(item.get("group", ""))
        available = str(item.get("available_at", ""))
        alignment = str(item.get("alignment_scope", ""))
        fit_scope = str(item.get("fit_scope", ""))
        event_dependency = str(item.get("event_dependency", ""))
        is_stream = kind == "ts" and name in feature_set
        forward = group in FORWARD_GROUPS
        post_fs = ("br_proxy" in available.lower()) or ("full clip" in available.lower())
        fitted_all_data = ("all_data" in fit_scope.lower()) or alignment == "full"
        if not is_stream:
            decision = "NOT_FRAMEWISE_INPUT; scalar registry rows are audit-only"
        elif forward:
            decision = "REQUIREMENT: remove or recompute prefix-causally before any future modeling"
        elif post_fs or fitted_all_data:
            decision = "EXCLUDE_POST_FS_OR_ALL_DATA_FIT"
        else:
            decision = "PREFIX_CROP_CANDIDATE_ONLY; not approved for modeling while E0 is blocked"
        rows.append({
            "name": name,
            "kind": kind,
            "group": group,
            "in_features_ts_nosmooth": is_stream,
            "available_at": available,
            "time_axis": str(item.get("time_axis", "")),
            "alignment_scope": alignment,
            "fit_scope": fit_scope,
            "event_dependency": event_dependency,
            "source_relationship": str(item.get("source_relationship", "")),
            "forward_difference_group": forward,
            "post_fs_or_full_clip_flag": post_fs,
            "all_data_fit_or_alignment_flag": fitted_all_data,
            "recursive_lineage_verified": False,
            "decision": decision,
        })
    return rows


def feature_cohort_game_count(cohort_labels: pd.DataFrame, eligible_video_ids: set[str]) -> int:
    """Count distinct games represented by label rows in the feature-ID intersection."""
    eligible = {str(video_id) for video_id in eligible_video_ids}
    selected = cohort_labels.loc[cohort_labels["video_id"].astype(str).isin(eligible)]
    return int(selected["game_pk"].nunique())


def audit_candidate_delivery(delivery_root: Path, split_archive: Path, repo_root: Path) -> dict:
    """Audit source files and available Train evidence without evaluating a model."""
    delivery_root = Path(delivery_root)
    split_archive = Path(split_archive)
    repo_root = Path(repo_root)
    files = {
        "pose": POSE_REL,
        "features_ts_nosmooth": FEATURES_REL,
        "feature_dictionary": DICTIONARY_REL,
        "events": EVENTS_REL,
        "labels_context": LABELS_REL,
        "features_scalar_audit_only": SCALAR_REL,
        "delivery_results_readme": V2_README_REL,
    }
    missing = [str(rel) for rel in files.values() if not (delivery_root / rel).is_file()]
    if not split_archive.is_file():
        missing.append("<split archive containing train_manifest_v1.csv>")
    if missing:
        raise FileNotFoundError("missing audit inputs: " + ", ".join(missing))

    train, train_member, train_bytes, zip_members = _read_train_manifest(split_archive)
    labels = pd.read_csv(delivery_root / LABELS_REL)
    events = pd.read_csv(delivery_root / EVENTS_REL)
    dictionary = pd.read_csv(delivery_root / DICTIONARY_REL, encoding="utf-8-sig")
    readme_text = (delivery_root / V2_README_REL).read_text(encoding="utf-8")
    affine_evidence = extract_affine_evidence(readme_text)
    pose_meta = npz_member_metadata(delivery_root / POSE_REL)
    feature_meta = npz_member_metadata(delivery_root / FEATURES_REL)

    with np.load(delivery_root / POSE_REL, allow_pickle=False) as pose:
        pose_ids = pose["video_id"].astype(str)
        pose_lengths = pose["length"].astype(np.int64)
        pose_valid = pose["valid"].astype(bool)
        pose_interpolated = pose["interpolated"].astype(bool)
        pose_frame_indices = pose["frame_indices"]
        pose_timestamps = pose["timestamps_sec"]
        affine_method = str(pose["affine_method"].item())
        coord_stream = str(pose["coord_stream"].item())
        pose_total_frames = int(pose["A"].shape[0])
    with np.load(delivery_root / FEATURES_REL, allow_pickle=False) as feature_npz:
        feature_ids = feature_npz["video_id"].astype(str)
        feature_lengths = feature_npz["length"].astype(np.int64)
        feature_names = feature_npz["feature_names"].astype(str).tolist()

    if len(set(pose_ids)) != len(pose_ids) or len(set(feature_ids)) != len(feature_ids):
        raise ValueError("pose or framewise features contain duplicate video_id")
    if not np.array_equal(pose_ids, feature_ids) or not np.array_equal(pose_lengths, feature_lengths):
        raise ValueError("pose and framewise feature pitch order/lengths do not agree")
    if int(pose_lengths.sum()) != pose_total_frames:
        raise ValueError("pose.length does not sum to packed frame count")

    required_manifest_columns = {"split", "pitch_uid", "video_id", "game_pk", "season", "pitch_type", "zone_source_raw", "zone_id"}
    if required_manifest_columns - set(train.columns):
        raise ValueError("train manifest is missing required columns: " + ", ".join(sorted(required_manifest_columns - set(train.columns))))
    if train["pitch_uid"].duplicated().any() or train["video_id"].duplicated().any():
        raise ValueError("train manifest contains duplicate pitch_uid or video_id")
    if set(train["split"].dropna().astype(str)) != {"train"}:
        raise ValueError("train manifest has split values other than train")

    train_ids = set(train["video_id"].astype(str))
    pose_set = set(pose_ids)
    feature_set = set(feature_ids)
    label_index = labels.set_index("pitch_uid", drop=False)
    event_index = events.set_index("video_id", drop=False)
    train_label_match = train["pitch_uid"].astype(str).isin(set(labels["pitch_uid"].astype(str)))
    train_event_match = train["video_id"].astype(str).isin(set(events["video_id"].astype(str)))
    train_pose_match = train["video_id"].astype(str).isin(pose_set)
    train_feature_match = train["video_id"].astype(str).isin(feature_set)
    raw_zone = pd.to_numeric(train["zone_source_raw"], errors="raise")
    mapped = raw_zone.map(encode_zone)
    mapping_match = mapped.astype(int).to_numpy() == pd.to_numeric(train["zone_id"], errors="raise").astype(int).to_numpy()
    inside_outside = raw_zone.map(encode_inside_outside).astype(int)
    train_labels = label_index.loc[train["pitch_uid"].astype(str)]
    label_match = (
        train_labels["video_id"].astype(str).to_numpy() == train["video_id"].astype(str).to_numpy()
    ) & (
        train_labels["game_pk"].astype(int).to_numpy() == train["game_pk"].astype(int).to_numpy()
    ) & (
        train_labels["zone_id"].astype(int).to_numpy() == mapped.astype(int).to_numpy()
    )
    outside_match = train_labels["outside"].astype(int).to_numpy() == inside_outside.to_numpy()

    event_audit = _event_mapping_audit(
        train, events, pose_ids, pose_lengths, pose_frame_indices, pose_timestamps
    )
    offset = np.concatenate(([0], np.cumsum(pose_lengths[:-1]))).astype(np.int64)
    pose_ranges = {video_id: (int(start), int(length)) for video_id, start, length in zip(pose_ids, offset, pose_lengths)}
    train_frames = sum(pose_ranges[video_id][1] for video_id in train_ids & pose_set)
    train_valid_count = sum(int(pose_valid[s:s + n].sum()) for s, n in (pose_ranges[v] for v in train_ids & pose_set))
    train_interp_count = sum(int(pose_interpolated[s:s + n].sum()) for s, n in (pose_ranges[v] for v in train_ids & pose_set))

    cohort_labels = labels[labels["season"].isin([2022, 2023]) & labels["pitch_type"].astype(str).eq("FF")]
    feature_cohort_ids = set(cohort_labels["video_id"].astype(str)) & pose_set & feature_set
    feature_cohort_games = feature_cohort_game_count(cohort_labels, feature_cohort_ids)
    event_train = events[events["video_id"].astype(str).isin(train_ids)]
    context_present = [name for name in CONTEXT_ALLOWLIST if name in labels.columns]
    context_missing_by_field = {
        name: int(train_labels[name].isna().sum()) for name in context_present
    }

    local_split_dir = repo_root / "data/splits/Gerrit_Cole_FF_split_v1"
    expected_split_names = [
        "train_manifest_v1.csv", "validation_manifest_v1.csv", "test_manifest_v1.csv"
    ]
    split_inventory = {
        name: {
            "present_in_archive": any(name_in_zip.endswith(name) for name_in_zip in zip_members),
            "present_in_repository": (local_split_dir / name).is_file(),
        }
        for name in expected_split_names
    }
    missing_heldout = [
        name for name in expected_split_names[1:]
        if not split_inventory[name]["present_in_archive"] and not split_inventory[name]["present_in_repository"]
    ]

    hashes = {
        str(rel): sha256_file(delivery_root / rel)
        for rel in files.values()
    }
    hashes["split_archive_name"] = split_archive.name
    hashes["split_archive_sha256"] = sha256_file(split_archive)
    hashes[train_member] = sha256_bytes(train_bytes)
    registry_versions = sorted(str(value) for value in dictionary["version"].dropna().unique())
    feature_lineage = _feature_lineage_rows(dictionary, feature_names)
    train_game_counts = train.groupby("game_pk").size().astype(int).to_dict()
    zone_counts = train.assign(zone_id=mapped.astype(int)).groupby("zone_id").size().to_dict()
    outside_counts = inside_outside.value_counts().to_dict()

    return {
        "audit_status": "BLOCKED_MISSING_DATA" if missing_heldout else "AUDIT_READY_FOR_E0_REVIEW",
        "e0_passed": False,
        "delivery": {
            "label": "TimeSeriesProject_v2 external candidate delivery; absolute path omitted from committed audit",
            "pose_coordinate_stream": coord_stream,
            "affine_method": affine_method,
            "run_readme_path": str(V2_README_REL),
            "run_readme_sha256": sha256_file(delivery_root / V2_README_REL),
            "affine_evidence": affine_evidence,
        },
        "files": {
            str(rel): {
                "sha256": hashes[str(rel)],
                "bytes": int((delivery_root / rel).stat().st_size),
            }
            for rel in files.values()
        },
        "split_evidence": {
            "version": "Gerrit_Cole_FF_split_v1 / train_manifest_v1.csv",
            "split_archive_sha256": hashes["split_archive_sha256"],
            "train_manifest_member": train_member,
            "train_manifest_sha256": hashes[train_member],
            "inventory": split_inventory,
            "missing_required_heldout_manifests": missing_heldout,
            "train": {
                "pitches": int(train["pitch_uid"].nunique()),
                "games": int(train["game_pk"].nunique()),
                "season_counts": {str(k): int(v) for k, v in train["season"].value_counts().sort_index().items()},
                "pitch_uid_unique": bool(train["pitch_uid"].is_unique),
                "video_id_unique": bool(train["video_id"].is_unique),
                "game_counts": {str(k): int(v) for k, v in sorted(train_game_counts.items())},
                "zone_support": {str(k): int(v) for k, v in sorted(zone_counts.items())},
                "inside_outside_support": {str(k): int(v) for k, v in sorted(outside_counts.items())},
                "expected_zone_mapping_matches": int(mapping_match.sum()),
                "label_join_consistency_matches": int(label_match.sum()),
                "inside_outside_mapping_matches": int(outside_match.sum()),
            },
            "validation": {"expected_games": 10, "expected_pitches": 249, "manifest_verified": False},
            "test": {"expected_games": 13, "expected_pitches": 333, "manifest_verified": False, "predictions_or_scores_created": False},
        },
        "source_schema": {
            "pose_npz_members": pose_meta,
            "feature_npz_members": feature_meta,
            "pose_ids": int(len(pose_ids)),
            "pose_ids_unique": bool(len(set(pose_ids)) == len(pose_ids)),
            "feature_ids": int(len(feature_ids)),
            "feature_ids_unique": bool(len(set(feature_ids)) == len(feature_ids)),
            "pose_feature_ids_same_order": bool(np.array_equal(pose_ids, feature_ids)),
            "packed_pose_frames": pose_total_frames,
            "pose_lengths_sum": int(pose_lengths.sum()),
            "framewise_feature_count": len(feature_names),
            "feature_registry_rows": int(len(dictionary)),
            "feature_registry_unique_names": int(dictionary["name"].nunique()),
            "feature_registry_versions": registry_versions,
            "pose_coordinate_stream": coord_stream,
            "affine_method": affine_method,
            "camera_view_known": False,
            "label_rows": int(len(labels)),
            "label_ids_unique": bool(labels["pitch_uid"].is_unique),
            "event_rows": int(len(events)),
            "event_video_ids_unique": bool(events["video_id"].is_unique),
            "label_cohort_2022_2023_ff_rows": int(len(cohort_labels)),
            "feature_cohort_2022_2023_ff_ids": int(len(feature_cohort_ids)),
            "feature_cohort_2022_2023_ff_games": feature_cohort_games,
            "train_join_counts": {
                "labels": int(train_label_match.sum()), "events": int(train_event_match.sum()),
                "pose": int(train_pose_match.sum()), "framewise_features": int(train_feature_match.sum()),
            },
            "train_join_consistency_matches": int(label_match.sum()),
            "train_event_game_matches": int((
                event_index.loc[train["video_id"].astype(str), "game_id"].astype(int).to_numpy()
                == train["game_pk"].astype(int).to_numpy()
            ).sum()),
            "train_event_cutoff_mapping": event_audit,
            "train_pose_masks": {
                "pitch_count": int(len(train_ids & pose_set)),
                "packed_frames": int(train_frames),
                "valid_ratio": train_valid_count / (train_frames * pose_valid.shape[1]),
                "interpolated_ratio": train_interp_count / (train_frames * pose_interpolated.shape[1]),
            },
            "pre_pitch_context_allowlist_present": context_present,
            "pre_pitch_context_allowlist_missing": sorted(set(CONTEXT_ALLOWLIST) - set(context_present)),
            "train_context_null_counts": context_missing_by_field,
            "scalar_features_used_as_inputs": False,
            "full_motion_dba_or_all_data_template_used_as_inputs": False,
        },
        "feature_lineage": {
            "direct_registry_fields_reviewed": [
                "name", "kind", "group", "definition", "source_relationship", "time_axis",
                "available_at", "alignment_scope", "fit_scope", "event_dependency", "mask_rule",
                "interpolation_rule",
            ],
            "recursive_lineage_verified": False,
            "prefix_dtws_recomputed": False,
            "post_fs_features_used": False,
            "all_data_fit_features_used": False,
            "forward_difference_groups_required_to_exclude_or_recompute": sorted(FORWARD_GROUPS),
            "model_pipeline_run": False,
            "row_count": len(feature_lineage),
        },
        "limitations": [
            "Validation and test manifest files were not present in the inspected split ZIP or repository.",
            "Only direct feature_dictionary fields were inspected; recursive lineage was not verified.",
            "The external v2 candidate delivery matches every received Train pitch ID, but exact package identity with the named non-affine delivery is not established by a signed delivery manifest.",
            "No model fit, prediction, validation score, selection lock, or test score was produced.",
        ],
    }, feature_lineage, train, mapped, inside_outside


def write_audit_bundle(audit_result, feature_lineage, train, mapped, inside_outside, output_dir: Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "data_audit.json").write_text(
        json.dumps(audit_result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    pd.DataFrame(feature_lineage).to_csv(output_dir / "feature_lineage.csv", index=False)
    support_rows = []
    for zone_id, count in mapped.astype(int).value_counts().sort_index().items():
        support_rows.append({
            "split": "train", "target": "13_zone", "zone_id": str(int(zone_id)),
            "outside": "", "pitches": int(count),
        })
    for outside_value, count in inside_outside.astype(int).value_counts().sort_index().items():
        support_rows.append({
            "split": "train", "target": "recorded_inside_outside", "zone_id": "",
            "outside": str(int(outside_value)), "pitches": int(count),
        })
    with (output_dir / "split_support.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["split", "target", "zone_id", "outside", "pitches"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(support_rows)
    return {
        "train_pitches_audited": int(len(train)),
        "feature_lineage_rows": int(len(feature_lineage)),
    }
