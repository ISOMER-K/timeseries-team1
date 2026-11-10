"""Read fixed-split membership without materializing held-out targets."""

from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

import pandas as pd

from split import validate_splits


MEMBERSHIP_COLUMNS = ("split", "pitch_uid", "video_id", "game_pk")
SPLIT_FILES = {
    "train": "train_manifest_v1.csv",
    "validation": "validation_manifest_v1.csv",
    "test": "test_manifest_v1.csv",
}
APPROVAL_INPUT_NAMES = ("features_scalar.csv", "labels_context.csv", "s1_selection.csv")


def read_membership_csv(path: Path) -> pd.DataFrame:
    """Read only split membership columns; zone and outcome columns are not loaded."""
    path = Path(path)
    header = pd.read_csv(path, nrows=0).columns
    missing = set(MEMBERSHIP_COLUMNS) - set(header)
    if missing:
        raise ValueError(f"{path.name} missing membership columns: {', '.join(sorted(missing))}")
    return pd.read_csv(
        path,
        usecols=list(MEMBERSHIP_COLUMNS),
        dtype={column: str for column in MEMBERSHIP_COLUMNS},
        keep_default_na=False,
    )


def _tuples(frame: pd.DataFrame) -> set[tuple[str, str, str, str]]:
    return set(
        frame.loc[:, MEMBERSHIP_COLUMNS]
        .astype(str)
        .itertuples(index=False, name=None)
    )


def _decision_game_lists(decision_text: str) -> dict[str, set[str]]:
    labels = {"Train": "train", "Validation": "validation", "Test": "test"}
    result = {}
    for display, split in labels.items():
        match = re.search(
            rf"^\*\*{display} \((\d+)\):\*\*\s*([0-9, ]+)$",
            decision_text,
            flags=re.MULTILINE,
        )
        if not match:
            raise ValueError(f"split decision does not list the {display} game assignment")
        listed = {value.strip() for value in match.group(2).split(",") if value.strip()}
        if len(listed) != int(match.group(1)):
            raise ValueError(f"split decision has an invalid {display} game list")
        result[split] = listed
    return result


def read_approval_record(path: Path) -> str:
    """Extract approval, game lists and source hashes without reading zone tables."""
    selected = []
    prefixes = (
        "**Train (", "**Validation (", "**Test (",
        "- `features_scalar.csv`:", "- `labels_context.csv`:", "- `s1_selection.csv`:",
    )
    with Path(path).open("r", encoding="utf-8") as source:
        for line in source:
            stripped = line.strip()
            if "사용자 확정" in stripped or stripped.startswith(prefixes):
                selected.append(stripped)
    return "\n".join(selected)


def validate_split_membership(
    manifests: dict[str, pd.DataFrame],
    combined: pd.DataFrame,
    game_assignment: pd.DataFrame,
    decision_text: str,
    *,
    expected_games: dict[str, int],
    expected_pitches: dict[str, int],
) -> dict:
    """Validate count, pitch/game separation, combined membership and approval lists."""
    counts = validate_splits(manifests, expected_games, expected_pitches)
    split_sets: dict[str, set[tuple[str, str, str, str]]] = {}
    for split, frame in manifests.items():
        declared = set(frame["split"].astype(str))
        if declared != {split}:
            raise ValueError(f"{split} manifest contains split values {sorted(declared)}")
        if frame["video_id"].duplicated().any():
            raise ValueError(f"{split} manifest contains duplicate video_id")
        split_sets[split] = _tuples(frame)

    all_rows = set().union(*split_sets.values())
    if sum(len(rows) for rows in split_sets.values()) != len(all_rows):
        raise ValueError("duplicate membership row occurs across split manifests")
    if combined["pitch_uid"].duplicated().any() or combined["video_id"].duplicated().any():
        raise ValueError("combined split manifest contains duplicate pitch_uid or video_id")
    if _tuples(combined) != all_rows or len(combined) != len(all_rows):
        raise ValueError("split manifests do not reproduce split_manifest_v1.csv membership")

    assignment_columns = {"game_pk", "split"}
    if assignment_columns - set(game_assignment.columns):
        raise ValueError("game_assignment_v1.csv is missing game_pk or split")
    if game_assignment["game_pk"].duplicated().any():
        raise ValueError("game_assignment_v1.csv contains duplicate game_pk")
    observed_assignment = {
        str(row.game_pk): str(row.split)
        for row in game_assignment.loc[:, ["game_pk", "split"]].itertuples(index=False)
    }
    expected_assignment = {
        str(game): split
        for split, frame in manifests.items()
        for game in frame["game_pk"].astype(str).unique()
    }
    if observed_assignment != expected_assignment:
        raise ValueError("game_assignment_v1.csv does not match split-manifest game membership")

    approved_games = _decision_game_lists(decision_text)
    for split, frame in manifests.items():
        if approved_games[split] != set(frame["game_pk"].astype(str)):
            raise ValueError(f"split decision game list does not match {split} manifest")
    if "사용자 확정" not in decision_text or "2026-11-08" not in decision_text:
        raise ValueError("split decision lacks the recorded user approval and date")

    overlap_counts = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap_counts[f"{left}/{right}"] = len(
            set(manifests[left]["game_pk"].astype(str)) & set(manifests[right]["game_pk"].astype(str))
        )
    total_pitches = len(all_rows)
    total_games = len(expected_assignment)
    game_pitch_distribution = {}
    for split, frame in manifests.items():
        per_game = frame.groupby("game_pk", sort=True)["pitch_uid"].nunique()
        game_pitch_distribution[split] = {
            "games": int(len(per_game)),
            "pitches_per_game_min": int(per_game.min()),
            "pitches_per_game_median": float(per_game.median()),
            "pitches_per_game_max": int(per_game.max()),
        }
    return {
        "split_counts": counts,
        "total_pitches": total_pitches,
        "total_games": total_games,
        "game_pitch_distribution": game_pitch_distribution,
        "game_overlap_counts": overlap_counts,
        "pitch_uid_overlap_counts": {
            f"{left}/{right}": len(
                set(manifests[left]["pitch_uid"].astype(str)) & set(manifests[right]["pitch_uid"].astype(str))
            )
            for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
        },
        "video_id_overlap_counts": {
            f"{left}/{right}": len(
                set(manifests[left]["video_id"].astype(str)) & set(manifests[right]["video_id"].astype(str))
            )
            for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
        },
        "approval_status": "user-confirmed",
        "approval_date": "2026-11-08",
        "combined_manifest_matches": True,
        "game_assignment_matches": True,
        "decision_game_lists_match": True,
        "test_target_values_read": 0,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_fixed_split_files(
    split_directory: Path,
    split_archive: Path,
    approved_inputs: dict[str, Path],
    *,
    expected_games: dict[str, int],
    expected_pitches: dict[str, int],
) -> dict:
    """Audit approved split membership, archive identity and source hashes."""
    split_directory = Path(split_directory)
    manifests = {split: read_membership_csv(split_directory / filename) for split, filename in SPLIT_FILES.items()}
    combined = read_membership_csv(split_directory / "split_manifest_v1.csv")
    assignment_path = split_directory / "game_assignment_v1.csv"
    assignment_header = pd.read_csv(assignment_path, nrows=0).columns
    if {"game_pk", "split"} - set(assignment_header):
        raise ValueError("game_assignment_v1.csv is missing membership columns")
    game_assignment = pd.read_csv(assignment_path, usecols=["game_pk", "split"], dtype={"game_pk": str, "split": str})
    decision_path = split_directory / "split_decision_v1.md"
    decision_text = read_approval_record(decision_path)
    result = validate_split_membership(
        manifests,
        combined,
        game_assignment,
        decision_text,
        expected_games=expected_games,
        expected_pitches=expected_pitches,
    )

    with zipfile.ZipFile(split_archive) as archive:
        train_members = [
            name for name in archive.namelist()
            if name.endswith("/" + SPLIT_FILES["train"])
            and not name.startswith("__MACOSX/")
        ]
        if len(train_members) != 1:
            raise ValueError(f"expected one archived Train manifest, found {len(train_members)}")
        archived_train = archive.read(train_members[0])
    directory_train = (split_directory / SPLIT_FILES["train"]).read_bytes()
    if archived_train != directory_train:
        raise ValueError("ZIP Train manifest bytes do not match the approved split directory")

    approved_source_hashes = {}
    source_hashes = {}
    for name in APPROVAL_INPUT_NAMES:
        match = re.search(rf"- `{re.escape(name)}`:\s*`([0-9a-f]{{64}})`", decision_text, flags=re.IGNORECASE)
        if not match:
            raise ValueError(f"split decision does not contain a SHA-256 for {name}")
        if name not in approved_inputs:
            raise ValueError(f"no source path provided for approval input {name}")
        expected_hash = match.group(1).lower()
        actual_hash = sha256_file(approved_inputs[name])
        approved_source_hashes[name] = expected_hash
        source_hashes[name] = actual_hash
        if actual_hash != expected_hash:
            raise ValueError(f"approved input hash mismatch for {name}")

    split_hashes = {
        filename: sha256_file(split_directory / filename)
        for filename in (*SPLIT_FILES.values(), "split_manifest_v1.csv", "game_assignment_v1.csv", "zone_support_v1.csv", "split_decision_v1.md")
    }
    result.update({
        "split_hashes": split_hashes,
        "split_archive_train_sha256": hashlib.sha256(archived_train).hexdigest(),
        "directory_train_sha256": hashlib.sha256(directory_train).hexdigest(),
        "zip_train_bytes_match": True,
        "approved_source_hashes": approved_source_hashes,
        "actual_source_hashes": source_hashes,
        "approved_input_hashes_match": True,
        "full_delivery_payload_hash_verified": False,
    })
    return result
