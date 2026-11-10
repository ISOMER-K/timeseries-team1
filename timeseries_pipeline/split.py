"""Deterministic pitch-level manifests with game_pk held in one split."""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path


class SplitBlocked(ValueError):
    """Identity or sample structure is insufficient for a defensible split."""


def _required_identity(row: dict[str, str], index: int) -> tuple[str, str, str]:
    pitch_uid = (row.get("pitch_uid") or "").strip()
    game_pk = (row.get("game_pk") or "").strip()
    video_id = (row.get("video_id") or "").strip()
    if not pitch_uid:
        raise SplitBlocked(f"selected manifest row {index} has no pitch_uid; video_id is not silently treated as a pitch ID")
    if not game_pk:
        raise SplitBlocked(f"selected manifest row {index} has no game_pk; date is not used as a game substitute")
    source = (row.get("group_key_source") or "").strip().lower()
    method = (row.get("identity_method") or "").strip()
    evidence = (row.get("identity_evidence_json") or "").strip()
    try:
        evidence_value = json.loads(evidence) if evidence else None
    except ValueError:
        evidence_value = None
    if source != "game_pk" or not method or not isinstance(evidence_value, (dict, list)) or not evidence_value:
        raise SplitBlocked(f"selected row {index} lacks game_pk provenance: group_key_source='game_pk', identity_method, and non-empty identity_evidence_json are required")
    if not video_id:
        raise SplitBlocked(f"selected manifest row {index} has no video_id")
    return pitch_uid, game_pk, video_id


def _allocate_games(game_ids: list[str], ratios: dict[str, float], seed: int) -> dict[str, str]:
    if len(game_ids) < 3:
        raise SplitBlocked(f"at least 3 distinct game_pk values are required for train/validation/test; found {len(game_ids)}")
    names = ("train", "validation", "test")
    total = len(game_ids)
    exact = {name: ratios[name] * total for name in names}
    counts = {name: int(exact[name]) for name in names}
    remainder = total - sum(counts.values())
    by_remainder = sorted(names, key=lambda name: (-(exact[name] - counts[name]), names.index(name)))
    for name in by_remainder[:remainder]:
        counts[name] += 1
    for name in names:
        if counts[name] == 0:
            donor = max(names, key=lambda candidate: counts[candidate])
            if counts[donor] <= 1:
                raise SplitBlocked("cannot allocate at least one game to each of train/validation/test")
            counts[donor] -= 1
            counts[name] = 1
    shuffled = sorted(game_ids)
    random.Random(seed).shuffle(shuffled)
    owners: dict[str, str] = {}
    cursor = 0
    for name in names:
        for game_id in shuffled[cursor:cursor + counts[name]]:
            owners[game_id] = name
        cursor += counts[name]
    return owners


def build_game_split(rows: list[dict[str, str]], split_config: dict, output_dir: str | Path) -> dict:
    """Write pitch-level split manifests and an immutable split-lock record."""
    if any(split_config.get(name) is None for name in ("train", "validation", "test")):
        raise SplitBlocked("train/validation/test ratios must be set after the cohort audit; no default split ratio is imposed")
    if split_config.get("seed") is None:
        raise SplitBlocked("split seed must be frozen in the cohort config before game assignment")
    pitch_assets: dict[str, list[dict[str, str]]] = defaultdict(list)
    pitch_games: dict[str, set[str]] = defaultdict(set)
    pitch_videos: dict[str, set[str]] = defaultdict(set)
    for index, row in enumerate(rows, start=1):
        pitch_uid, game_pk, video_id = _required_identity(row, index)
        pitch_assets[pitch_uid].append(row)
        pitch_games[pitch_uid].add(game_pk)
        pitch_videos[pitch_uid].add(video_id)
    bad = sorted(pitch for pitch, games in pitch_games.items() if len(games) != 1)
    if bad:
        raise SplitBlocked(f"pitch_uid maps to multiple game_pk values: {bad[:5]}")

    pitches: list[dict[str, str]] = []
    identity_fields = ("pitcher", "pitcher_id", "pitcher_mlbam_id", "date", "season", "pitch", "pitch_type", "group_key_source")
    for pitch_uid in sorted(pitch_assets):
        assets = pitch_assets[pitch_uid]
        representative = {key: value for key, value in assets[0].items() if not key.startswith("_")}
        for field in identity_fields:
            values = {row.get(field, "") for row in assets if row.get(field, "") != ""}
            if len(values) > 1:
                raise SplitBlocked(f"multiple video assets for pitch_uid {pitch_uid} disagree on {field}")
            if values:
                representative[field] = next(iter(values))
        representative["pitch_uid"] = pitch_uid
        representative["game_pk"] = next(iter(pitch_games[pitch_uid]))
        representative["video_ids_json"] = json.dumps(sorted(pitch_videos[pitch_uid]), ensure_ascii=False)
        representative["video_id"] = sorted(pitch_videos[pitch_uid])[0]
        if len(assets) > 1:
            evidence = []
            for asset in sorted(assets, key=lambda row: row["video_id"]):
                evidence.append({"video_id": asset["video_id"], "identity_method": asset["identity_method"],
                                 "identity_evidence": json.loads(asset["identity_evidence_json"])})
            representative["identity_method"] = "multi_asset_verified_by_source_provenance"
            representative["identity_evidence_json"] = json.dumps({"asset_evidence": evidence}, ensure_ascii=False)
        pitches.append(representative)

    ratios = {name: float(split_config[name]) for name in ("train", "validation", "test")}
    games = sorted({row["game_pk"] for row in pitches})
    owners = _allocate_games(games, ratios, int(split_config["seed"]))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    assignments = []
    split_rows = {name: [] for name in ("train", "validation", "test")}
    for row in pitches:
        split_name = owners[row["game_pk"]]
        item = dict(row)
        item["split"] = split_name
        split_rows[split_name].append(item)
        assignments.append({"game_pk": row["game_pk"], "split": split_name})
    fields = list(dict.fromkeys(key for row in pitches for key in row)) + ["split"]
    for split_name, manifest_rows in split_rows.items():
        _write_csv(output / f"{split_name}_manifest.csv", fields, manifest_rows)
    _write_csv(output / "game_assignment.csv", ["game_pk", "split"],
               [{"game_pk": game, "split": owners[game]} for game in games])
    _write_csv(output / "pitch_ids.csv", ["pitch_uid", "game_pk", "split", "video_ids_json"],
               [{"pitch_uid": row["pitch_uid"], "game_pk": row["game_pk"], "split": owners[row["game_pk"]],
                 "video_ids_json": row["video_ids_json"]} for row in pitches])
    audit = validate_game_split({name: split_rows[name] for name in split_rows})
    lock = {
        "lock_version": 1,
        "method": "deterministic game_pk group allocation; pitch-level manifests",
        "group_key_source": "game_pk",
        "identity_evidence_required": True,
        "ratios_requested": ratios,
        "seed": int(split_config["seed"]),
        "target_values_read_for_assignment": False,
        "games": len(games), "pitches": len(pitches), "assets": len(rows),
        "split_summary": audit,
    }
    _write_csv(output / "train_ids.csv", ["pitch_uid", "game_pk"],
               [{"pitch_uid": row["pitch_uid"], "game_pk": row["game_pk"]} for row in split_rows["train"]])
    _write_csv(output / "validation_ids.csv", ["pitch_uid", "game_pk"],
               [{"pitch_uid": row["pitch_uid"], "game_pk": row["game_pk"]} for row in split_rows["validation"]])
    _write_csv(output / "test_ids.csv", ["pitch_uid", "game_pk"],
               [{"pitch_uid": row["pitch_uid"], "game_pk": row["game_pk"]} for row in split_rows["test"]])
    (output / "split_lock.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"artifacts": ["train_manifest.csv", "validation_manifest.csv", "test_manifest.csv",
                           "game_assignment.csv", "pitch_ids.csv", "train_ids.csv", "validation_ids.csv",
                           "test_ids.csv", "split_lock.json"], "details": lock}


def validate_game_split(manifests: dict[str, list[dict[str, str]]]) -> dict:
    required = {"train", "validation", "test"}
    if set(manifests) != required:
        raise SplitBlocked(f"split manifests must contain exactly {sorted(required)}")
    game_owner: dict[str, str] = {}
    pitch_owner: dict[str, str] = {}
    summary = {}
    for split_name, rows in manifests.items():
        games: set[str] = set()
        pitches: set[str] = set()
        for row in rows:
            pitch_uid, game_pk, _ = _required_identity(row, len(pitches) + 1)
            if game_pk in game_owner and game_owner[game_pk] != split_name:
                raise SplitBlocked(f"game_pk overlap: {game_pk} appears in {game_owner[game_pk]} and {split_name}")
            if pitch_uid in pitch_owner and pitch_owner[pitch_uid] != split_name:
                raise SplitBlocked(f"pitch_uid overlap: {pitch_uid} appears in {pitch_owner[pitch_uid]} and {split_name}")
            if pitch_uid in pitches:
                raise SplitBlocked(f"duplicate pitch_uid {pitch_uid} in {split_name}")
            game_owner[game_pk] = split_name
            pitch_owner[pitch_uid] = split_name
            games.add(game_pk)
            pitches.add(pitch_uid)
        summary[split_name] = {"games": len(games), "pitches": len(pitches)}
    return summary


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
