"""CLI for metadata cataloging, enrichment, safe pilot selection, and validation."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any

from .config import DatasetFilters


def _csv_values(value: str | None) -> tuple[str, ...] | None:
    if not value:
        return None
    if value.lstrip().startswith("["):
        parsed = json.loads(value)
        if not isinstance(parsed, list):
            raise ValueError("filter JSON syntax must be an array")
        result = tuple(str(part).strip() for part in parsed if str(part).strip())
        return result or None
    result = tuple(part.strip() for part in value.split(",") if part.strip())
    return result or None


def _filters(args: argparse.Namespace, *, sample_default: int | None = None) -> DatasetFilters:
    payload: dict[str, Any] = {}
    if getattr(args, "config", None):
        payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("--config must contain a JSON object")
        nested = payload.get("filters", payload)
        if not isinstance(nested, dict):
            raise ValueError("config.filters must be a JSON object")
        payload = dict(nested)
    if getattr(args, "legacy_gerrit_cole_ff_si", False):
        payload["legacy_gerrit_cole_ff_si"] = True
    cli_values = {
        "pitcher_ids": _csv_values(getattr(args, "pitcher_ids", None)),
        "pitcher_names": _csv_values(getattr(args, "pitcher_names", None)),
        "hands": _csv_values(getattr(args, "hands", None)),
        "pitch_types": _csv_values(getattr(args, "pitch_types", None)),
        "seasons": _csv_values(getattr(args, "seasons", None)),
        "sample_limit": getattr(args, "sample_limit", None),
        "seed": getattr(args, "seed", None),
    }
    for key, value in cli_values.items():
        if value is not None:
            payload[key] = value
    if sample_default is not None and payload.get("sample_limit") is None:
        payload["sample_limit"] = sample_default
    if payload.get("seed") is None:
        payload["seed"] = 2026
    return DatasetFilters.from_mapping(payload)


def _add_filter_args(parser: argparse.ArgumentParser, *, include_sample: bool = True) -> None:
    parser.add_argument("--config", help="JSON file with optional filter and extraction settings")
    parser.add_argument("--pitcher-ids", help="Comma-separated MLBAM pitcher IDs")
    parser.add_argument("--pitcher-names", help="Comma-separated source/display name aliases")
    parser.add_argument("--hands", help="Comma-separated throwing hands: R,L")
    parser.add_argument("--pitch-types", help="Comma-separated pitch codes, e.g. FF,SI,SL,CH")
    parser.add_argument("--seasons", help="Comma-separated seasons")
    parser.add_argument("--legacy-gerrit-cole-ff-si", action="store_true", help="Explicit legacy pilot preset")
    if include_sample:
        parser.add_argument("--sample-limit", type=int, help="Deterministic pitch cap; omitted means unlimited")
        parser.add_argument("--seed", type=int, help="Deterministic sample seed (default: 2026)")


def _read_rows(path: Path, table_name: str | None = None) -> list[dict[str, Any]]:
    from .catalog import read_parquet_rows
    return read_parquet_rows(path)


def _write_rows(rows: list[dict[str, Any]], path: Path, table_name: str) -> None:
    from .catalog import write_parquet_rows
    write_parquet_rows(rows, path, table_name)


def _dataset_root(args: argparse.Namespace) -> Path:
    return Path(getattr(args, "dataset_root", None) or os.environ.get("TIMESERIESDATASET_ROOT", "dataset")).expanduser()


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_distinct_game_ids(pitches_path: Path, *, batch_size: int = 4096):
    """Collect unique game IDs on disk so large pitch catalogs stay bounded."""
    from .catalog import iter_parquet_rows

    with tempfile.TemporaryDirectory(prefix="v2-game-index-") as temp_dir:
        db = sqlite3.connect(str(Path(temp_dir) / "games.sqlite"))
        try:
            db.execute("CREATE TABLE games (game_pk TEXT PRIMARY KEY)")
            row_count = 0
            for row in iter_parquet_rows(pitches_path, batch_size=batch_size):
                value = row.get("game_pk")
                if value is None or str(value).strip().casefold() in {"", "nan", "none", "null", "<na>"}:
                    continue
                game_pk = str(value).strip()
                if game_pk.endswith(".0") and game_pk[:-2].isdigit():
                    game_pk = game_pk[:-2]
                db.execute("INSERT OR IGNORE INTO games VALUES (?)", (game_pk,))
                row_count += 1
                if row_count % 4096 == 0:
                    db.commit()
            db.commit()
            for (game_pk,) in db.execute("SELECT game_pk FROM games ORDER BY game_pk"):
                yield game_pk
        finally:
            db.close()


def _iter_missing_game_dates(pitches_path: Path, *, batch_size: int = 4096):
    """Yield observed catalog dates for pitches whose game identity needs recovery."""
    from .catalog import iter_parquet_rows

    with tempfile.TemporaryDirectory(prefix="v2-game-date-index-") as temp_dir:
        db = sqlite3.connect(str(Path(temp_dir) / "dates.sqlite"))
        try:
            db.execute("CREATE TABLE dates (game_date TEXT PRIMARY KEY)")
            rows_seen = 0
            for row in iter_parquet_rows(pitches_path, batch_size=batch_size):
                game_pk = row.get("game_pk")
                play_id = row.get("play_id")
                if game_pk is not None and str(game_pk).strip().casefold() not in {"", "nan", "none", "null", "<na>"}:
                    continue
                if play_id is None or not str(play_id).strip():
                    continue
                date_value = str(row.get("game_date") or "").strip()[:10]
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_value):
                    continue
                try:
                    datetime.strptime(date_value, "%Y-%m-%d")
                except ValueError:
                    continue
                db.execute("INSERT OR IGNORE INTO dates VALUES (?)", (date_value,))
                rows_seen += 1
                if rows_seen % 4096 == 0:
                    db.commit()
            db.commit()
            for (game_date,) in db.execute("SELECT game_date FROM dates ORDER BY game_date"):
                yield game_date
        finally:
            db.close()


def _iter_cached_mlb_feeds(dataset_root: Path):
    """Read all cached PBP feeds, including candidates for catalog rows lacking game_pk."""
    feed_dir = dataset_root / "source_snapshots" / "mlb_feed"
    if not feed_dir.is_dir():
        return
    for path in sorted(feed_dir.glob("game_*.json")):
        match = re.fullmatch(r"game_(\d+)", path.stem)
        fallback_game_pk = match.group(1) if match else None
        payload = json.loads(path.read_text(encoding="utf-8"))
        live_data = payload.get("liveData") or {} if isinstance(payload, dict) else {}
        plays = payload.get("allPlays") if isinstance(payload, dict) else None
        if plays is None:
            plays = (live_data.get("plays") or {}).get("allPlays")
        if not isinstance(plays, list):
            raise ValueError(f"Cached MLB play-by-play feed is malformed: {path}")
        game_pk = payload.get("gamePk") or payload.get("gamePkId") or fallback_game_pk
        if fallback_game_pk and game_pk is not None and str(game_pk) != fallback_game_pk:
            raise ValueError(f"Cached MLB feed gamePk conflicts with its filename: {path}")
        if game_pk is not None:
            yield str(game_pk), payload, path


def _scheduled_game_ids(schedule: dict[str, Any]) -> list[str]:
    if not isinstance(schedule, dict) or not isinstance(schedule.get("dates"), list):
        raise ValueError("MLB schedule payload must contain a dates list")
    values = set()
    for date_row in schedule["dates"]:
        if not isinstance(date_row, dict) or not isinstance(date_row.get("games", []), list):
            raise ValueError("MLB schedule date entry must contain a games list")
        for game in date_row.get("games", []):
            game_pk = game.get("gamePk") if isinstance(game, dict) else None
            if game_pk is None:
                continue
            text = str(game_pk).strip()
            if re.fullmatch(r"\d+", text):
                values.add(text)
    return sorted(values)


def _iter_statsapi_records(dataset_root: Path, pitches_path: Path, client, *,
                           online: bool = False, stats: dict[str, int] | None = None):
    """Yield a deduplicated candidate universe before any exact playId join."""
    from .enrichment import iter_mlb_pitch_events

    stats = stats if stats is not None else {}
    for key in ("cached_feeds", "online_game_feeds", "online_schedule_dates", "missing_known_game_feeds"):
        stats.setdefault(key, 0)
    seen_games: set[str] = set()

    # Keep metadata on each yielded PBP event and index every local candidate.
    def annotated_records(game_pk, feed, feed_path):
        actual_game_pk = str(feed.get("gamePk") or feed.get("gamePkId") or game_pk)
        if actual_game_pk in seen_games:
            return
        seen_games.add(actual_game_pk)
        source_version = _sha256_file(feed_path) if feed_path and feed_path.is_file() else None
        retrieved_at = (
            datetime.fromtimestamp(feed_path.stat().st_mtime, timezone.utc)
            .isoformat(timespec="seconds").replace("+00:00", "Z")
            if feed_path and feed_path.is_file() else None
        )
        for record in iter_mlb_pitch_events(feed, game_pk=game_pk):
            record["source_version"] = source_version
            record["retrieved_at_utc"] = retrieved_at
            yield record

    for game_pk, feed, feed_path in _iter_cached_mlb_feeds(dataset_root) or ():
        stats["cached_feeds"] += 1
        yield from annotated_records(game_pk, feed, feed_path)

    for game_pk in _iter_distinct_game_ids(pitches_path):
        if game_pk in seen_games:
            continue
        cache_path = dataset_root / "source_snapshots" / "mlb_feed" / f"game_{game_pk}.json"
        existed_before = cache_path.is_file()
        try:
            feed = client.get_game_play_by_play(game_pk, cache_only=not online)
        except FileNotFoundError:
            stats["missing_known_game_feeds"] += 1
            continue
        if online and not existed_before:
            stats["online_game_feeds"] += 1
        yield from annotated_records(game_pk, feed, cache_path)

    if online:
        # Catalog date narrows the search only; the returned PBP identity is the
        # evidence. The requested date is never copied onto an event.
        for game_date in _iter_missing_game_dates(pitches_path):
            schedule = client.get_schedule(game_date)
            stats["online_schedule_dates"] += 1
            for game_pk in _scheduled_game_ids(schedule):
                if game_pk in seen_games:
                    continue
                cache_path = dataset_root / "source_snapshots" / "mlb_feed" / f"game_{game_pk}.json"
                existed_before = cache_path.is_file()
                feed = client.get_game_play_by_play(game_pk, cache_only=False)
                if not existed_before:
                    stats["online_game_feeds"] += 1
                yield from annotated_records(game_pk, feed, cache_path)


def _metadata(args: argparse.Namespace, *, pilot: bool = False) -> int:
    filters = _filters(args, sample_default=100 if pilot else None)
    sampling_strategy = getattr(args, "sampling_strategy", None) or ("stratified" if pilot else "deterministic")
    source_paths = [Path(value).expanduser() for value in (getattr(args, "source", None) or [])]
    output_root = Path(args.output).expanduser() if getattr(args, "output", None) else _dataset_root(args)
    if args.dry_run:
        _print_json({
            "command": "pilot" if pilot else "metadata",
            "mode": "dry_run",
            "source_paths": [str(path) for path in source_paths],
            "output_root": str(output_root),
            "filters": filters.to_dict(),
            "sampling_strategy": sampling_strategy,
            "network_access": False,
            "gpu_inference": False,
        })
        return 0
    from .catalog import ingest_metadata
    from .metadata import download_picklebot_metadata
    source_version = None
    if not source_paths:
        cache = Path(args.cache_dir).expanduser() if getattr(args, "cache_dir", None) else output_root / "cache" / "picklebot2m"
        source_paths, source_version = download_picklebot_metadata(cache)
    summary = ingest_metadata(
        source_paths,
        output_root,
        filters=filters,
        source_version=source_version,
        batch_size=args.batch_size,
        sampling_strategy=sampling_strategy,
    )
    _print_json(summary)
    return 0


def _enrich(args: argparse.Namespace) -> int:
    from .enrichment import (
        StatsApiClient,
        iter_statcast_csv,
    )
    root = _dataset_root(args)
    pitches_path = root / "catalog" / "pitches.parquet"
    source_name = "baseballsavant_statcast"
    if args.statcast_csv:
        source_file = Path(args.statcast_csv).expanduser()
        file_hash = hashlib.sha256()
        with source_file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                file_hash.update(chunk)
        digest = file_hash.hexdigest()
        snapshot = root / "source_snapshots" / "statcast" / f"statcast-{digest}.csv"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if not snapshot.exists():
            shutil.copyfile(source_file, snapshot)
        def statcast_records():
            for record in iter_statcast_csv(source_file):
                record.setdefault("source_version", digest)
                yield record
    elif args.offline:
        raise ValueError("--offline enrichment requires --statcast-csv")
    else:
        client = StatsApiClient(root / "source_snapshots", timeout=args.timeout)
        source_name = "mlb_statsapi_play_by_play"
        feed_stats = {"cached_feeds": 0, "online_game_feeds": 0,
                      "online_schedule_dates": 0, "missing_known_game_feeds": 0}
        def statcast_records():
            yield from _iter_statsapi_records(
                root, pitches_path, client, online=bool(args.online), stats=feed_stats
            )
    from .streaming_enrichment import enrich_catalog_streaming
    result = enrich_catalog_streaming(root, statcast_records(), source_name=source_name)
    if source_name == "mlb_statsapi_play_by_play":
        result["feed_discovery"] = feed_stats
    _print_json(result)
    return 0


def _validate(args: argparse.Namespace, *, report_only: bool = False) -> int:
    from .catalog import validate_dataset, iter_parquet_rows
    from .reporting import build_dataset_report, write_validation_report
    root = _dataset_root(args)
    try:
        validation = validate_dataset(root)
    except (FileNotFoundError, ValueError) as exc:
        if not (report_only or args.command == "report"):
            raise
        validation = {"valid": False, "error": f"{type(exc).__name__}: {exc}"}
    if report_only or args.command == "report":
        def rows(relative):
            path = root / relative
            return iter_parquet_rows(path) if path.exists() else iter(())
        def raw_rows():
            path = root / "raw" / "manifest.csv"
            if not path.is_file():
                return
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                yield from csv.DictReader(handle)
        tables = {
            "pitches": rows("catalog/pitches.parquet"),
            "labels": rows("catalog/labels.parquet"),
            "video_assets": rows("catalog/video_assets.parquet"),
            "joins": rows("catalog/joins.parquet"),
            "review_queue": rows("qc/review_queue.parquet"),
            "raw_manifest": raw_rows(),
        }
        report = build_dataset_report(**tables, schema_validation=validation)
        report["schema_validation"] = validation
        output = Path(args.output).expanduser() if getattr(args, "output", None) else root / "validation_report.json"
        write_validation_report(report, output)
        _print_json({
            "report_path": str(output),
            "validation_status": report["validation_status"],
            "schema_validity": report["schema_validity"]["status"],
            "research_readiness": report["research_readiness"],
            "schema_validation": validation,
        })
    else:
        _print_json(validation)
    return 0 if validation.get("valid", False) else 2


def _backfill(args: argparse.Namespace) -> int:
    from .backfill import inspect_manifest_rows, resolve_manifest_catalog_ids
    raw_root = Path(args.raw_root).expanduser()
    with Path(args.manifest).expanduser().open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    root = _dataset_root(args)
    pitches_path = root / "catalog" / "pitches.parquet"
    assets_path = root / "catalog" / "video_assets.parquet"
    prior_assets = _read_rows(assets_path) if assets_path.exists() else []
    resolution = None
    known_pitch_ids = None
    if pitches_path.exists():
        pitches = _read_rows(pitches_path)
        known_pitch_ids = {str(row["pitch_uid"]) for row in pitches}
        rows, resolution = resolve_manifest_catalog_ids(rows, pitches, prior_assets)
    result = inspect_manifest_rows(rows, raw_root=raw_root)
    if known_pitch_ids is not None:
        # Never write broken foreign keys or invent a pitch identity when a
        # manifest cannot be tied to the existing v2 pitch catalog.
        result["video_assets"] = [row for row in result["video_assets"] if row["pitch_uid"] in known_pitch_ids]
        result["review_queue"] = [row for row in result["review_queue"] if row["pitch_uid"] in known_pitch_ids]
    assets_by_id = {row["video_asset_id"]: row for row in prior_assets}
    for row in result["video_assets"]:
        existing_asset = assets_by_id.get(row["video_asset_id"], {})
        update = {key: value for key, value in row.items() if value is not None or key not in existing_asset}
        assets_by_id[row["video_asset_id"]] = {**existing_asset, **update}
    review_path = root / "qc" / "review_queue.parquet"
    prior_reviews = _read_rows(review_path) if review_path.exists() else []
    reviews_by_key = {(row["pitch_uid"], row["review_reason"], row.get("source_record_id")): row
                      for row in prior_reviews}
    for review in result["review_queue"]:
        reviews_by_key[(review["pitch_uid"], review["review_reason"], review.get("source_record_id"))] = review
    root.mkdir(parents=True, exist_ok=True)
    from .catalog_versions import commit_catalog_outputs
    with tempfile.TemporaryDirectory(prefix=".v2-backfill-", dir=root) as temp_dir:
        stage = Path(temp_dir)
        staged_assets = stage / "catalog" / "video_assets.parquet"
        staged_reviews = stage / "qc" / "review_queue.parquet"
        _write_rows(list(assets_by_id.values()), staged_assets, "video_assets")
        _write_rows(list(reviews_by_key.values()), staged_reviews, "review_queue")
        generation = commit_catalog_outputs(root, {
            "catalog/video_assets.parquet": staged_assets,
            "qc/review_queue.parquet": staged_reviews,
        })
    summary = {key: len(value) for key, value in result.items()}
    summary["catalog_generation"] = generation["generation"]
    if resolution is not None:
        summary["catalog_identity_resolution"] = {
            "resolved": resolution["resolved"],
            "unresolved": len(resolution["unresolved"]),
            "unresolved_examples": resolution["unresolved"][:20],
        }
    _print_json(summary)
    return 0


def _extract(args: argparse.Namespace) -> int:
    """Run legacy inference on targets selected solely from the v2 catalogs."""
    filters = _filters(args)
    root = _dataset_root(args)
    pitches_path = root / "catalog" / "pitches.parquet"
    assets_path = root / "catalog" / "video_assets.parquet"
    if not pitches_path.is_file() or not assets_path.is_file():
        raise FileNotFoundError(
            "Extraction requires catalog/pitches.parquet and catalog/video_assets.parquet; "
            "run metadata or pilot first."
        )
    from .catalog import iter_parquet_rows
    from .targets import build_catalog_extraction_targets

    targets, selection = build_catalog_extraction_targets(
        iter_parquet_rows(pitches_path), iter_parquet_rows(assets_path), filters,
    )
    script = Path(__file__).resolve().parents[1] / "timeseriesdataset.py"
    planned_command = [sys.executable, "-m", "timeseriesdataset.v2", "extract", "--dataset-root", str(root)]
    if filters.pitcher_ids:
        planned_command.extend(("--pitcher-ids", ",".join(filters.pitcher_ids)))
    if filters.pitcher_names:
        planned_command.extend(("--pitcher-names", ",".join(filters.pitcher_names)))
    if filters.hands:
        planned_command.extend(("--hands", ",".join(filters.hands)))
    if filters.pitch_types:
        planned_command.extend(("--pitch-types", ",".join(filters.pitch_types)))
    if filters.seasons:
        planned_command.extend(("--seasons", ",".join(filters.seasons)))
    if filters.sample_limit is not None:
        planned_command.extend(("--sample-limit", str(filters.sample_limit)))
    planned_command.extend(("--seed", str(filters.seed)))
    if filters.preset == "legacy-gerrit-cole-ff-si":
        planned_command.append("--legacy-gerrit-cole-ff-si")
    if args.preflight:
        planned_command.append("--preflight")
    env = os.environ.copy()
    env.update({
        "TIMESERIESDATASET_OUTPUT_ROOT": str(root.resolve()),
        "PICKLEBOT_RUN_METADATA": "0",
        "PICKLEBOT_RUN_VIDEO_LINK_PREFLIGHT": "1" if args.preflight else "0",
        "PICKLEBOT_RUN_VIDEO_EXTRACTION": "1",
        "PICKLEBOT_PITCHER_IDS": ",".join(filters.pitcher_ids or ()),
        "PICKLEBOT_PITCHER_NAMES": json.dumps(filters.pitcher_names or [], ensure_ascii=False),
        "PICKLEBOT_HANDS": ",".join(filters.hands or ()),
        "PICKLEBOT_PITCH_TYPES": ",".join(filters.pitch_types or ()),
        "PICKLEBOT_SEASONS": ",".join(filters.seasons or ()),
        "PICKLEBOT_SAMPLE_LIMIT": "" if filters.sample_limit is None else str(filters.sample_limit),
        "PICKLEBOT_SEED": str(filters.seed),
        "PICKLEBOT_LEGACY_GERRIT_COLE_FF_SI": "1" if filters.preset == "legacy-gerrit-cole-ff-si" else "0",
        "PICKLEBOT_CATALOG_TARGETS": "",
    })
    if args.dry_run:
        _print_json({
            "command": "extract", "script": str(script), "filters": filters.to_dict(),
            "target_source": "catalog/pitches.parquet + catalog/video_assets.parquet",
            "selection": selection,
            "skip_reasons": {
                "pitch_without_video_asset": selection["selected_pitch_without_video_count"],
                "video_asset_missing_source_url": selection["source_url_missing_count"],
                "video_asset_invalid_source_url": selection["source_url_invalid_count"],
                "video_asset_without_catalog_pitch": selection["orphan_video_asset_count"],
            },
            "target_preview": [{key: row.get(key) for key in
                                ("catalog_pitch_uid", "catalog_video_asset_id", "video_id")}
                               for row in targets[:10]],
            "execution_command": planned_command,
            "gpu_inference": "not_started",
            "environment": {key: value for key, value in env.items()
                             if key.startswith("PICKLEBOT_") or key == "TIMESERIESDATASET_OUTPUT_ROOT"},
        })
        return 0
    if not script.is_file():
        raise FileNotFoundError(f"Legacy RT-DETR/ViTPose extractor is missing: {script}")
    if not targets:
        _print_json({"command": "extract", "selection": selection, "gpu_inference": "not_started",
                     "reason": "no_extractable_catalog_video_assets"})
        return 0

    root.mkdir(parents=True, exist_ok=True)
    manifest_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", suffix=".csv",
            prefix=".v2-extraction-targets-", dir=root, delete=False,
        ) as handle:
            manifest_path = Path(handle.name)
            fieldnames = list(dict.fromkeys(key for row in targets for key in row))
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in targets:
                writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                                 for key, value in row.items()})
        env["PICKLEBOT_CATALOG_TARGETS"] = str(manifest_path)
        completed = subprocess.run([sys.executable, str(script)], env=env, check=False)
        return int(completed.returncode)
    finally:
        if manifest_path is not None:
            manifest_path.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="timeseriesdataset", description="General-purpose MLB pitch dataset v2")
    sub = parser.add_subparsers(dest="command", required=True)

    metadata = sub.add_parser("metadata", help="Stream source metadata into v2 catalog tables")
    metadata.add_argument("--source", action="append", help="Local Parquet file or directory; repeatable")
    metadata.add_argument("--output", help="Dataset output root (default: ./dataset)")
    metadata.add_argument("--cache-dir", help="Metadata download/cache directory")
    metadata.add_argument("--batch-size", type=int, default=4096)
    metadata.add_argument("--dry-run", action="store_true")
    _add_filter_args(metadata)
    metadata.add_argument("--sampling-strategy", choices=("deterministic", "stratified"),
                          help="Catalog selection order (default: deterministic)")

    pilot = sub.add_parser("pilot", help="Create a stratified metadata-only sample; never starts GPU inference")
    pilot.add_argument("--source", action="append", help="Local Parquet file or directory; repeatable")
    pilot.add_argument("--output", help="Dataset output root (default: ./dataset)")
    pilot.add_argument("--cache-dir", help="Metadata download/cache directory")
    pilot.add_argument("--batch-size", type=int, default=4096)
    pilot.add_argument("--dry-run", action="store_true")
    _add_filter_args(pilot)
    pilot.add_argument("--sampling-strategy", choices=("deterministic", "stratified"),
                       help="Sample order (default: stratified)")

    enrich = sub.add_parser("enrich", help="Join local Statcast CSV or cached/online MLB feeds")
    enrich.add_argument("--dataset-root", help="Dataset root (default: ./dataset)")
    enrich.add_argument("--statcast-csv", help="Downloaded Baseball Savant CSV; used offline")
    enrich.add_argument("--offline", action="store_true", help="Never access the network")
    enrich.add_argument("--cache-only", action="store_true", help="Use cached StatsAPI JSON only")
    enrich.add_argument("--online", action="store_true", help="Fetch missing MLB StatsAPI game feeds")
    enrich.add_argument("--timeout", type=float, default=20.0)

    extract = sub.add_parser("extract", help="Run explicit RT-DETR/ViTPose extraction with selected filters")
    extract.add_argument("--dataset-root", help="Raw output root (default: ./dataset)")
    extract.add_argument("--preflight", action="store_true", help="Check video links before extraction")
    extract.add_argument("--dry-run", action="store_true", help="Show settings without network/model/GPU work")
    _add_filter_args(extract)

    backfill = sub.add_parser("backfill", help="Link old raw NPZ/manifest records without re-inference")
    backfill.add_argument("--manifest", required=True, help="Legacy raw manifest CSV")
    backfill.add_argument("--raw-root", required=True, help="Legacy raw output root")
    backfill.add_argument("--dataset-root", help="V2 catalog root (default: ./dataset)")

    validate = sub.add_parser("validate", help="Validate required catalog schemas and primary keys")
    validate.add_argument("--dataset-root", help="Dataset root (default: ./dataset)")

    report = sub.add_parser("report", help="Write validation_report.json with observed distributions and missingness")
    report.add_argument("--dataset-root", help="Dataset root (default: ./dataset)")
    report.add_argument("--output", help="Report JSON path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "metadata":
            return _metadata(args)
        if args.command == "pilot":
            return _metadata(args, pilot=True)
        if args.command == "enrich":
            if args.offline and args.online:
                raise ValueError("--offline and --online cannot be used together")
            if args.cache_only and args.online:
                raise ValueError("--cache-only and --online cannot be used together")
            if args.offline and not args.statcast_csv:
                raise ValueError("--offline requires --statcast-csv")
            return _enrich(args)
        if args.command == "extract":
            return _extract(args)
        if args.command == "backfill":
            return _backfill(args)
        if args.command in {"validate", "report"}:
            return _validate(args, report_only=args.command == "report")
    except (FileNotFoundError, ImportError, KeyError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
