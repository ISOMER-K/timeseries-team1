"""Bounded-memory metadata ingestion and Parquet catalog helpers."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
from typing import Any, Iterable, Mapping

from .config import DatasetFilters, matches_filters
from .metadata import clean, digest, first, integer, iter_source_batches, pitch_identity, source_dataset, text, throwing_hand
from .schemas import PRIMARY_KEYS, catalog_schemas, require_arrow, rows_to_table, validate_table
def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))


def _lineage(source_id, version, now):
    return {"source_dataset": "picklebot-2m", "source_record_id": source_id,
            "source_version": version, "retrieved_at_utc": now, "field_status": "observed"}


def _pitch(row, uid, play, game, evidence, source_id, version, now):
    date = text(first(row, "game_date", "date"))
    raw_pitch = text(first(row, "pitch_type_raw", "pitch_type", "pitch"))
    return {"pitch_uid": uid, "play_id": play, "game_pk": game,
            "at_bat_number": integer(first(row, "at_bat_number", "atBatNumber")),
            "pitch_number": integer(first(row, "pitch_number", "pitchNumber")),
            "game_date": date, "season": text(first(row, "season", "game_year")) or (date[:4] if date else None),
            "pitcher_mlbam_id": text(first(row, "pitcher_mlbam_id", "pitcher_id", "pitcherId")),
            "pitcher_name_source": text(first(row, "pitcher_name_source", "pitcher")),
            "batter_mlbam_id": text(first(row, "batter_mlbam_id", "batter_id", "batterId")),
            "batter_name_source": text(first(row, "batter_name_source", "batter")),
            "p_throws": throwing_hand(row), "stand": text(first(row, "stand", "batter_side")),
            "pitch_type_raw": raw_pitch, "pitch_type_normalized": raw_pitch.upper() if raw_pitch else None,
            "balls": integer(first(row, "balls")), "strikes": integer(first(row, "strikes")),
            "outs_when_up": integer(first(row, "outs_when_up", "outs")),
            "inning": integer(first(row, "inning")), "inning_topbot": text(first(row, "inning_topbot", "half_inning")),
            "on_1b": integer(first(row, "on_1b")), "on_2b": integer(first(row, "on_2b")), "on_3b": integer(first(row, "on_3b")),
            "home_score": integer(first(row, "home_score")), "away_score": integer(first(row, "away_score")),
            "bat_score": integer(first(row, "bat_score")), "fld_score": integer(first(row, "fld_score")),
            "home_team": text(first(row, "home_team")), "away_team": text(first(row, "away_team")),
            "fielder_2_mlbam_id": text(first(row, "fielder_2_mlbam_id", "fielder_2", "catcher_id")),
            "venue_mlb_id": text(first(row, "venue_mlb_id", "venue_id", "venueId")),
            "venue_name_source": text(first(row, "venue_name_source", "venue_name", "venue")),
            "context_enrichment_json": None,
            "pitch_result_source": text(first(row, "pitch_result")),
            "zone_source_raw": text(first(row, "zone")), "source_row_id": source_id, "source_split": text(first(row, "source_split", "split")),
            "identity_method": evidence["method"], "identity_evidence_json": _json(evidence),
            **_lineage(source_id, version, now)}


def _asset(row, uid, source_id, version, now):
    url = text(first(row, "video_link", "source_url"))
    # URL-less records are distinct until their relationship is verified.
    asset_id = "video-" + digest(_json([uid, url if url else source_id]))
    return {"video_asset_id": asset_id, "pitch_uid": uid, "source_url": url,
            "camera_view": "unknown", "view_source": "unknown", "camera_mirror_state": "unknown",
            "camera_motion_type": "unknown", "source_row_id": source_id,
            "status": "not_extracted", "identity_method": "source_url_sha256" if url else "source_row_fallback",
            "identity_evidence_json": _json({"source_row_id": source_id, "source_url_sha256": digest(url) if url else None}),
            **_lineage(source_id, version, now)}


def _incompatible(left, right):
    fields = ("game_date", "pitcher_mlbam_id", "at_bat_number", "pitch_number")
    return [key for key in fields if left.get(key) is not None and right.get(key) is not None and left[key] != right[key]]


def _write_stream(path, name, rows, batch_size):
    _, pq = require_arrow()
    schema = catalog_schemas()[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(str(path), schema) as writer:
        batch = []
        for row in rows:
            batch.append(row)
            if len(batch) >= batch_size:
                writer.write_table(rows_to_table(name, batch))
                batch.clear()
        if batch:
            writer.write_table(rows_to_table(name, batch))


def read_parquet_rows(path: str | Path) -> list[dict[str, Any]]:
    from .catalog_versions import resolve_catalog_read_path
    path = resolve_catalog_read_path(path)
    _, pq = require_arrow()
    return pq.read_table(str(path)).to_pylist()


def iter_parquet_rows(path: str | Path, *, batch_size: int = 4096):
    """Yield Parquet rows in bounded Arrow batches."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    from .catalog_versions import resolve_catalog_read_path
    path = resolve_catalog_read_path(path)
    _, pq = require_arrow()
    parquet = pq.ParquetFile(str(path))
    for batch in parquet.iter_batches(batch_size=batch_size):
        yield from batch.to_pylist()


def write_parquet_rows(rows: Iterable[Mapping[str, Any]], path: str | Path, table_name: str) -> None:
    """Write and validate a catalog table; reject duplicate primary keys."""
    _, pq = require_arrow()
    table = rows_to_table(table_name, rows)
    validate_table(table_name, table)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        pq.write_table(table, str(tmp))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def validate_dataset(dataset_root: str | Path) -> dict[str, Any]:
    """Validate schemas, unique keys and foreign keys using a disk-backed index."""
    _, pq = require_arrow()
    root = Path(dataset_root)
    from .catalog_versions import active_catalog_root
    root = active_catalog_root(root)
    counts = {}
    with tempfile.TemporaryDirectory(prefix="catalog-validation-") as temp:
        db = sqlite3.connect(str(Path(temp) / "keys.sqlite"))
        try:
            db.execute("CREATE TABLE pitches (id TEXT PRIMARY KEY)")
            for name, keys in PRIMARY_KEYS.items():
                path = root / ("qc" if name == "review_queue" else "catalog") / f"{name}.parquet"
                if not path.is_file():
                    raise ValueError(f"Missing catalog table: {path}")
                parquet = pq.ParquetFile(str(path))
                if not parquet.schema_arrow.equals(catalog_schemas()[name], check_metadata=False):
                    raise ValueError(f"{name}: incorrect schema")
                db.execute('CREATE TABLE seen (key TEXT PRIMARY KEY)')
                count = 0
                for batch in parquet.iter_batches(batch_size=4096):
                    table = require_arrow()[0].Table.from_batches([batch], schema=parquet.schema_arrow)
                    validate_table(name, table, check_unique=False)
                    selected_fields = list(keys)
                    if name != "venues":
                        selected_fields.append("pitch_uid")
                    selected_fields = list(dict.fromkeys(selected_fields))
                    for row in table.select(selected_fields).to_pylist():
                        key = _json([row[k] for k in keys])
                        try:
                            db.execute("INSERT INTO seen VALUES (?)", (key,))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError(f"{name}: duplicate primary key {keys}: {key}") from exc
                        if name == "pitches":
                            db.execute("INSERT INTO pitches VALUES (?)", (row["pitch_uid"],))
                        elif name != "venues" and not db.execute("SELECT 1 FROM pitches WHERE id=?", (row["pitch_uid"],)).fetchone():
                            raise ValueError(f"{name}: unknown pitch_uid {row['pitch_uid']}")
                        count += 1
                db.execute("DROP TABLE seen")
                counts[name] = count
        finally:
            db.close()
    return {"valid": True, "counts": counts}


def ingest_metadata(paths: Iterable[str | Path], output_dir: str | Path, filters: DatasetFilters | None = None,
                    *, source_version: str | None = None, batch_size: int = 4096,
                    sampling_strategy: str = "deterministic") -> dict[str, Any]:
    """Snapshot all source rows, then build a selected catalog with deterministic pitch sampling.

    Each snapshot is an unmodified Parquet shard; `snapshot_manifest.json` identifies its
    input and row order. Existing destination files are never overwritten.
    """
    pa, pq = require_arrow()
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("At least one Picklebot Parquet path is required")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if sampling_strategy not in {"deterministic", "stratified"}:
        raise ValueError("sampling_strategy must be 'deterministic' or 'stratified'")
    filters = filters or DatasetFilters()
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory(prefix=".v2-ingest-", dir=root) as temp:
        stage = Path(temp)
        db = sqlite3.connect(str(stage / "index.sqlite"))
        db.executescript('''CREATE TABLE pitches (
                uid TEXT PRIMARY KEY, sample_key TEXT, payload TEXT,
                stratum_key TEXT, pitcher_key TEXT);
            CREATE TABLE assets (id TEXT PRIMARY KEY, uid TEXT, payload TEXT);
            CREATE TABLE venues (venue_id TEXT PRIMARY KEY, payload TEXT);
            CREATE TABLE reviews (uid TEXT, reason TEXT, source_id TEXT, payload TEXT, PRIMARY KEY(uid, reason, source_id));
            CREATE TABLE lineage (source_id TEXT PRIMARY KEY, uid TEXT, asset_id TEXT, selected INTEGER);
        ''')
        manifest = []
        source_count = selected_count = 0
        try:
            for shard, path in enumerate(paths):
                dataset = source_dataset(path)
                snapshot_suffix = ".dataset" if path.is_dir() else ".parquet"
                snapshot = stage / "source_snapshots" / "picklebot" / f"source_rows_{shard:05d}{snapshot_suffix}"
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                manifest.append({"input_path": str(path.resolve()), "snapshot_path": str(snapshot.relative_to(stage)),
                                 "source_version": source_version, "schema": str(dataset.schema)})
                if path.is_dir():
                    shutil.copytree(path, snapshot)
                else:
                    shutil.copy2(path, snapshot)
                offset = 0
                for batch in iter_source_batches(snapshot, batch_size=batch_size):
                    for row in batch.to_pylist():
                        source_id = f"{snapshot.relative_to(stage)}#row={offset}"
                        offset += 1
                        source_count += 1
                        if not matches_filters({**row, "p_throws": throwing_hand(row)}, filters):
                            db.execute("INSERT INTO lineage VALUES (?,NULL,NULL,0)", (source_id,))
                            continue
                        selected_count += 1
                        uid, play, game, evidence = pitch_identity(row, source_id)
                        pitch = _pitch(row, uid, play, game, evidence, source_id, source_version, now)
                        existing = db.execute("SELECT payload FROM pitches WHERE uid=?", (uid,)).fetchone()
                        if existing:
                            conflict = _incompatible(json.loads(existing[0]), pitch)
                            if conflict:
                                original_uid = uid
                                uid = "pitch-" + digest(_json([uid, {key: pitch[key] for key in conflict}]))
                                pitch["pitch_uid"] = uid
                                evidence = {**evidence, "conflict_with_pitch_uid": original_uid, "conflicting_fields": conflict}
                                pitch["identity_evidence_json"] = _json(evidence)
                                review = {"pitch_uid": uid, "review_reason": "external_id_collision", "source_record_id": source_id,
                                          "evidence_json": _json(evidence), "review_status": "pending"}
                                db.execute("INSERT OR IGNORE INTO reviews VALUES (?,?,?,?)", (uid, review["review_reason"], source_id, _json(review)))
                        db.execute("INSERT OR IGNORE INTO pitches VALUES (?,?,?,?,?)", (
                            uid, filters.sample_key(uid), _json(pitch),
                            _json([pitch.get("p_throws") or "unknown", pitch.get("season") or "unknown",
                                   pitch.get("pitch_type_normalized") or "unknown"]),
                            pitch.get("pitcher_mlbam_id") or "__unknown_pitcher__",
                        ))
                        asset = _asset(row, uid, source_id, source_version, now)
                        db.execute("INSERT OR IGNORE INTO assets VALUES (?,?,?)", (asset["video_asset_id"], uid, _json(asset)))
                        venue_id = pitch.get("venue_mlb_id")
                        if venue_id:
                            venue = {
                                "venue_mlb_id": venue_id, "as_of_date": "unknown",
                                "venue_name_source": pitch.get("venue_name_source"),
                                "field_coordinate_frame": "unknown", "field_unit": "unknown",
                                "field_status": "source_missing", "source_dataset": "picklebot-2m",
                                "source_record_id": source_id, "source_version": source_version,
                                "retrieved_at_utc": now,
                            }
                            db.execute("INSERT OR IGNORE INTO venues VALUES (?,?)", (venue_id, _json(venue)))
                        db.execute("INSERT INTO lineage VALUES (?,?,?,1)", (source_id, uid, asset["video_asset_id"]))
                    db.commit()
                manifest[-1]["rows"] = offset
            # Selection is applied at pitch level so all assets of a sampled pitch survive.
            db.execute("CREATE TABLE chosen (uid TEXT PRIMARY KEY)")
            if sampling_strategy == "stratified":
                sql = """WITH pitcher_rows AS (
                        SELECT uid, sample_key, stratum_key, pitcher_key,
                               ROW_NUMBER() OVER (
                                   PARTITION BY stratum_key, pitcher_key ORDER BY sample_key, uid
                               ) AS pitcher_rank
                        FROM pitches
                    ), pitcher_groups AS (
                        SELECT stratum_key, pitcher_key, MIN(sample_key) AS group_key
                        FROM pitcher_rows WHERE pitcher_rank = 1
                        GROUP BY stratum_key, pitcher_key
                    ), pitcher_ordered AS (
                        SELECT stratum_key, pitcher_key,
                               ROW_NUMBER() OVER (
                                   PARTITION BY stratum_key ORDER BY group_key, pitcher_key
                               ) AS pitcher_order
                        FROM pitcher_groups
                    ), stratum_ordered AS (
                        SELECT stratum_key, MIN(group_key) AS stratum_sort_key
                        FROM pitcher_groups GROUP BY stratum_key
                    )
                    INSERT INTO chosen
                    SELECT p.uid FROM pitcher_rows p
                    JOIN pitcher_ordered po USING (stratum_key, pitcher_key)
                    JOIN stratum_ordered so USING (stratum_key)
                    ORDER BY p.pitcher_rank, po.pitcher_order, so.stratum_sort_key, p.sample_key, p.uid"""
            else:
                sql = "INSERT INTO chosen SELECT uid FROM pitches ORDER BY sample_key, uid"
            args = ()
            if filters.sample_limit is not None:
                sql += " LIMIT ?"
                args = (filters.sample_limit,)
            db.execute(sql, args)
            db.commit()
            def records(query):
                for (payload,) in db.execute(query):
                    yield json.loads(payload)
            def selected_venues():
                seen_venues = set()
                for pitch in records("SELECT p.payload FROM pitches p JOIN chosen c ON p.uid=c.uid ORDER BY p.uid"):
                    venue_id = pitch.get("venue_mlb_id")
                    if venue_id and venue_id not in seen_venues:
                        seen_venues.add(venue_id)
                        record = db.execute("SELECT payload FROM venues WHERE venue_id=?", (venue_id,)).fetchone()
                        if record:
                            yield json.loads(record[0])
            _write_stream(stage / "catalog/pitches.parquet", "pitches", records("SELECT p.payload FROM pitches p JOIN chosen c ON p.uid=c.uid ORDER BY p.uid"), batch_size)
            _write_stream(stage / "catalog/video_assets.parquet", "video_assets", records("SELECT a.payload FROM assets a JOIN chosen c ON a.uid=c.uid ORDER BY a.id"), batch_size)
            _write_stream(stage / "catalog/venues.parquet", "venues", selected_venues(), batch_size)
            def placeholders(name):
                for pitch in records("SELECT p.payload FROM pitches p JOIN chosen c ON p.uid=c.uid ORDER BY p.uid"):
                    common = {"pitch_uid": pitch["pitch_uid"], "field_status": "not_requested"}
                    if name == "labels":
                        # Preserve the Picklebot zone only as source data, not a verified Statcast label.
                        yield {**common, "source_dataset": "picklebot-2m", "source_record_id": pitch["source_row_id"],
                               "source_version": source_version, "retrieved_at_utc": now,
                               "zone_source_raw": pitch["zone_source_raw"], "pitch_result_source": pitch["pitch_result_source"],
                               "label_status": "not_requested", "target_type": "plate_crossing_location",
                               "available_at": "post_release", "plate_crossing_reference": "unknown"}
                    elif name == "pitch_physics":
                        yield {**common, "source_dataset": None, "available_at": "post_release"}
                    else:
                        yield {**common, "source_dataset": "baseballsavant_statcast",
                               "join_status": "not_requested", "join_method": "none"}
            for name in ("labels", "pitch_physics", "joins"):
                _write_stream(stage / f"catalog/{name}.parquet", name, placeholders(name), batch_size)
            _write_stream(stage / "qc/review_queue.parquet", "review_queue", records("SELECT r.payload FROM reviews r JOIN chosen c ON r.uid=c.uid ORDER BY r.uid, r.reason, r.source_id"), batch_size)
            lineage_schema = pa.schema([("source_row_id", pa.string()), ("pitch_uid", pa.string()), ("video_asset_id", pa.string()), ("filter_matched", pa.bool_()), ("sample_selected", pa.bool_())])
            lineage_path = stage / "source_snapshots/picklebot/row_lineage.parquet"
            with pq.ParquetWriter(str(lineage_path), lineage_schema) as writer:
                cursor = db.execute("SELECT l.source_id,l.uid,l.asset_id,l.selected,c.uid IS NOT NULL FROM lineage l LEFT JOIN chosen c ON l.uid=c.uid ORDER BY l.source_id")
                while batch := cursor.fetchmany(batch_size):
                    lineage_rows = [
                        dict(zip(lineage_schema.names, (*r[:3], bool(r[3]), bool(r[4])))) for r in batch
                    ]
                    writer.write_table(pa.Table.from_pylist(lineage_rows, schema=lineage_schema))
            (stage / "source_snapshots/picklebot/snapshot_manifest.json").write_text(_json({"source_dataset": "picklebot-2m", "source_version": source_version, "shards": manifest}) + "\n")
            config_dir = stage / "configs"
            config_dir.mkdir(parents=True, exist_ok=True)
            (config_dir / "schema_version.json").write_text(_json({
                "schema_version": "mlb_pitch_dataset_v2",
                "table_schemas": {name: str(schema) for name, schema in catalog_schemas().items()},
                "primary_keys": {name: list(keys) for name, keys in PRIMARY_KEYS.items()},
            }) + "\n")
            (config_dir / "extraction_config.json").write_text(_json({
                "schema_version": "mlb_pitch_dataset_v2",
                "operation": "metadata_ingest",
                "filters": filters.to_dict(),
                "batch_size": batch_size,
                "source_dataset": "picklebot-2m",
                "source_version": source_version,
                "source_rows": source_count,
                "filter_matched_rows": selected_count,
                "sampling_strategy": sampling_strategy,
                "retrieved_at_utc": now,
                "source_sampling_note": "Picklebot-2M is source-selected and is not a representative sample of all MLB pitches.",
            }) + "\n")
            report = validate_dataset(stage)
            destinations = [p for p in stage.rglob("*") if p.is_file() and not p.name.startswith("index.sqlite")]
            table_relatives = {
                "catalog/pitches.parquet", "catalog/video_assets.parquet", "catalog/labels.parquet",
                "catalog/pitch_physics.parquet", "catalog/venues.parquet", "catalog/joins.parquet",
                "qc/review_queue.parquet",
            }
            table_outputs = {
                path.relative_to(stage).as_posix(): path for path in destinations
                if path.relative_to(stage).as_posix() in table_relatives
            }
            other_destinations = [path for path in destinations if path not in table_outputs.values()]
            for path in destinations:
                target = root / path.relative_to(stage)
                if target.exists():
                    raise FileExistsError(f"Refusing to overwrite existing dataset file: {target}")
            for path in other_destinations:
                target = root / path.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(target))
            from .catalog_versions import commit_catalog_outputs
            generation = commit_catalog_outputs(root, table_outputs)
            return {"source_rows": source_count, "filter_matched_rows": selected_count,
                    "counts": report["counts"], "source_version": source_version, "output_dir": str(root),
                    "catalog_generation": generation["generation"], "sampling_strategy": sampling_strategy}
        finally:
            db.close()


from .metadata import download_picklebot_metadata
