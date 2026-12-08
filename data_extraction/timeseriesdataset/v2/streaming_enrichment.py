"""Disk-backed pitch joins for catalogs too large to materialize in memory."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Iterable, Mapping

from .catalog import _write_stream, iter_parquet_rows
from .enrichment import match_statcast_pitch, normalize_statcast_record, _key, _pitch_update_from_record, _merge_label_records
from .schemas import PRIMARY_KEYS, catalog_schemas, require_arrow


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))


def _insert_existing(db: sqlite3.Connection, root: Path, table: str, relative_path: str, *, batch_size: int) -> int:
    path = root / relative_path
    if not path.exists():
        return 0
    count = 0
    key_fields = PRIMARY_KEYS[table]
    for row in iter_parquet_rows(path, batch_size=batch_size):
        key = _json([row.get(field) for field in key_fields])
        try:
            db.execute("INSERT INTO records VALUES (?,?,?)", (table, key, _json(row)))
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"{table} contains duplicate primary key {key_fields}: {key}") from exc
        count += 1
    return count


def _write_records(db: sqlite3.Connection, stage: Path, table: str, *, batch_size: int) -> int:
    table_path = stage / ("qc" if table == "review_queue" else "catalog") / f"{table}.parquet"
    query = "SELECT payload FROM records WHERE table_name=? ORDER BY record_key"
    cursor = db.execute(query, (table,))
    def rows():
        while batch := cursor.fetchmany(batch_size):
            for (payload,) in batch:
                yield json.loads(payload)
    _write_stream(table_path, table, rows(), batch_size)
    return db.execute("SELECT COUNT(*) FROM records WHERE table_name=?", (table,)).fetchone()[0]


def _source_pitcher(record: Mapping[str, Any]) -> str | None:
    for field in ("pitcher_mlbam_id", "pitcher_id", "pitcher"):
        value = _key(record.get(field))
        if value is not None:
            return value
    return None


def _load_source_index(db: sqlite3.Connection, records: Iterable[Mapping[str, Any]]) -> int:
    count = 0
    for record in records:
        row = dict(record)
        game = _key(row.get("game_pk") or row.get("gamePk"))
        play = _key(row.get("play_id") or row.get("playId"))
        at_bat = _key(row.get("at_bat_number"))
        pitch_number = _key(row.get("pitch_number"))
        pitcher = _source_pitcher(row)
        db.execute(
            "INSERT INTO source_records(game_pk,play_id,at_bat_number,pitch_number,pitcher,payload) VALUES (?,?,?,?,?,?)",
            (game, play, at_bat, pitch_number, pitcher, _json(row)),
        )
        count += 1
        if count % 2048 == 0:
            db.commit()
    db.commit()
    return count


def _lookup_candidates(db: sqlite3.Connection, pitch: Mapping[str, Any]) -> list[dict[str, Any]]:
    game = _key(pitch.get("game_pk") or pitch.get("gamePk"))
    play = _key(pitch.get("play_id") or pitch.get("playId"))
    if play:
        if game:
            rows = db.execute("SELECT payload FROM source_records WHERE game_pk=? AND play_id=?", (game, play)).fetchall()
        else:
            rows = []
        if not rows:
            rows = db.execute("SELECT payload FROM source_records WHERE play_id=?", (play,)).fetchall()
        if rows:
            return [json.loads(payload) for (payload,) in rows]
    at_bat = _key(pitch.get("at_bat_number"))
    pitch_number = _key(pitch.get("pitch_number"))
    pitcher = _key(pitch.get("pitcher_mlbam_id") or pitch.get("pitcher_id"))
    if not all((game, at_bat, pitch_number, pitcher)):
        return []
    rows = db.execute(
        "SELECT payload FROM source_records WHERE game_pk=? AND at_bat_number=? AND pitch_number=?",
        (game, at_bat, pitch_number),
    ).fetchall()
    return [json.loads(payload) for (payload,) in rows]


def enrich_catalog_streaming(
    dataset_root: str | Path,
    source_records: Iterable[Mapping[str, Any]],
    *,
    source_name: str = "baseballsavant_statcast",
    batch_size: int = 4096,
) -> dict[str, Any]:
    """Enrich catalogs with SQLite-backed joins and bounded Parquet batches.

    Candidate source records and existing tables are indexed on disk; only one
    Parquet batch and one pitch's matching candidates are resident at a time.
    Original source snapshots and raw NPZ/trace files are never edited.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    pa, pq = require_arrow()
    root = Path(dataset_root)
    pitches_path = root / "catalog" / "pitches.parquet"
    if not pitches_path.is_file():
        raise FileNotFoundError(f"Missing pitch catalog: {pitches_path}")
    with tempfile.TemporaryDirectory(prefix=".v2-enrich-", dir=root) as temp_dir:
        temp = Path(temp_dir)
        db = sqlite3.connect(str(temp / "enrichment.sqlite"))
        try:
            db.executescript("""
                CREATE TABLE records (table_name TEXT NOT NULL, record_key TEXT NOT NULL, payload TEXT NOT NULL,
                                      PRIMARY KEY(table_name, record_key));
                CREATE TABLE source_records (source_id INTEGER PRIMARY KEY, game_pk TEXT, play_id TEXT,
                                             at_bat_number TEXT, pitch_number TEXT, pitcher TEXT, payload TEXT NOT NULL);
                CREATE INDEX source_exact ON source_records(game_pk, play_id);
                CREATE INDEX source_play_id ON source_records(play_id);
                CREATE INDEX source_fallback ON source_records(game_pk, at_bat_number, pitch_number, pitcher);
            """)
            indexed_rows = _load_source_index(db, source_records)
            existing_counts = {
                "pitches": _insert_existing(db, root, "pitches", "catalog/pitches.parquet", batch_size=batch_size),
                "labels": _insert_existing(db, root, "labels", "catalog/labels.parquet", batch_size=batch_size),
                "pitch_physics": _insert_existing(db, root, "pitch_physics", "catalog/pitch_physics.parquet", batch_size=batch_size),
                "venues": _insert_existing(db, root, "venues", "catalog/venues.parquet", batch_size=batch_size),
                "joins": _insert_existing(db, root, "joins", "catalog/joins.parquet", batch_size=batch_size),
                "review_queue": _insert_existing(db, root, "review_queue", "qc/review_queue.parquet", batch_size=batch_size),
            }
            db.commit()
            pitch_count = matched_count = ambiguous_count = unmatched_count = 0
            for pitch in iter_parquet_rows(pitches_path, batch_size=batch_size):
                pitch_count += 1
                uid = pitch.get("pitch_uid")
                if not uid:
                    raise ValueError("pitches.parquet contains a row without pitch_uid")
                candidates = _lookup_candidates(db, pitch)
                join = match_statcast_pitch(pitch, candidates)
                join_row = {
                    "pitch_uid": uid, "source_dataset": source_name,
                    "join_status": join["join_status"], "join_method": join["join_method"],
                    "join_confidence": join["join_confidence"],
                    "join_evidence_json": _json(join["join_evidence"]),
                }
                db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?)",
                           ("joins", _json([uid, source_name]), _json(join_row)))
                record = join["record"]
                if record is None:
                    label_key = _json([uid])
                    if not db.execute("SELECT 1 FROM records WHERE table_name='labels' AND record_key=?", (label_key,)).fetchone():
                        label_status = "join_ambiguous" if join["join_status"] == "join_ambiguous" else "source_missing"
                        placeholder = {
                            "pitch_uid": uid, "zone_source_raw": pitch.get("zone_source_raw"),
                            "pitch_result_source": pitch.get("pitch_result_source"),
                            "source_dataset": source_name, "source_record_id": None,
                            "source_version": None, "retrieved_at_utc": None,
                            "field_status": label_status, "label_status": label_status,
                        }
                        db.execute("INSERT INTO records VALUES (?,?,?)", ("labels", label_key, _json(placeholder)))
                    if not db.execute("SELECT 1 FROM records WHERE table_name='pitch_physics' AND record_key=?", (label_key,)).fetchone():
                        placeholder_physics = {
                            "pitch_uid": uid, "source_dataset": source_name,
                            "source_record_id": None, "source_version": None,
                            "retrieved_at_utc": None, "available_at": "post_release",
                            "field_status": "source_missing",
                        }
                        db.execute("INSERT INTO records VALUES (?,?,?)", ("pitch_physics", label_key, _json(placeholder_physics)))
                    if join["join_status"] == "join_ambiguous":
                        ambiguous_count += 1
                    else:
                        unmatched_count += 1
                    review = {
                        "pitch_uid": uid,
                        "review_reason": ("ambiguous_external_join" if join["join_status"] == "join_ambiguous"
                                          else "unresolved_external_join"),
                        "source_record_id": None,
                        "evidence_json": _json(join_row), "review_status": "pending",
                    }
                    review_key = _json([uid, review["review_reason"], review["source_record_id"]])
                    db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?)",
                               ("review_queue", review_key, _json(review)))
                    continue
                matched_count += 1
                source_id = str(record.get("source_record_id") or "") or None
                normalized = normalize_statcast_record(
                    record, source_record_id=source_id,
                    game_date=record.get("game_date") or pitch.get("game_date"),
                    retrieved_at_utc=record.get("retrieved_at_utc"),
                    source_dataset=source_name,
                )
                label = {**normalized["labels"], "pitch_uid": uid,
                         "label_join_confidence": join["join_confidence"],
                         "zone_source_raw": pitch.get("zone_source_raw"),
                         "pitch_result_source": pitch.get("pitch_result_source")}
                old_label_key = _json([uid])
                old_label_row = db.execute("SELECT payload FROM records WHERE table_name='labels' AND record_key=?", (old_label_key,)).fetchone()
                old_label = json.loads(old_label_row[0]) if old_label_row else {}
                if (old_label.get("source_dataset") == source_name
                        and old_label.get("source_record_id") == source_id
                        and old_label.get("source_version") == record.get("source_version")):
                    label["retrieved_at_utc"] = old_label.get("retrieved_at_utc")
                label = _merge_label_records(old_label, label)
                db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?)", ("labels", old_label_key, _json(label)))
                physics = {**normalized["pitch_physics"], "pitch_uid": uid}
                old_physics = db.execute("SELECT payload FROM records WHERE table_name='pitch_physics' AND record_key=?", (old_label_key,)).fetchone()
                merged_physics = {**(json.loads(old_physics[0]) if old_physics else {}), **physics}
                # Nulls from a partial source cannot erase a previously observed value.
                if old_physics:
                    old_values = json.loads(old_physics[0])
                    if (old_values.get("source_dataset") == source_name
                            and old_values.get("source_record_id") == source_id
                            and old_values.get("source_version") == record.get("source_version")):
                        physics["retrieved_at_utc"] = old_values.get("retrieved_at_utc")
                    incoming = {key: value for key, value in physics.items() if value is not None}
                    for key in list(incoming):
                        if key.endswith("_source_unit") and physics.get(key.removesuffix("_source_unit")) is None:
                            incoming.pop(key)
                    if old_values.get("field_status") == "observed" and physics.get("field_status") != "observed":
                        incoming.pop("field_status", None)
                    merged_physics = {**old_values, **incoming}
                db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?)", ("pitch_physics", old_label_key, _json(merged_physics)))
                update = _pitch_update_from_record(record, str(uid), source_name)
                if update.get("game_date") and not pitch.get("season"):
                    update["season"] = update["game_date"][:4]
                merged_pitch = {**pitch, **update}
                pitch_key = _json([uid])
                db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?)", ("pitches", pitch_key, _json(merged_pitch)))
                venue_id = merged_pitch.get("venue_mlb_id")
                if venue_id:
                    venue_key = _json([str(venue_id), "unknown"])
                    if not db.execute("SELECT 1 FROM records WHERE table_name='venues' AND record_key=?", (venue_key,)).fetchone():
                        venue = {
                            "venue_mlb_id": str(venue_id), "as_of_date": "unknown",
                            "venue_name_source": update.get("venue_name_source"),
                            "field_coordinate_frame": "unknown", "field_unit": "unknown",
                            "field_status": "source_missing", "source_dataset": source_name,
                            "source_record_id": source_id, "source_version": record.get("source_version"),
                            "retrieved_at_utc": record.get("retrieved_at_utc"),
                        }
                        db.execute("INSERT INTO records VALUES (?,?,?)", ("venues", venue_key, _json(venue)))
                for reason in join.get("review_reasons", []):
                    review = {"pitch_uid": uid, "review_reason": reason, "source_record_id": source_id,
                              "evidence_json": _json(join_row), "review_status": "pending"}
                    review_key = _json([uid, reason, source_id])
                    db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?)",
                               ("review_queue", review_key, _json(review)))
                if label["label_status"] == "invalid":
                    reason = "invalid_statcast_zone"
                    review = {"pitch_uid": uid, "review_reason": reason, "source_record_id": source_id,
                              "evidence_json": _json({"zone": label["zone_statcast_raw"]}), "review_status": "pending"}
                    review_key = _json([uid, reason, source_id])
                    db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?)", ("review_queue", review_key, _json(review)))
                if pitch_count % 1024 == 0:
                    db.commit()
            db.commit()

            stage = temp / "output"
            table_counts = {}
            for table in ("pitches", "labels", "pitch_physics", "venues", "joins", "review_queue"):
                table_counts[table] = _write_records(db, stage, table, batch_size=batch_size)
                parquet_path = stage / ("qc" if table == "review_queue" else "catalog") / f"{table}.parquet"
                parquet = pq.ParquetFile(str(parquet_path))
                expected_schema = catalog_schemas()[table]
                if not parquet.schema_arrow.equals(expected_schema, check_metadata=False):
                    raise ValueError(f"generated {table} table does not match its schema")
                for batch in parquet.iter_batches(batch_size=batch_size):
                    from .schemas import validate_table
                    validate_table(table, pa.Table.from_batches([batch], schema=parquet.schema_arrow), check_unique=False)
            outputs = {
                "catalog/pitches.parquet": stage / "catalog/pitches.parquet",
                "catalog/labels.parquet": stage / "catalog/labels.parquet",
                "catalog/pitch_physics.parquet": stage / "catalog/pitch_physics.parquet",
                "catalog/venues.parquet": stage / "catalog/venues.parquet",
                "catalog/joins.parquet": stage / "catalog/joins.parquet",
                "qc/review_queue.parquet": stage / "qc/review_queue.parquet",
            }
            from .catalog_versions import commit_catalog_outputs
            generation = commit_catalog_outputs(root, outputs)
            return {"source_records_indexed": indexed_rows, "pitches_scanned": pitch_count,
                    "matched": matched_count, "ambiguous": ambiguous_count,
                    "unmatched": unmatched_count, "counts": table_counts,
                    "existing_rows": existing_counts, "source": source_name,
                    "catalog_generation": generation["generation"]}
        finally:
            db.close()
