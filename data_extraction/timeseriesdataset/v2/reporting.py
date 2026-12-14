"""Streaming dataset summaries and validation-report persistence."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import io
import math
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Iterable, Mapping
import zipfile

from .zones import STATCAST_ZONE_CODES


def _empty(value: Any) -> bool:
    return value is None or str(value).strip().casefold() in {"", "nan", "none", "null", "<na>"}


def _counts(rows: Iterable[Mapping[str, Any]], field: str) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for row in rows:
        value = row.get(field)
        counter["unknown" if _empty(value) else str(value)] += 1
    return dict(sorted(counter.items()))


def _flag(value: Any) -> bool:
    return value is True or str(value).strip().casefold() in {"1", "true", "yes", "y"}


def _local_file_exists(value: Any) -> bool:
    if _empty(value) or "://" in str(value):
        return False
    try:
        return Path(str(value)).is_file()
    except (OSError, ValueError):
        return False


def _raw_pose_temporal_ready(value: Any) -> bool:
    """Check that an extracted NPZ contains aligned pose arrays and usable timestamps."""
    if not _local_file_exists(value):
        return False
    try:
        import numpy as np
        with zipfile.ZipFile(str(value)) as archive:
            def array_header(name: str):
                with archive.open(f"{name}.npy") as handle:
                    version = np.lib.format.read_magic(handle)
                    if version == (1, 0):
                        shape, _fortran_order, dtype = np.lib.format.read_array_header_1_0(handle)
                    else:
                        shape, _fortran_order, dtype = np.lib.format._read_array_header(handle, version)
                    return shape, dtype

            times = np.asarray(np.lib.format.read_array(
                io.BytesIO(archive.read("timestamps_sec.npy")), allow_pickle=False
            ), dtype=np.float64)
            points_shape, points_dtype = array_header("keypoints_xy")
            scores_shape, scores_dtype = array_header("keypoint_scores")
            if (times.ndim != 1 or len(times) == 0 or not np.isfinite(times).all()
                    or (len(times) > 1 and (np.diff(times) < 0).any())):
                return False
            if (points_shape != (len(times), 17, 2) or scores_shape != (len(times), 17)
                    or not np.issubdtype(points_dtype, np.number)
                    or not np.issubdtype(scores_dtype, np.number)):
                return False
            if "pts.npy" in archive.namelist():
                pts = np.asarray(np.lib.format.read_array(
                    io.BytesIO(archive.read("pts.npy")), allow_pickle=False
                ))
                if pts.shape != times.shape or not np.issubdtype(pts.dtype, np.number):
                    return False
                if len(pts) > 1 and (np.diff(pts.astype(np.float64)) < 0).any():
                    return False
        return True
    except (OSError, EOFError, ValueError, KeyError, TypeError, ImportError, zipfile.BadZipFile):
        return False


def _reason_list(value: Any) -> list[str]:
    if _empty(value):
        return []
    raw = str(value).strip()
    try:
        decoded = json.loads(raw)
        if isinstance(decoded, list):
            return [str(reason).strip().removeprefix("pose_qc:") for reason in decoded if str(reason).strip()]
    except (TypeError, ValueError):
        pass
    return [part.strip().removeprefix("pose_qc:") for part in raw.split("|") if part.strip()]


def _unknown(value: Any) -> bool:
    return _empty(value) or str(value).strip().casefold() in {"unknown", "unresolved", "not_checked", "not checked"}


def _verified_release_event(row: Mapping[str, Any], asset_id: str) -> bool:
    if (str(row.get("release_detection_status", "")).casefold() not in {"verified", "manually_verified"}
            or str(row.get("release_event_manual_review_status", "")).casefold() != "verified"
            or _empty(row.get("release_event_frame"))
            or _empty(row.get("release_event_timestamp_sec"))
            or _empty(row.get("release_event_evidence_json"))
            or not asset_id):
        return False
    try:
        frame_value = float(row["release_event_frame"])
        frame = int(frame_value)
        timestamp = float(row["release_event_timestamp_sec"])
        evidence = json.loads(str(row["release_event_evidence_json"]))
        event = evidence["release_event"]
        if not isinstance(evidence, Mapping) or not isinstance(event, Mapping):
            return False
        evidence_frame_value = float(event["frame_index"])
        evidence_frame = int(evidence_frame_value)
        evidence_timestamp = float(event["timestamp_sec"])
    except (TypeError, ValueError, KeyError, json.JSONDecodeError, OverflowError):
        return False
    return (
        frame >= 0 and frame_value.is_integer() and math.isfinite(timestamp) and timestamp >= 0
        and evidence_frame_value.is_integer() and math.isfinite(evidence_timestamp)
        and evidence.get("source_video_asset_id") == asset_id
        and event.get("source_video_asset_id") == asset_id
        and event.get("manual_review_status") == "verified"
        and evidence_frame == frame
        and abs(evidence_timestamp - timestamp) <= 1e-6
    )
def _zone(value: Any) -> str | None:
    if _empty(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return "invalid"
    if not number.is_integer() or str(int(number)) not in {str(item) for item in STATCAST_ZONE_CODES}:
        return "invalid"
    return str(int(number))


def build_dataset_report(
    *,
    pitches: Iterable[Mapping[str, Any]],
    labels: Iterable[Mapping[str, Any]],
    video_assets: Iterable[Mapping[str, Any]],
    joins: Iterable[Mapping[str, Any]],
    review_queue: Iterable[Mapping[str, Any]] = (),
    raw_manifest: Iterable[Mapping[str, Any]] = (),
    schema_validation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build comprehensive metrics in bounded memory; row-level IDs are disk-backed."""
    zone_counts = {str(zone): 0 for zone in STATCAST_ZONE_CODES}
    zone_missing = zone_invalid = label_count = xy_count = zone_xy_count = 0
    plate_x_count = plate_z_count = 0
    pitcher_types: Counter[str] = Counter()
    hands: Counter[str] = Counter()
    seasons: Counter[str] = Counter()
    pitchers: Counter[str] = Counter()
    fps_counts: Counter[str] = Counter()
    asset_fps_counts: Counter[str] = Counter()
    camera_counts: Counter[str] = Counter()
    join_status_counts: Counter[str] = Counter()
    join_method_counts: Counter[str] = Counter()
    statcast_join_status: Counter[str] = Counter()
    review_reasons: Counter[str] = Counter()
    qc_decisions: Counter[str] = Counter()
    qc_reason_counts: Counter[str] = Counter()
    extraction_status: Counter[str] = Counter()
    extraction_execution: Counter[str] = Counter()
    tracking_risk_counts: Counter[str] = Counter()
    review_count = 0
    video_count = pitch_count = raw_count = 0
    raw_files_present = extraction_complete = extraction_reused = successful_extractions = 0
    camera_unknown = camera_review = asset_camera_unknown = 0
    manifest_camera_unknown = tracking_unknown = measurement_failures = 0
    qc_measured = 0
    unresolved_release = 0
    duplicate_pitch_uid_rows = duplicate_asset_id_rows = 0

    with tempfile.TemporaryDirectory(prefix="v2-report-") as temp_dir:
        db = sqlite3.connect(str(Path(temp_dir) / "report.sqlite"))
        db.executescript("""
            CREATE TABLE pitches (uid TEXT PRIMARY KEY, game_pk TEXT, play_id TEXT,
                                  pitcher TEXT, pitch_type TEXT, hand TEXT, season TEXT);
            CREATE TABLE labels (uid TEXT PRIMARY KEY, zone TEXT, xy INTEGER, source TEXT);
            CREATE TABLE assets (asset_id TEXT PRIMARY KEY, uid TEXT, camera TEXT);
            CREATE TABLE raw (video_id TEXT PRIMARY KEY, uid TEXT, asset_id TEXT,
                              complete INTEGER, raw_present INTEGER, qc TEXT,
                              release_verified INTEGER, temporal TEXT, execution TEXT,
                              analysis_ready INTEGER);
            CREATE TABLE joins (uid TEXT, source TEXT, status TEXT, method TEXT);
        """)
        for row in pitches:
            pitch_count += 1
            uid = str(row.get("pitch_uid") or "")
            game_pk = None if _empty(row.get("game_pk")) else str(row.get("game_pk"))
            play_id = None if _empty(row.get("play_id")) else str(row.get("play_id"))
            pitcher = "unknown" if _empty(row.get("pitcher_mlbam_id")) else str(row["pitcher_mlbam_id"])
            pitch_type = "unknown" if _empty(row.get("pitch_type_normalized")) else str(row["pitch_type_normalized"])
            hand = "unknown" if _empty(row.get("p_throws")) else str(row["p_throws"]).upper()
            season = "unknown" if _empty(row.get("season")) else str(row["season"])
            pitchers[pitcher] += 1
            pitcher_types[pitch_type] += 1
            hands[hand] += 1
            seasons[season] += 1
            if uid:
                cursor = db.execute("INSERT OR IGNORE INTO pitches VALUES (?,?,?,?,?,?,?)",
                                    (uid, game_pk, play_id, pitcher, pitch_type, hand, season))
                duplicate_pitch_uid_rows += int(cursor.rowcount == 0)

        for row in labels:
            label_count += 1
            uid = str(row.get("pitch_uid") or "")
            zone = _zone(row.get("zone_statcast_raw"))
            label_source = "unknown" if _empty(row.get("label_source")) else str(row["label_source"])
            plate_x_observed = int(not _empty(row.get("plate_x_ft")))
            plate_z_observed = int(not _empty(row.get("plate_z_ft")))
            xy = int(plate_x_observed and plate_z_observed)
            if zone is None:
                zone_missing += 1
            elif zone == "invalid":
                zone_invalid += 1
            else:
                zone_counts[zone] += 1
            xy_count += xy
            plate_x_count += plate_x_observed
            plate_z_count += plate_z_observed
            zone_xy_count += int(zone not in {None, "invalid"} and bool(xy))
            if uid:
                db.execute("INSERT OR REPLACE INTO labels VALUES (?,?,?,?)", (uid, zone, xy, label_source))

        for row in video_assets:
            video_count += 1
            uid = str(row.get("pitch_uid") or "")
            asset_id = str(row.get("video_asset_id") or "")
            camera = "unknown" if _empty(row.get("camera_view")) else str(row["camera_view"])
            camera_counts[camera] += 1
            asset_camera_unknown += int(_unknown(camera))
            camera_unknown += int(_unknown(camera))
            if asset_id:
                cursor = db.execute("INSERT OR IGNORE INTO assets VALUES (?,?,?)", (asset_id, uid, camera))
                duplicate_asset_id_rows += int(cursor.rowcount == 0)
            if not _empty(row.get("fps_reported")):
                asset_fps_counts[str(row["fps_reported"])] += 1

        for row in joins:
            status = "unknown" if _empty(row.get("join_status")) else str(row["join_status"])
            source = "unknown" if _empty(row.get("source_dataset")) else str(row["source_dataset"])
            method = "unknown" if _empty(row.get("join_method")) else str(row["join_method"])
            join_status_counts[status] += 1
            join_method_counts[method] += 1
            if source == "baseballsavant_statcast":
                statcast_join_status[status] += 1
            db.execute("INSERT INTO joins VALUES (?,?,?,?)",
                       (str(row.get("pitch_uid") or ""), source, status, method))

        for row in review_queue:
            review_count += 1
            reason = "unknown" if _empty(row.get("review_reason")) else str(row["review_reason"])
            review_reasons[reason] += 1

        for row in raw_manifest:
            raw_count += 1
            video_id = str(row.get("video_id") or f"manifest-row-{raw_count}")
            uid = str(row.get("pitch_uid") or row.get("catalog_pitch_uid") or "")
            asset_id = str(row.get("video_asset_id") or row.get("catalog_video_asset_id") or "")
            if not uid and asset_id:
                linked = db.execute("SELECT uid FROM assets WHERE asset_id=?", (asset_id,)).fetchone()
                uid = linked[0] if linked else ""
            status = "unknown" if _empty(row.get("status")) else str(row["status"])
            execution = "unknown" if _empty(row.get("extraction_execution")) else str(row["extraction_execution"])
            qc = "unknown" if _empty(row.get("qc_decision")) else str(row["qc_decision"]).casefold()
            complete = _flag(row.get("extraction_complete"))
            raw_present = _local_file_exists(row.get("keypoint_file"))
            temporal_arrays_valid = _raw_pose_temporal_ready(row.get("keypoint_file"))
            release_verified = _verified_release_event(row, asset_id)
            temporal = "unknown" if _empty(row.get("temporal_validation_status")) else str(row["temporal_validation_status"]).casefold()
            measurement = ("unknown" if _empty(row.get("pose_measurement_status"))
                           else str(row.get("pose_measurement_status")).casefold())
            reasons_for_row = _reason_list(row.get("qc_reasons"))
            qc_reason_counts.update(reasons_for_row)
            camera_is_unknown = _unknown(row.get("camera_view"))
            tracking_value = "unknown" if _unknown(row.get("tracking_id_switch_risk")) else str(row.get("tracking_id_switch_risk")).casefold()
            tracking_risk_counts[tracking_value] += 1
            manifest_camera_unknown += int(camera_is_unknown)
            tracking_unknown += int(_unknown(tracking_value))
            measurement_failure_reasons = {
                "no_confident_pose", "no_usable_frames", "no_usable_throwing_arm",
                "pose_measurement_failed", "pose_measurement_unavailable",
            }
            measurement_failures += int(
                measurement in {"failed", "unavailable", "error"}
                or bool(set(reasons_for_row) & measurement_failure_reasons)
            )
            analysis_ready = bool(
                complete and raw_present and temporal_arrays_valid and measurement == "measured"
                and qc in {"pass", "review"}
            )
            extraction_status[status] += 1
            extraction_execution[execution] += 1
            qc_decisions[qc] += 1
            qc_measured += int(measurement == "measured")
            extraction_complete += int(complete)
            successful_extractions += int(complete and raw_present)
            extraction_reused += int(execution == "checkpoint_reused")
            raw_files_present += int(raw_present)
            camera_unknown += int(camera_is_unknown)
            camera_review += int(_flag(row.get("camera_view_review_required")))
            unresolved_release += int(not release_verified)
            db.execute("INSERT OR REPLACE INTO raw VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (video_id, uid, asset_id, int(complete), int(raw_present), qc,
                        int(release_verified), temporal, execution, int(analysis_ready)))
            if not _empty(row.get("fps")):
                fps_counts[str(row["fps"])] += 1

        db.commit()
        external_duplicates = db.execute("""
            SELECT COUNT(*) FROM (
                SELECT game_pk, play_id FROM pitches
                WHERE game_pk IS NOT NULL AND play_id IS NOT NULL
                GROUP BY game_pk, play_id HAVING COUNT(*) > 1
            )
        """).fetchone()[0]
        catalog_linked_raw = db.execute(
            "SELECT COUNT(*) FROM raw r JOIN pitches p ON p.uid=r.uid"
        ).fetchone()[0]
        exact_statcast_matches = statcast_join_status.get("matched_exact", 0)
        statcast_matched = sum(
            count for status, count in statcast_join_status.items()
            if status in {"matched_exact", "matched_crosschecked"}
        )
        statcast_join_total = sum(statcast_join_status.values())
        exact_rate = exact_statcast_matches / pitch_count if pitch_count else 0.0
        matched_rate = statcast_matched / pitch_count if pitch_count else 0.0
        raw_ready_pitches = db.execute("""
            SELECT COUNT(DISTINCT p.uid) FROM pitches p JOIN raw r ON r.uid=p.uid
            WHERE r.complete=1 AND r.raw_present=1
        """).fetchone()[0]
        analysis_ready_pitches = db.execute("""
            SELECT COUNT(DISTINCT p.uid) FROM pitches p JOIN raw r ON r.uid=p.uid
            WHERE r.analysis_ready=1
        """).fetchone()[0]
        zone_analysis_ready_pitches = db.execute("""
            SELECT COUNT(DISTINCT p.uid) FROM pitches p
            JOIN labels l ON l.uid=p.uid
            JOIN joins j ON j.uid=p.uid AND j.source='baseballsavant_statcast'
            WHERE l.zone IS NOT NULL AND l.zone!='invalid' AND l.source='statcast'
              AND j.status IN ('matched_exact','matched_crosschecked')
        """).fetchone()[0]
        extracted_pitches = db.execute("""
            SELECT COUNT(DISTINCT p.uid) FROM pitches p JOIN raw r ON r.uid=p.uid
            WHERE r.complete=1 AND r.raw_present=1
        """).fetchone()[0]
        qc_pass_pitches = db.execute("""
            SELECT COUNT(DISTINCT p.uid) FROM pitches p JOIN raw r ON r.uid=p.uid
            WHERE r.complete=1 AND r.raw_present=1 AND r.qc='pass'
        """).fetchone()[0]
        timing_safe_pitches = db.execute("""
            SELECT COUNT(DISTINCT p.uid) FROM pitches p
            JOIN labels l ON l.uid=p.uid
            JOIN raw r ON r.uid=p.uid
            JOIN joins j ON j.uid=p.uid AND j.source='baseballsavant_statcast'
            WHERE l.zone IS NOT NULL AND l.zone != 'invalid' AND l.source='statcast'
              AND j.status IN ('matched_exact','matched_crosschecked')
              AND r.analysis_ready=1 AND r.qc='pass'
              AND r.release_verified=1
              AND r.temporal IN ('passed','validated')
        """).fetchone()[0]
        valid_label_pitches = zone_analysis_ready_pitches
        no_zone = max(0, pitch_count - zone_analysis_ready_pitches)
        no_extraction = db.execute("""
            SELECT COUNT(*) FROM pitches p WHERE NOT EXISTS (
              SELECT 1 FROM raw r WHERE r.uid=p.uid AND r.complete=1 AND r.raw_present=1
            )
        """).fetchone()[0]
        qc_not_pass = db.execute("""
            SELECT COUNT(*) FROM pitches p WHERE EXISTS (
              SELECT 1 FROM raw r WHERE r.uid=p.uid AND r.complete=1 AND r.raw_present=1
            ) AND NOT EXISTS (
              SELECT 1 FROM raw r WHERE r.uid=p.uid AND r.complete=1 AND r.raw_present=1 AND r.qc='pass'
            )
        """).fetchone()[0]
        timing_not_verified = db.execute("""
            SELECT COUNT(*) FROM pitches p WHERE EXISTS (
              SELECT 1 FROM raw r WHERE r.uid=p.uid AND r.complete=1 AND r.raw_present=1 AND r.qc='pass'
            ) AND NOT EXISTS (
              SELECT 1 FROM raw r WHERE r.uid=p.uid AND r.complete=1 AND r.raw_present=1 AND r.qc='pass'
                AND r.release_verified=1 AND r.temporal IN ('passed','validated')
            )
        """).fetchone()[0]
        duplicate_video_assets_per_pitch = db.execute("""
            SELECT COUNT(*) FROM (
                SELECT uid FROM assets WHERE uid IS NOT NULL AND uid != '' GROUP BY uid HAVING COUNT(*) > 1
            )
        """).fetchone()[0]
        db.close()
        if not fps_counts:
            fps_counts = asset_fps_counts

    pitches_without_labels = max(0, pitch_count - label_count)
    missing_counts = {
        "zone_statcast_raw": zone_missing + pitches_without_labels,
        "plate_x_ft": max(0, label_count - plate_x_count),
        "plate_z_ft": max(0, label_count - plate_z_count),
        "raw_npz_file": max(0, raw_count - raw_files_present),
        "raw_manifest_catalog_links": max(0, raw_count - catalog_linked_raw),
    }
    join_count = sum(join_status_counts.values())
    qc_decision_counts = {name: int(qc_decisions.get(name, 0)) for name in ("pass", "review", "reject", "unknown")}
    qc_denominator = sum(qc_decision_counts.values())
    qc_decision_ratios = {
        name: (count / qc_denominator if qc_denominator else 0.0)
        for name, count in qc_decision_counts.items()
    }
    stage_counts = {
        "raw_ready": int(raw_ready_pitches),
        "analysis_ready": int(analysis_ready_pitches),
        "zone_analysis_ready": int(zone_analysis_ready_pitches),
        "pre_release_ready": int(timing_safe_pitches),
    }
    stages = {
        name: {
            "count": count,
            "catalog_pitch_count": int(pitch_count),
            "ratio": count / pitch_count if pitch_count else 0.0,
        }
        for name, count in stage_counts.items()
    }
    research_status = (
        "ready" if pitch_count > 0 and timing_safe_pitches == pitch_count
        else "partial" if any(stage_counts.values())
        else "not_ready"
    )
    schema_valid = None if schema_validation is None else bool(schema_validation.get("valid", False))
    schema_validity = {
        "status": "not_checked" if schema_valid is None else ("valid" if schema_valid else "invalid"),
        "valid": schema_valid,
        "table_counts": dict((schema_validation or {}).get("counts") or {}),
        "error": (schema_validation or {}).get("error"),
    }
    reasons = {
        "no_valid_statcast_zone": int(no_zone),
        "no_successful_raw_npz": int(no_extraction),
        "pose_qc_not_pass": int(qc_not_pass),
        "release_timing_not_verified": int(timing_not_verified),
    }
    return {
        "schema_version": "mlb_pitch_dataset_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "counts": {
            "pitches": pitch_count, "pitchers_with_ids": sum(key != "unknown" for key in pitchers),
            "video_assets": video_count, "labels": label_count, "joins": join_count,
            "statcast_join_records": statcast_join_total, "review_queue": review_count,
            "raw_manifest_rows": raw_count, "raw_files_present": raw_files_present,
            "extraction_complete": extraction_complete, "successful_extractions": successful_extractions,
            "checkpoint_reused": extraction_reused,
        },
        "pitchers": dict(sorted(pitchers.items())),
        "pitch_types": dict(sorted(pitcher_types.items())),
        "throwing_hands": dict(sorted(hands.items())),
        "seasons": dict(sorted(seasons.items())),
        "fps": dict(sorted(fps_counts.items())),
        "camera_views": dict(sorted(camera_counts.items())),
        "camera_quality": {
            "unknown_or_unresolved": camera_unknown,
            "unknown_view_rows": manifest_camera_unknown,
            "catalog_asset_unknown_rows": asset_camera_unknown,
            "manifest_unknown_view_rows": manifest_camera_unknown,
            "review_required": camera_review,
        },
        "tracking_quality": {
            "risk_counts": dict(sorted(tracking_risk_counts.items())),
            "unknown_risk_rows": tracking_unknown,
        },
        "join_status_counts": dict(sorted(join_status_counts.items())),
        "join_method_counts": dict(sorted(join_method_counts.items())),
        "statcast_matching": {
            "matched_exact": exact_statcast_matches,
            "matched_any_verified": statcast_matched,
            "records": statcast_join_total,
            "exact_match_rate_per_catalog_pitch": exact_rate,
            "verified_match_rate_per_catalog_pitch": matched_rate,
            "status_counts": dict(sorted(statcast_join_status.items())),
        },
        "zone_distribution": zone_counts,
        "label_coverage": {
            "statcast_zone_observed": sum(zone_counts.values()),
            "plate_xy_observed": xy_count,
            "plate_x_observed": plate_x_count,
            "plate_z_observed": plate_z_count,
            "labels_without_zone": zone_missing,
            "labels_with_zone_xy": zone_xy_count,
        },
        "pose_quality": {
            "measurement_status_measured": qc_measured,
            "decision_counts": qc_decision_counts,
            "decision_ratios": qc_decision_ratios,
            "reason_counts": dict(sorted(qc_reason_counts.items())),
            "measurement_failure_rows": measurement_failures,
            "unknown_camera_rows": manifest_camera_unknown,
            "unknown_tracking_risk_rows": tracking_unknown,
        },
        "extraction": {
            "status_counts": dict(sorted(extraction_status.items())),
            "execution_counts": dict(sorted(extraction_execution.items())),
            "raw_npz_present": raw_files_present,
            "extraction_complete": extraction_complete,
        },
        "training_eligibility": {
            "valid_zone_pitches": int(valid_label_pitches),
            "pitches_with_successful_raw_npz": int(extracted_pitches),
            "pitches_passing_pose_qc": int(qc_pass_pitches),
            "usable_for_zone_training": int(timing_safe_pitches),
            "exclusion_reason_counts": reasons,
            "release_time_unverified_manifest_rows": unresolved_release,
            "requires_verified_release_and_temporal_validation": True,
        },
        "research_readiness": {
            "status": research_status,
            "stages": stages,
            "definitions": {
                "raw_ready": "catalog pitch has extraction_complete=true and a readable local raw NPZ",
                "analysis_ready": "raw_ready plus aligned COCO-17 arrays, finite monotonic timestamps/PTS, measured pose, and qc_decision pass or review; release timing is not required",
                "zone_analysis_ready": "valid Statcast zone from a unique verified MLB/Statcast join; raw pose is not required",
                "pre_release_ready": "analysis_ready plus qc_decision=pass, valid verified Statcast target, manually verified release event, and passed temporal boundary validation",
            },
        },
        "schema_validity": schema_validity,
        "data_quality": {
            "duplicate_pitch_uid_rows": duplicate_pitch_uid_rows,
            "duplicate_game_play_id_groups": int(external_duplicates),
            "duplicate_video_asset_id_rows": duplicate_asset_id_rows,
            "pitches_with_multiple_video_assets": int(duplicate_video_assets_per_pitch),
            "camera_view_unknown_or_unresolved_asset_or_raw_rows": camera_unknown,
            "review_reason_counts": dict(sorted(review_reasons.items())),
            "review_queue_rows": review_count,
        },
        "missing_counts": missing_counts,
        "invalid_counts": {"zone_statcast_raw": zone_invalid},
        "known_sampling_biases": [
            "Picklebot-2M video availability is source-selected and is not a representative sample of all MLB pitches.",
            "Pitch result and pitch-type/year distributions can be confounded; evaluate grouped splits and sampling bias.",
        ],
        # Legacy field is deliberately research readiness, never a schema-validity claim.
        "validation_status": research_status,
    }


def write_validation_report(report: Mapping[str, Any], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".part")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    return output
