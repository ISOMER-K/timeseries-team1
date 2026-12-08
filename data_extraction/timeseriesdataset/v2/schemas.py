"""Explicit Parquet catalog schemas and inexpensive structural validation."""
from __future__ import annotations

from typing import Any, Iterable, Mapping


def require_arrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Catalog ingestion requires pyarrow; install pyarrow to read and write Parquet files.") from exc
    return pa, pq


def catalog_schemas():
    pa, _ = require_arrow()
    s, i, f, b = pa.string(), pa.int64(), pa.float64(), pa.bool_()
    def schema(required, optional):
        return pa.schema([pa.field(name, typ, nullable=False) for name, typ in required] +
                         [pa.field(name, typ) for name, typ in optional])
    lineage = [("source_dataset", s), ("source_record_id", s), ("source_version", s),
               ("retrieved_at_utc", s), ("field_status", s)]
    pitches = [("play_id", s), ("game_pk", s), ("at_bat_number", i), ("pitch_number", i),
               ("statsapi_at_bat_index", i), ("at_bat_numbering_method", s), ("play_event_index", i),
               ("game_date", s), ("season", s), ("pitcher_mlbam_id", s), ("pitcher_name_source", s),
               ("batter_mlbam_id", s), ("batter_name_source", s), ("p_throws", s), ("stand", s),
               ("pitch_type_raw", s), ("pitch_type_normalized", s), ("balls", i), ("strikes", i),
               ("outs_when_up", i), ("inning", i), ("inning_topbot", s),
               ("on_1b", i), ("on_2b", i), ("on_3b", i),
               ("home_score", i), ("away_score", i), ("bat_score", i), ("fld_score", i),
               ("home_team", s), ("away_team", s), ("fielder_2_mlbam_id", s),
               ("venue_mlb_id", s), ("venue_name_source", s),
               ("pitch_result_source", s), ("zone_source_raw", s), ("source_row_id", s), ("source_split", s),
               ("identity_method", s), ("identity_evidence_json", s), ("context_enrichment_json", s)] + lineage
    assets = [("source_url", s), ("resolved_url", s), ("sha256", s), ("duration_s", f),
              ("width_px", i), ("height_px", i), ("frame_count_declared", i), ("frame_count_decoded", i),
              ("fps_reported", f), ("codec_name", s), ("time_base_num", i), ("time_base_den", i),
              ("rotation_degrees", i), ("pts_valid", b), ("decode_backend", s), ("camera_view", s),
              ("view_confidence", f), ("view_source", s), ("camera_mirror_state", s),
              ("camera_motion_type", s), ("zoom_or_crop_change_flag", b), ("shot_id", s),
              ("source_row_id", s), ("raw_keypoints_path", s), ("raw_file_sha256", s),
              ("raw_detection_path", s), ("raw_detection_sha256", s), ("inference_version", s),
              ("schema_version", s), ("frame_count", i), ("status", s),
              ("identity_method", s), ("identity_evidence_json", s)] + lineage
    labels = [("zone_source_raw", s), ("zone_statcast_raw", s), ("zone_mlb_feed_raw", s),
              ("plate_x_mlb_feed_raw", f), ("plate_z_mlb_feed_raw", f),
              ("sz_top_mlb_feed_raw", f), ("sz_bot_mlb_feed_raw", f),
              ("plate_x_ft", f), ("plate_z_ft", f), ("sz_top_ft", f),
              ("sz_bot_ft", f), ("pitch_result_source", s), ("plate_crossing_reference", s),
              ("zone_definition_version", s), ("zone_field_status", s), ("target_type", s), ("label_source", s), ("label_status", s),
              ("label_join_confidence", f), ("coordinate_status", s), ("coordinate_unit", s),
              ("coordinate_perspective", s), ("zone_vs_xy_consistency", s), ("available_at", s),
              ("description", s), ("type", s), ("events", s), ("statcast_original_json", s),
              ("mlb_feed_original_json", s),
              ("review_reasons", s)] + lineage
    physics_names = ("release_speed_mph", "release_spin_rate_rpm", "spin_axis_deg", "spin_direction_source_deg", "release_pos_x_ft",
                     "release_pos_y_ft", "release_pos_z_ft", "release_extension_ft", "effective_speed_mph",
                     "arm_angle_deg", "vx0_ft_s", "vy0_ft_s", "vz0_ft_s", "ax_ft_s2", "ay_ft_s2", "az_ft_s2",
                     "pfx_x_ft", "pfx_z_ft", "api_break_x_arm_in", "api_break_z_with_gravity_in")
    physics = [(name, f) for name in physics_names] + [(name + "_source_unit", s) for name in physics_names]
    physics += [("available_at", s), ("ball_flight_parameter_reference", s)] + lineage
    venues = [("venue_name_source", s), ("latitude_deg", f), ("longitude_deg", f),
              ("altitude_ft", f), ("timezone", s), ("field_coordinate_frame", s),
              ("field_origin_json", s), ("field_axis_convention", s), ("field_unit", s),
              ("rubber_anchor_json", s), ("home_plate_anchor_json", s), ("mound_anchor_json", s),
              ("camera_calibration_refs_json", s), ("calibration_error", f), ("calibration_quality", s)] + lineage
    return {
        "pitches": schema([("pitch_uid", s)], pitches),
        "video_assets": schema([("video_asset_id", s), ("pitch_uid", s)], assets),
        "labels": schema([("pitch_uid", s)], labels),
        "pitch_physics": schema([("pitch_uid", s)], physics),
        "venues": schema([("venue_mlb_id", s), ("as_of_date", s)], venues),
        "joins": schema([("pitch_uid", s), ("source_dataset", s)], [("join_status", s), ("join_method", s), ("join_confidence", f), ("join_evidence_json", s)] + [item for item in lineage if item[0] != "source_dataset"]),
        "review_queue": schema([("pitch_uid", s), ("review_reason", s)], [("video_asset_id", s), ("evidence_json", s), ("source_record_id", s), ("review_status", s)]),
    }


PRIMARY_KEYS = {"pitches": ("pitch_uid",), "video_assets": ("video_asset_id",),
                "labels": ("pitch_uid",), "pitch_physics": ("pitch_uid",),
                "venues": ("venue_mlb_id", "as_of_date"),
                "joins": ("pitch_uid", "source_dataset"),
                "review_queue": ("pitch_uid", "review_reason", "source_record_id")}


def rows_to_table(name: str, rows: Iterable[Mapping[str, Any]]):
    pa, _ = require_arrow()
    schemas = catalog_schemas()
    if name not in schemas:
        raise ValueError(f"Unknown catalog table: {name}")
    schema = schemas[name]
    selected = [{field.name: (str(row[field.name]) if pa.types.is_string(field.type) and row.get(field.name) is not None else row.get(field.name)) for field in schema} for row in rows]
    for row in selected:
        for field in schema:
            if not field.nullable and row[field.name] is None:
                raise ValueError(f"{name}: required column {field.name} is null")
    try:
        return pa.Table.from_pylist(selected, schema=schema)
    except (TypeError, ValueError, pa.ArrowException) as exc:
        raise ValueError(f"{name}: rows do not conform to catalog schema: {exc}") from exc


def validate_table(name: str, table, *, check_unique: bool = True) -> None:
    schema = catalog_schemas()[name]
    if not table.schema.equals(schema, check_metadata=False):
        raise ValueError(f"{name}: expected schema {schema}, got {table.schema}")
    for field in schema:
        if not field.nullable and table[field.name].null_count:
            raise ValueError(f"{name}: required column {field.name} contains nulls")
    if check_unique:
        keys = PRIMARY_KEYS[name]
        rows = table.select(keys).to_pylist()
        values = [tuple(row[k] for k in keys) for row in rows]
        if len(values) != len(set(values)):
            raise ValueError(f"{name}: duplicate primary key {keys}")
