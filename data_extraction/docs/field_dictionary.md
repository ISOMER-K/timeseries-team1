# MLB Pitch Dataset v2 field dictionary

Canonical schemas are built in `timeseriesdataset/v2/schemas.py`; `configs/schema_version.json` captures the concrete Arrow schema and primary key at ingest time.

| Table | Primary key | Main contents |
|---|---|---|
| `catalog/pitches.parquet` | `pitch_uid` | Stable pitch identity, external IDs, pitcher/batter IDs, handedness, pitch code, count, inning, runner/score/team context, source evidence and optional enrichment reference. |
| `catalog/video_assets.parquet` | `video_asset_id` | One row per video URL/asset, its `pitch_uid`, camera state, media timing, raw NPZ path/hash and inference/schema version when backfilled. |
| `catalog/venues.parquet` | (`venue_mlb_id`, `as_of_date`) | Source-observed venue identity and versioned venue/calibration fields. Unavailable geometry remains null or `unknown`; no park coordinates are inferred. |
| `catalog/labels.parquet` | `pitch_uid` | Statcast raw zone, separately preserved MLB feed zone, plate coordinates and strike-zone bounds, target/reference, join and label status, source pointer. |
| `catalog/pitch_physics.parquet` | `pitch_uid` | Post-release speed, spin, release position, velocity/acceleration and movement with source units and `available_at=post_release`. |
| `catalog/joins.parquet` | `(pitch_uid, source_dataset)` | Join status/method/confidence and evidence for each external source. |
| `qc/review_queue.parquet` | `(pitch_uid, review_reason, source_record_id)` | Unresolved ID collisions, ambiguous joins, invalid zones, and unreadable/incomplete raw artifact checks. |

## Zone encoding

`zone_statcast_raw` is stored as text to support consistent mixed CSV/API schemas, while the original typed source row remains in its immutable source snapshot. Valid values are `1,2,3,4,5,6,7,8,9,11,12,13,14`; these original codes remain distinct and are not converted to class indices. Zone `10`, null, fractional, and out-of-range values remain unmapped and retain their status/review evidence.

`zone_source_raw` comes from Picklebot and is deliberately separate: it is not promoted to `zone_statcast_raw` unless an external verified join supplies the label.
`zone_mlb_feed_raw` and `plate_x_mlb_feed_raw`/`plate_z_mlb_feed_raw`/`sz_*_mlb_feed_raw` retain values reported by MLB StatsAPI. They are not mapped to Statcast columns or coordinate conventions; only Baseball Savant records receive a Statcast plate-crossing reference.

## Availability and unit boundaries

- Pitch context is eligible for `pre_pitch` only when known before that pitch.
- Pose windows in `pre_release`/`at_release` must contain only frames available by that cutoff.
- `plate_x_ft`, `plate_z_ft`, `sz_top_ft`, and `sz_bot_ft` are Statcast location values in feet. `plate_x/z` describe observed plate crossing, not intended target.
- `release_speed_mph`, spin, release coordinates, `vx0..vz0`, `ax..az`, and movement are in `pitch_physics` and excluded from pre-release inputs.
- MLB StatsAPI `breaks.spinDirection` is stored separately as `spin_direction_source_deg`; it is not mislabeled as Statcast `spin_axis_deg`.
- Statcast plate reference is `front_of_plate` through 2025 and `middle_of_plate` beginning in 2026; unknown dates remain `unknown`.
- Pixel coordinates in raw pose arrays, Statcast physical coordinates, and future calibrated park coordinates are different frames. No implicit conversion is provided.

## Evidence and nulls

## Raw extraction manifest

The compatibility CSV raw/manifest.csv carries pitch_uid and video_asset_id from the v2 catalog so each extracted clip can be joined back without matching by name. pose_measurement_status describes whether pose values were produced; qc_decision is an independent pass/review/reject result. qc_config_version, qc_thresholds_json, qc_reasons, hand-aware arm usability/continuity, out-of-bounds measurements, `joint_motion_outlier_count`/`joint_motion_outlier_frames_json`, and `bone_length_anomaly_count`/`bone_length_anomaly_frames_json` make that screening reproducible. QC v2 uses source timestamps and confidence-valid joints; extreme motion and bone geometry changes add review evidence and do not alone reject a sequence. `frame_valid_mask=false` frames and scene cuts are excluded from those temporal measurements. extraction_execution distinguishes fresh inference, checkpoint reuse, recovered artifacts, and failures. `raw_ready` requires a complete extraction and local NPZ. `analysis_ready` additionally requires aligned COCO-17 arrays, usable timestamps/PTS, measured pose, and QC pass or review; unknown release time does not remove the sequence from general time-series analysis. `pre_release_ready` is stricter: it requires a verified Statcast target, QC pass, manually verified release event, and a passed temporal boundary check. Camera or tracking uncertainty is reported separately from a pose measurement failure.

Shot-first detection traces may add `provisional_track_id_by_frame` and `tracking_status_by_frame`. These are optional sidecar fields for backward compatibility. Track IDs are provisional per-shot association labels, not verified player identities; ambiguous matches must use track ID `-1`, have no selected person box, and retain `ambiguous_person_match` for review.

`source_dataset`, `source_record_id`, `source_version`, `retrieved_at_utc`, and `field_status` record provenance when available. `source_missing`, `not_requested`, `invalid`, `join_ambiguous`, `unknown`, and `estimated` have distinct meanings. Empty or unavailable fields remain null instead of becoming zero or a default hand/view.
