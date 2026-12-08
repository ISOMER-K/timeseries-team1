# Dataset extraction and enrichment flow

## Flow

### Identity recovery, video selection, and quality gates

- When catalog pitches lack game_pk but retain play_id, enrichment indexes every cached PBP feed first. Online mode may query candidate schedules only for dates already observed in the catalog, fetch those games' PBP feeds, and then require a unique playId candidate plus identity cross-checks. The requested schedule date is never copied into a pitch as observed evidence. Missing feeds, collisions, and conflicts remain unmatched/review items.
- Video extraction selects pitch rows and all their video assets exclusively from the two catalog Parquet tables. The same pitcher/name/hand/pitch/season filters, sample seed, and pitch-level sample cap are applied once; the legacy RT-DETR/ViTPose runner receives a temporary catalog target manifest and does not reread Picklebot. Catalog camera labels are retained.
- Each raw manifest row keeps catalog pitch_uid/video_asset_id. Pose values can be measured while QC remains review/reject. The versioned QC decision checks nonzero confidence, throwing-hand shoulder/elbow/wrist triplets, usable and contiguous frame ratios, scene cuts, camera/tracking uncertainty, and out-of-frame joints when the source resolution is known.
- The report keeps exact Statcast matches separate from other joins and emits all 13 zone bins, plate-coordinate coverage, pitcher/hand/pitch/year counts, extraction/checkpoint/raw-file counts, QC and review reasons, duplicate identities, and release-time uncertainty. It reports schema validity separately from `raw_ready`, `analysis_ready`, `zone_analysis_ready`, and `pre_release_ready`. A complete pose NPZ with aligned COCO-17 arrays and valid timestamps can remain available for general time-series analysis when release time is unknown; it is not counted as pre-release-ready.

1. **Picklebot metadata snapshot.** `metadata` reads every source column in Arrow record batches, writes source Parquet shards, records a row lineage table, and applies optional filters only to the analysis catalog. IDs are pitch-level; video assets are separate so one pitch can point to multiple videos.
2. **Catalog creation.** `catalog/pitches.parquet` holds identifiers and pitch context; `catalog/video_assets.parquet` holds source URL and media/camera metadata. Labels and post-release physics start as explicit `not_requested` records. `configs/` records the selected filters and schemas.
3. **Label enrichment.** `enrich --offline --statcast-csv ...` reads a saved Statcast CSV; `--cache-only` reads cached MLB game feeds; `--online` explicitly fetches missing feeds. Joins require game/play IDs or game plus at-bat, pitcher ID, and pitch number. Multiple candidates or ID conflicts do not emit labels.
4. **Raw video extraction.** `extract` passes general filters to the existing RT-DETR → pitcher selection → ViTPose/COCO-17 entry point. Dry-run prints configuration without model load or network work. Explicit extraction remains an expensive operation and was not run as part of implementation validation.
5. **Legacy backfill and validation.** `backfill` validates existing keypoint NPZ, PTS/time_base, COCO-17 shapes, file hashes, and optional detection trace without rewriting them. `validate` checks table schemas, primary keys, and pitch foreign keys. `report` creates `validation_report.json` with all 13 zone bins, missing/invalid counts, QC decision ratios/reasons, unknown camera/tracking counts, and the four research-readiness stages.

Future motion artifacts use the path/provenance builder in `timeseriesdataset/v2/derived.py`. It keeps `events`, `pose2d`, `pose3d`, and `ball3d` versioned and requires the coordinate frame/unit, temporal reference, source artifacts, method, and uncertainty to be explicit. The implementation records `not_run`/`unknown` until a validated estimator is added; it does not claim a 3D inference.

The compatibility manifest retains the historical `throwing_arm_missing_ratio` field unchanged; it measures COCO right-wrist index 10 and is not left/right aware. Use the added hand-aware `throwing_arm_joint_triplet_valid_ratio` (shoulder+elbow+wrist) and explicit left/right arm/leg ratios for v2 QC.

## Important files and keys

- `pitch_uid`: internal stable pitch ID, derived from verified game/play IDs when present, otherwise from documented source evidence.
- `video_asset_id`: unique video ID; two URLs for the same pitch remain two assets.
- `zone_source_raw`: Picklebot source value; not assumed to be a verified Statcast zone.
- `zone_statcast_raw`: verified Statcast label; codes `1..9,11..14` remain distinct. A StatsAPI-provided zone stays separately in `zone_mlb_feed_raw` and is not treated as Statcast ground truth.
- Statcast zone codes remain in their original form; invalid source values are not remapped.
- `pitch_physics`: post-release speeds, spin, release position, and motion parameters, separate from labels and default model features.
- `raw/keypoints/*.npz`: existing raw sequence, source frame indices, PTS and time base. Raw COCO-17 left/right indices do not change with throwing hand.

## Status and evidence

Every Parquet table carries source lineage columns when known. Unmatched joins remain `unmatched`; many-to-one or contradictory matches are `join_ambiguous` and produce a review item. Source missing, invalid, unknown, not requested, and failed are not conflated. Camera classification and motion events remain unknown/not run unless independently supported.

`source_snapshots/picklebot/row_lineage.parquet` maps source rows to selected pitch/video IDs. `snapshot_manifest.json` records input shard, schema, row count, and dataset revision. Statcast CSV is stored under a SHA-256-derived path; StatsAPI JSON feeds are cached by game ID.

Each successful metadata, enrichment, or backfill update also creates `catalog_versions/<generation>/` and atomically advances `catalog_versions/CURRENT.json`. Unchanged Parquets are hard-linked when supported. A transaction journal protects the compatibility paths under `catalog/` and `qc/`; a failed replacement restores the previous generation, and the next v2 catalog API read repairs an interrupted transaction from the active pointer.

## Leakage and sampling

The `pre_pitch`, `pre_release`, and `at_release` feature views are explicit allowlists. Zone, plate-crossing coordinates, speed/spin/trajectory, pitch result, and post-play outcomes cannot be included. Picklebot-2M's pitch-result and video selection are not representative; compare grouped pitcher/game/season splits and track pitch-type/year imbalance.

See [the data contract](mlb_pitch_dataset_v2_data_contract.md) for complete field semantics and model-time boundaries.
