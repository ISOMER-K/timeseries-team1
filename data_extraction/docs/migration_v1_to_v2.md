# v1 raw artifacts to v2 catalog migration

The v2 catalog is additive. Existing v1/v2 NPZ and detector traces are not rewritten and are not required to be re-inferred.

## Manifest format

Prepare a UTF-8 CSV with these columns when available:

| Column | Meaning |
|---|---|
| `pitch_uid` or `play_id` | Existing pitch identity. If absent, a `pitch-legacy-...` ID is derived from raw file hash or manifest path and marked as fallback evidence. |
| `video_asset_id` or `video_id` | Existing per-video identity. If absent, a `video-legacy-...` ID is derived from raw file hash/path. |
| `keypoint_file` | Relative to `--raw-root` or absolute path to raw COCO-17 NPZ. |
| `detection_file` | Optional relative/absolute full-video detection trace. |
| `camera_view` | Optional reviewed view; absent remains `unknown`. |

Run:

```bash
python -m timeseriesdataset.v2 backfill \
  --manifest /data/legacy/manifest.csv \
  --raw-root /data/legacy \
  --dataset-root /data/mlb_pitch_dataset_v2
```

The command checks keypoint and score shapes, frame-aligned PTS, positive time_base, timestamp consistency, and raw/detection SHA-256. It records a linked asset when checks pass; failures go to `qc/review_queue.parquet`. No raw array is changed. Existing catalog assets and review records are merged by ID.

When `catalog/pitches.parquet` already exists, backfill resolves extraction-manifest rows using the observed `game_pk + play_id` or `game_pk + at_bat_number + pitch_number + pitcher_mlbam_id` keys, and matches a known video URL to its existing `video_asset_id`. Missing or ambiguous catalog matches are reported and are not written as broken foreign keys. The extractor manifest now carries these observed identity columns for future backfills.

## Labels and compatibility

Picklebot zone values remain `zone_source_raw`. Only an unambiguous Statcast/MLB external ID join can populate `zone_statcast_raw`. The v2 schema keeps inference checkpoint IDs, model output array ordering, PTS/time_base, COCO-17 ordering, and per-video raw file references. Existing derived or smoothed files must be stored separately under versioned `derived/` paths.

Fallback IDs based on a raw file cannot establish that two different videos belong to the same pitch. They are intentionally kept separate until verified IDs are available.
