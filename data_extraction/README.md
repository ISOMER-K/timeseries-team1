# MLB Pitch Dataset v2

[English](README.md) | [한국어](README_KR.md)

Collection, linkage, and validation tools for MLB pitching research. The toolkit preserves original video-pose extraction outputs and connects pitch metadata with Statcast and MLB StatsAPI labels through separate catalogs. Run commands in this guide from `data_extraction/`.

## Data Principles

- Default filters include all pitchers, throwing hands, pitch types, and seasons. Gerrit Cole FF/SI is an explicit legacy preset.
- `zone_statcast_raw` preserves the 13 original codes `1–9, 11–14`. Code `10`, missing values, and out-of-range values are not reassigned to another zone.
- Labels, pre-pitch context, and post-pitch physics are separated by file and availability. `plate_x/z` measures observed plate crossing, not the pitcher's intended target.
- Existing raw NPZs, COCO-17 keypoints, PTS/time-base information, and detection/tracking data are preserved. Legacy backfill reads files and records hashes and links.
- Metadata collection and pilots do not start model training. Video extraction starts only with the `extract` command.

## Getting Started

### Python 3.12 Environment

Install PyArrow catalog I/O and validation dependencies in a project-local Conda environment:

```bash
conda env create --prefix ./ts_env --file environment.yml
conda activate ./ts_env
python --version  # Python 3.12.x
python -c 'import pyarrow; print(pyarrow.__version__)'
```

`ts_env/` is a generated local environment. Platform-specific inference dependencies and RT-DETR/ViTPose checkpoints are separate; creating the environment does not start full inference.

Check help and dry-run configuration from `data_extraction/`:

```bash
python -m timeseriesdataset.v2 --help
python -m timeseriesdataset.v2 metadata --dry-run
python -m timeseriesdataset.v2 pilot --sample-limit 100 --seed 2026 --dry-run
python -m timeseriesdataset.v2 extract --pitcher-ids 543037 --hands R,L --dry-run
```

Parquet I/O requires `pyarrow`. Metadata can come from local Parquet shards or the Hugging Face Picklebot-2M downloader. Offline ingestion example:

```bash
python -m timeseriesdataset.v2 metadata \
  --source /data/picklebot/shard-000.parquet \
  --output /data/mlb_pitch_dataset_v2 \
  --pitcher-ids 543037,605280 \
  --hands R,L --pitch-types FF,SI,SL,CH --seasons 2024,2025
```

Omitted filters select all values. A real 100-record metadata pilot does not use a GPU:

```bash
python -m timeseriesdataset.v2 pilot \
  --source /data/picklebot/shard-000.parquet \
  --output /data/mlb_pitch_dataset_v2_pilot \
  --sample-limit 100 --seed 2026
```

Statcast CSV enrichment is offline and snapshots the source CSV under a hash-based name. MLB feeds default to cache-only access; network requests require `--online`.

```bash
python -m timeseriesdataset.v2 enrich --dataset-root /data/mlb_pitch_dataset_v2 \
  --offline --statcast-csv /data/statcast.csv
python -m timeseriesdataset.v2 enrich --dataset-root /data/mlb_pitch_dataset_v2 --cache-only
python -m timeseriesdataset.v2 enrich --dataset-root /data/mlb_pitch_dataset_v2 --online
python -m timeseriesdataset.v2 validate --dataset-root /data/mlb_pitch_dataset_v2
python -m timeseriesdataset.v2 report --dataset-root /data/mlb_pitch_dataset_v2
```

To connect existing NPZs without repeating inference, supply `pitch_uid` or `play_id`, `video_asset_id` or `video_id`, and `keypoint_file` in the manifest. Missing identities receive reviewable hash/path-based fallback IDs.

```bash
python -m timeseriesdataset.v2 backfill \
  --manifest /data/legacy/manifest.csv --raw-root /data/legacy \
  --dataset-root /data/mlb_pitch_dataset_v2
```

Full video extraction is a separate command. `extract` runs the selected RT-DETR/ViTPose workflow unless `--dry-run` is supplied. `PICKLEBOT_EXTRACTION_MODE=legacy|optimized|shot_first` selects the mode. The default `optimized` and `legacy` retain the full-video detection route. Opt-in `shot_first` performs CPU scene segmentation and representative-frame proposals, runs dense detection on candidate shots, and preserves source-frame/PTS mappings and detector-coverage masks. Pitcher identity and unverified camera views remain review/unknown until reviewed. The original 20-video GPU validation was not executed; preparation and measurement limits are recorded in the [shot-first report](docs/shot_first_extraction_mode_2026-10-31.md).

Set `PICKLEBOT_CLIP_SCENE_FILTER=1` to refine `shot_first` candidates. Catalog selection is followed by low-cost representative-frame person detection, local OpenAI CLIP scene classification on up to five frames per candidate shot, confident studio-shot exclusion, and dense RT-DETR/ViTPose on retained candidates. Missing, mixed, or insufficient evidence remains under review or the existing candidate rules. CLIP classifies scene context, not pitcher identity or a pitching action. `.pt` checkpoints are read locally without automatic downloads. Use an isolated output root to preserve existing raw files.

```bash
mkdir -p /data/mlb_clip_filter_pilot
cp -a /data/mlb_pitch_dataset_v2_pilot/catalog /data/mlb_clip_filter_pilot/
PICKLEBOT_EXTRACTION_MODE=shot_first \
PICKLEBOT_CLIP_SCENE_FILTER=1 \
PICKLEBOT_CLIP_CHECKPOINT="$HOME/.cache/clip/ViT-B-32.pt" \
PICKLEBOT_VIDEO_CACHE_DIR=/data/mlb_pitch_dataset_v2_pilot/video_cache \
PICKLEBOT_KEEP_VIDEO_CACHE=1 PICKLEBOT_REQUIRE_CACHED_VIDEO=1 \
python -m timeseriesdataset.v2 extract \
  --dataset-root /data/mlb_clip_filter_pilot \
  --pitcher-ids 664141,500779,571656 --seed 2026
```

The [CLIP scene-filter pilot](docs/clip_scene_filter_pilot_2026-10-31.md) describes results and limits for three existing sample videos. It is a retrospective check that preserved raw NPZs; generating new raw outputs requires extraction on a CUDA host.

## Dataset Layout

### Recover Game IDs Before Offline Statcast Import

When a catalog pitch lacks `game_pk` but has `play_id`, enrich StatsAPI PBP in cache-only mode or explicitly enable online mode first. Cache-only reads the dataset's stored candidate feeds. Online requests schedules and PBP feeds only for unresolved play IDs with observed game dates. A schedule date alone is not label evidence: restoration requires a unique PBP playId and matching observed player, date, at-bat, and pitch information. Conflicts and multiple candidates enter the review queue.

Import Statcast CSV after ID recovery. With sufficient cached feeds, use this order:

```bash
python -m timeseriesdataset.v2 enrich --dataset-root /data/mlb_pitch_dataset_v2 --cache-only
python -m timeseriesdataset.v2 enrich --dataset-root /data/mlb_pitch_dataset_v2 --offline --statcast-csv /data/statcast.csv
```

Use `--online` for the first command only when additional feed requests are intended. This enrichment does not start video extraction or GPU inference.

```text
dataset/
├── source_snapshots/{picklebot,statcast,mlb_feed}/
├── catalog/{pitches,video_assets,venues,labels,pitch_physics,joins}.parquet
├── catalog_versions/{CURRENT.json,<generation>/}
├── raw/{keypoints,detections}/
├── derived/{events,pose2d,pose3d,ball3d}/
├── qc/review_queue.parquet
├── configs/{schema_version,extraction_config}.json
└── validation_report.json
```

See the [data contract](docs/mlb_pitch_dataset_v2_data_contract.md), [field dictionary](docs/field_dictionary.md), and [extraction overview](docs/dataset_extraction_overview.md). Parallelization, measured baselines, and unmeasured items are in the [extraction validation report](docs/video_extraction_pipeline_optimization_2026-10-31.md). See [migration](docs/migration_v1_to_v2.md) for linking v1 raw files.

`catalog_versions/CURRENT.json` points to the last committed Parquet generation. Metadata/enrichment/backfill validate a new generation before committing it and retain prior generations. Failures restore the previous catalog, and subsequent reads/validation also inspect the recovery journal.

`report` separates schema validity from research readiness. `schema_validity.status` covers structures, keys, and foreign keys. `research_readiness.stages` reports support for `raw_ready`, `analysis_ready`, `zone_analysis_ready`, and `pre_release_ready`. Pose-only observations can support general temporal analysis when measured pose and valid frame sequences exist. Pre-release prediction additionally needs QC pass, confirmed release events, and temporal leakage checks. Legacy `validation_status` describes readiness only (`ready`/`partial`/`not_ready`).

## Interpretation Limits

Picklebot-2M video selection and its Ball/Called Strike composition do not establish a representative MLB sample. Pitch types and seasons can covary; use player/game/season-aware splits and inspect pitch-type–year confounding. Unsupported camera views, mirroring, event frames, and 3D coordinate systems remain `unknown`/`not_run`.

The source guide records plate-location reference as the plate front through 2025 and the plate center from 2026, tracked by `plate_crossing_reference`. See [Baseball Savant CSV documentation](https://baseballsavant.mlb.com/csv-docs) and the [MLB StatsAPI PBP example](https://statsapi.mlb.com/api/v1/game/716390/playByPlay) for original field definitions.

## Development Checks

```bash
./ts_env/bin/python -m compileall -q timeseriesdataset
./ts_env/bin/python -m pytest -q timeseriesdataset/tests
```

The PyArrow end-to-end CLI fixture creates synthetic Picklebot Parquet and Statcast CSV inputs, then runs metadata → StatsAPI enrichment → Statcast enrichment → repeated execution → schema/foreign-key validation → report → `extract --dry-run`.

```bash
./ts_env/bin/python -m pytest -s -q timeseriesdataset/tests/test_v2_pyarrow_cli_integration.py
```

## Earlier FML RQ3 Modeling

The earlier location-modeling pipeline uses a fixed Gerrit Cole FF 2022–2023 `game_pk` split and preserves the 13 Statcast zones. Loader, leakage checks, models, metrics, commands, and RQ2 handoffs are in the [FML RQ3 guide](../fml/analysis/rq3_modeling/fml_initial/modeling/rq3/README.md). Its visualization notebook is preserved alongside that guide.
