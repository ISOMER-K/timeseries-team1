# Pitcher Selector v2 Offline QC Layer

`timeseriesdataset.pitcher_selector_v2` builds a separate selector/QC layer from a previously verified full-video detector trace and its paired Raw COCO-17 NPZ. It does not run a detector or pose model and never updates the source files. It links detections only within scene-cut-delimited shots, applies soft mound-position and temporal-track scores, and uses pose consistency only where a current Raw Pose bbox can be matched to a detector box and exact PTS. Missing alternate-person Pose evidence leaves a shot in `REVIEW`.

Run it against a verified extraction run with Python 3.12:

```bash
./ts_env/bin/python -m timeseriesdataset.pitcher_selector_v2 \
  --run-dir timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031/benchmarks/verified/optimized_1 \
  --output-root timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031 \
  --pilot-root timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031
```

For a fresh isolated extraction on a CUDA host, an opt-in detector-only preselector is available. It uses the same soft position/temporal track scoring, picks a provisional crop per shot for ViTPose, and marks the extraction `needs_review` because candidate Pose comparison and identity confirmation remain outstanding. Keep this output root separate from existing raw artifacts:

```bash
PICKLEBOT_PITCHER_SELECTOR_VERSION=v2 \
PICKLEBOT_EXTRACTION_MODE=optimized \
PICKLEBOT_REQUIRE_CACHED_VIDEO=1 \
PICKLEBOT_KEEP_VIDEO_CACHE=1 \
PICKLEBOT_VIDEO_CACHE_DIR=<verified-video-cache> \
PICKLEBOT_FORCE_REPROCESS=1 \
TIMESERIESDATASET_OUTPUT_ROOT=<new-independent-run-root> \
python -m timeseriesdataset.v2 extract \
  --dataset-root <new-independent-run-root> --sample-limit 20 --seed 2026
```

Copy the pilot's `catalog/pitches.parquet` and `catalog/video_assets.parquet` into the new root before running this command. Use the remote project's Python 3.11/CUDA environment and pinned model cache. Do not set `PICKLEBOT_PITCHER_SELECTOR_VERSION=v2` on a run that reuses an old Raw NPZ directory.

It writes only additive outputs:

- `qc/pitcher_selector_v2/<video_id>.npz` and `.json`
- `derived/pose2d/pitcher_selector_v2/<video_id>.npz`
- `reports/pitcher_selector_v2_audit.md`, validation and benchmark reports, regression/metrics CSVs, failures/config/environment JSON

`frame_qc_status` uses `0=DROP`, `1=REVIEW`, `2=KEEP`; `joint_valid_mask[T,17]` is aligned to the Raw Pose frame order and uses finite in-bounds coordinates plus the configured confidence threshold. `pitcher_track_id=-1` means unknown. The derived NPZ copies the raw coordinates, scores, frame indices, PTS and timestamps exactly and includes SHA-256 hashes of both source NPZs.

The initial weight and threshold values are provisional configuration, not calibrated probabilities. This implementation does not claim selection accuracy without human identity labels, and it does not run selective ViTPose on alternate candidates. Until the four regression videos and a separate held-out subset are visually adjudicated, keep all unresolved outputs in review and do not start large-scale extraction.
