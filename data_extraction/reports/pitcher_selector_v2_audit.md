# Pitcher Selector v2 Audit

## Actual code locations

- Extractor entry: `timeseriesdataset/v2/cli.py::_extract` (around line 445) selects targets exclusively from `catalog/pitches.parquet` and `catalog/video_assets.parquet`, then launches `timeseriesdataset/timeseriesdataset.py`.
- RT-DETR inference: `timeseriesdataset/timeseriesdataset.py::process_one_clip` (around line 3239) decodes source frames to EOF and calls `detect_people_batch` for every frame except experimental `shot_first` mode.
- Current pitcher selection: `pitcher_anchor` (around line 1736) hard-filters candidates to `PITCHER_MOUND_ROI_NORMALIZED`, then ranks by detector confidence and ROI proximity. `track_person` (around line 1809) associates a candidate using normalized center distance and box-area ratio. `build_pitcher_segments` and `choose_pitcher_segment` (around lines 1950 and 2038) form/select candidate segments; multiple eligible segments or mound candidates cause a review flag, but the highest-scoring segment is still selected.
- Opt-in selector integration: `PICKLEBOT_PITCHER_SELECTOR_VERSION=v2` invokes `timeseriesdataset/pitcher_selector_v2.py::apply_selector_to_detection_records` after full-frame RT-DETR. It uses shot-local position/temporal scores to choose a provisional crop for ViTPose and forces review. The default remains the existing `legacy` selector. This pre-inference stage does not compare alternate-candidate Pose.
- Scene cuts: `process_one_clip` computes `scene_change_score` and stores the per-frame cut flag. `build_pitcher_segments` closes the current segment and resets its local track continuity at a cut.
- Detection trace: `save_detection_trace` (around line 2229) writes `detection_trace_v2`, including all frame boxes, frame-local person IDs, confidence, PTS, scene cuts, selected boxes, and selected segment. `save_detection_trace_from_raw` deliberately refuses to fabricate a trace from a selected pose segment.
- ViTPose: `process_one_clip` selects one segment and runs `run_vitpose_batch` only on valid selected-person boxes within that segment (around lines 3500–3670). There is no alternate-candidate selective pose pass.
- Raw NPZ writer: `save_validated_raw_sequence` is called with the COCO-17 arrays, source frame indices, source timestamps and PTS, detector boxes, and copied detection trace (around lines 3760–3890). `raw_dataset_support.py::validate_raw_payload` validates the paired schemas.
- QC: `assess_pose_quality` and `pose_qc_manifest_fields` (around lines 2519 and 2562) cover pose validity and hand-aware joints. Existing `analysis_validity.py` produces separate derived masks and preserves source NPZ files.
- Viewer: `pilot_validation.py::render_qc_viewer` builds the synchronized local MP4/pose viewer. `finalize_2d_pilot.py` assembles the viewer payload from catalog, raw poses, and annotations.
- Benchmark: the pilot's `pilot_benchmark_results.csv`, `pilot_benchmark_summary.json`, and `legacy_optimized_parity.json` record previous extraction performance/parity.
- Tests: `timeseriesdataset/tests`, including `test_shot_first.py`, `test_pilot_validation.py`, `test_qc_viewer_behavior.py`, `test_v2_catalog_targets.py`, and `test_v2_contract.py`.

## Current data flow

1. The v2 CLI reads catalog pitches and video assets and makes a deterministic extraction target list.
2. The legacy-compatible extractor decodes source MP4 frames and records genuine packet PTS and time base.
3. RT-DETR detections are generated frame by frame across the full source timeline in optimized/legacy mode.
4. Candidate detection is hard-limited to a fixed mound ROI and ranked locally by confidence/proximity.
5. Simple box continuity forms pitcher-visible segments; scene cuts reset segment linking.
6. A top segment is selected; ambiguity usually changes review status, not the selected person.
7. ViTPose runs on that one selected bbox for segment frames.
8. Raw COCO-17 and the full detection evidence are written as NPZ artifacts with source timing/provenance.
9. Existing QC/viewer layers inspect the resulting artifacts but do not independently rerank all person tracks.

## Planned additive changes

| File | Function or area | Reason | Contract impact |
|---|---|---|---|
| `timeseriesdataset/pitcher_selector_v2.py` | New deterministic track/scoring/QC/artifact builder and opt-in provisional preselector | Compare candidates across a shot using soft position and temporal evidence; carry ambiguity into review | Derived outputs only; opt-in extraction fingerprints record v2 |
| `timeseriesdataset/pilot_validation.py` | Viewer payload and `_QC_VIEWER_HTML` | Show v2 scores, reasons, track and all-person boxes | Display only |
| `timeseriesdataset/finalize_2d_pilot.py` | Viewer payload assembly | Load sidecar by video ID and join on source frame index | Read-only source; derived QC only |
| `timeseriesdataset/tests/test_pitcher_selector_v2*.py` | New offline tests | Verify scoring, cuts, masks, ambiguity, alignment, and source immutability | No raw changes |
| `reports/pitcher_selector_v2_*.{md,csv,json}` | Pilot evidence | Make measured and unavailable metrics explicit | New reports only |

## Do not change

- Raw NPZ schema or content
- Full-video detection trace schema or content
- Catalog primary keys or Parquet outputs
- SHA-256 source/video provenance
- Original MP4 cache
- Default extraction mode or its current model/checkpoint compatibility

## Audit limits

The actual development environment is macOS Python 3.12; it has the saved 20-video optimized pilot artifacts and video cache, but no CUDA device and no human-labeled pitcher-identity ground truth for the 20 videos. Therefore this audit can establish file/hash/timing integrity and produce a conservative offline QC layer, but cannot measure identity accuracy, wrong-person rate reduction, pitch-shot recall, PCK, or CUDA throughput for selector v2. Existing legacy/optimized benchmark values are historical baselines only.
