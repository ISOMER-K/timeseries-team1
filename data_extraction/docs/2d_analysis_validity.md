# 2D Pose Analysis Validity Layer

This layer turns existing COCO-17 Raw Pose and RT-DETR detection traces into a separate, reviewable analysis view. It does not re-run inference or edit source NPZ files.

## What the masks mean

- `candidate_frame_mask`: frames remaining after explicit exclusions; if a reviewer has listed accepted intervals, it is restricted to those intervals. Candidate means “available for review,” not approved for research.
- `joint_valid_mask[T,17]`: finite coordinates, finite positive confidence at or above the configured threshold, in-frame XY, a true Raw Pose validity bit, and no detector miss.
- `analysis_frame_mask`: frames inside reviewer-accepted source-frame intervals, and only when `scene_verified`, `pitcher_verified`, and `motion_segment_verified` are all `pass`.
- `analysis_joint_mask[T,17]`: intersection of the confirmed frame mask and joint validity.
- `pre_release_frame_mask`: confirmed frames strictly before the manually verified release frame. The release frame itself is excluded.
- `imputed_mask`: all false. This version does not interpolate gaps or smooth coordinates.

Intervals use **inclusive source frame indices**, never array offsets. Candidate and accepted segments are split at source-frame discontinuities, scene-cut flags, and timestamp gaps larger than `1.5 ×` the median observed frame interval. PTS and timestamps remain the original values; downstream velocity must use those timestamps.

Every per-video annotation is pinned to exact SHA-256 hashes of the Raw Pose and detection NPZ. If either input changes, the annotation is rejected rather than silently reused. Missing statuses default to `review`; confidence, camera context, and metadata cannot automatically promote a clip to `pass`.

## Create and build the pilot view

From the repository root, using the Python 3.12 `ts_env`:

```bash
./ts_env/bin/python -m timeseriesdataset.analysis_validity init \
  --pilot-root timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031 \
  --run-dir timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031/benchmarks/verified/optimized_1 \
  --output timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031/analysis_validity_v1/annotations.json

./ts_env/bin/python -m timeseriesdataset.analysis_validity build \
  --run-dir timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031/benchmarks/verified/optimized_1 \
  --annotations timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031/analysis_validity_v1/annotations.json \
  --output-dir timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031/analysis_validity_v1/output
```

`init` validates exact video IDs and Raw↔trace correspondence, then creates a review template. It refuses to overwrite an existing annotation file unless `--overwrite` is explicit. `build` writes per-video NPZ sidecars under `output/poses/`, per-video JSON evidence under `output/videos/`, and an aggregate `output/report.json`.

To approve an interval after human inspection, edit that video entry in `annotations.json`:

```json
{
  "scene_verified": "pass",
  "pitcher_verified": "pass",
  "motion_segment_verified": "pass",
  "accepted_intervals": [
    {
      "start_frame": 250,
      "end_frame": 318,
      "reviewer": "reviewer name",
      "reason": "pitcher and complete pitching-motion interval checked in the QC viewer"
    }
  ]
}
```

The interval must be within the source video, and the three verification fields must be explicitly `pass` before confirmed analysis masks are non-empty. Set `handedness_verified` and `camera_view_verified` to `pass` only after checking them when preparing cross-clip comparisons. A release event is accepted only if its source frame, PTS, and timestamp match the Raw Pose row exactly; use `release_verified=pass` only after visual review. Allowed states are `pass`, `review`, `fail`, and `not_applicable`.

## Current 20-video pilot result

The derived view was built from all 20 `optimized_1` Raw Pose and detection pairs. The input NPZ files passed the existing structural and pair validators.

- **6,384** Raw Pose frames were read; the Raw NPZ and detection traces remain unchanged.
- **5,685** frames remain as candidates after confirmed exclusions.
- **144** Farmer studio frames (source frames 25–168) are explicitly excluded. The remaining 216 frames are still review-only; that exclusion does not establish pitcher identity or pitch-motion bounds.
- The user confirmed that the Santiago (`video-d32300853b3c1212fe0921d48ebbdc27f771ef8f329f6f922b84e28931cc98e1`) pose follows the batter. Its entire 555-frame selected interval is marked `pitcher_verified=fail` and excluded.
- The separate joint mask detects **203** high-confidence out-of-bounds joint samples in that Santiago clip. Coordinates remain unchanged in Raw Pose and are invalid in the analysis mask.
- Current statuses: **0 pass, 19 review, 1 fail**; confirmed `analysis_frame_mask` contains **0** frames because no positive pitcher-and-motion interval has yet been manually accepted.

That zero is intentional: it records the present review state rather than guessing which field frames show the pitcher completing a pitch. The candidate arrays are available for inspection, but should not be described as confirmed pitcher-analysis data.

## Robust temporal QC v1

`robust_qc_v1` is a separate, additive derived output. It reuses the same immutable Raw Pose, detection trace, and human annotations; it does not overwrite `analysis_validity_v1` or the raw files.

Build it with:

```bash
./ts_env/bin/python -m timeseriesdataset.analysis_validity build \
  --run-dir timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031/benchmarks/verified/optimized_1 \
  --annotations timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031/analysis_validity_v1/annotations.json \
  --output-dir timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031/robust_qc_v1 \
  --schema-version robust_qc_v1
```

The mask-only detectors use actual timestamp deltas and a rolling median bbox height for body-scale normalization. Defaults are a 0.20 s centered Hampel window, robust-z review at 4, strong motion outlier at 6, limb outlier at 6, and an operational strong-score tier at 0.50. The score tiers are not probabilities or calibrated confidence. Bbox continuity flags a track break only when center displacement exceeds 0.5 bbox heights and either IoU is below 0.10 or bbox height changes by more than 2×.

- Single-signal motion and limb findings remain review flags. `robust_joint_mask` excludes a joint only when strong motion and limb-length anomalies corroborate each other.
- Bbox breaks split temporal segments and request review; they do not prove that the person ID changed.
- Short gaps are not interpolated; no smoothing is applied. `imputed_mask` remains false, and source coordinates and raw scores are unchanged.
- The sidecar keeps normalized velocity/acceleration, robust-z evidence, weak/strong operational confidence tiers, joint and limb anomaly masks, track breaks, segment breaks, and source hashes.
- A robust mask cannot prove that a smoothly tracked person is the pitcher. Scene semantics, left/right mapping validation, and positive human pitcher/motion review remain outstanding.

On the 20-video pilot this version found **5,761** review-level joint motion signals, **2,709** strong motion outlier signals, **537** limb review signals, **246** strong limb signals, and **53** motion+limb corroborated joint outliers. It detected **2** bbox discontinuities, both in Matz's clip. All 20 clips have at least one temporal review flag, so robust QC status is **20 review, 0 pass**. These are detector counts for inspection, not measured precision/recall and not a ground-truth error rate. Confirmed analysis frames remain **0** until a human accepts pitcher identity and motion intervals.

## Verification run

Using the project-local Python 3.12 `ts_env`:

- `python -m compileall -q timeseriesdataset`: passed.
- `python -m pytest -q -rs`: **148 passed, 1 skipped**. The skip is `timeseriesdataset/tests/test_synthetic_video_shot_detection.py` because the optional PyAV package (`av`) is not installed in this environment.
- The focused validity suite covers synthetic wrist spikes, 30/60 fps timestamp normalization, bbox breaks, operational confidence tiers, and missing boxes.
- The original analysis-validity pilot integrity check passed **160/160 assertions**. The new robust output passed **340/340 assertions** across all 20 videos: source hashes and frame/PTS/timestamp alignment, output shapes, unchanged source hashes, and all-false imputation masks.
- The 20-video pilot integrity check passed **160/160 assertions**: source Raw Pose and detection hashes match the report, sidecar frame indices/PTS/timestamps exactly match source arrays, no interpolation was introduced, and mask shapes align.
- The pilot report contains **6,384** source frames, **5,685** review candidates, **699** explicit exclusions, and **0** confirmed analysis frames.

## Output and interpretation limits

Each sidecar NPZ contains original aligned `frame_indices`, `pts`, and `timestamps_sec`, candidate and confirmed frame/joint masks, masked candidate/analysis XY, segment IDs, cut/gap flags, a false `imputed_mask`, input hashes, and thresholds. JSON records carry interval decisions, status reasons, provenance hashes, derived quality summaries, and per-video readiness.

`within_clip_status=pass` means the scene, pitcher, and motion interval were reviewed and at least one valid joint remains. It does not certify absolute anatomical accuracy. `comparison_status` additionally requires reviewed handedness and camera view, but repeated samples and group-level statistical controls are still needed before drawing pitcher-level conclusions. `release_aligned_status` requires a verified release event and is independent of the Viewer’s display synchronization.
