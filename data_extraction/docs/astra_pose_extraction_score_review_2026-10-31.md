# Astra pose extraction score review

Date: 2026-10-31

## What the original 60/100 meant

The original rating was a subjective engineering judgment, not a published benchmark or a weighted scorecard. Its four stated deductions were:

1. **Pitcher identity:** the Farmer clip produced a high-confidence pose for a studio commentator.
2. **Shot boundaries and synchronization:** the selected interval crossed a camera cut, and the Viewer showed pose on the wrong video frame in reported examples.
3. **CLIP evidence:** CLIP had classified sampled frames, but the post-filter extraction output had not been rerun and checked.
4. **Accuracy evidence:** no rates were available for wrong-person selection, keypoint localization errors, or missed pitch segments against reviewed video.

The positive points were deterministic catalog selection, video caching, preservation of raw coordinates/confidence/FPS/PTS, and automated tests.

## Reassessment after the current code changes

**Astra's same-basis reassessment: 70/100.** This is still a subjective engineering judgment. The original response did not define numerical weights, so no exact arithmetic decomposition exists.

| Original issue | Evidence now | Status |
|---|---|---|
| Wrong person treated as pitcher | CLIP separates Farmer's studio samples from field samples, and unverified pitcher identity remains review-required. No final post-filter extraction has been inspected. | Open |
| Cut and playback synchronization | Brubaker and Quintana raw frame/PTS sequences align to the source trace. The generated Viewer now hides pose while a seek is pending and uses the presented frame time. | Improved; real-browser playback remains unverified |
| CLIP effect | The new shot-first path runs CLIP after sparse person-candidate screening, but CLIP is opt-in and the default extraction mode is still `optimized`. No new GPU extraction confirms its effect on final pose output. | Open |
| Accuracy against reviewed truth | All 20 pilot annotations are still `unreviewed`; all 20 have `camera_view=unknown`; there are no manually labeled COCO-17 landmarks. | Open |

The Viewer also had two newly reproduced correctness defects: it called an undefined `showMetrics()` during startup, and a slider seek could draw the old decoded video frame with pose from the target timestamp. The annotation form could also retain the prior clip's positive selections. These are fixed and covered by executable JavaScript tests.

The existing 20-clip Viewer HTML was regenerated from its own embedded payload; an exact JSON comparison confirmed all pose arrays, timestamps, clip IDs and annotations were preserved.

The separate `pilot_qc_scorecard.json` and its 14.991/100 result belong to a later, custom evidence-readiness rubric. That number is **not** Astra's original 60/100 scale and must not be used as its substitute.

## Verification performed

- `./ts_env/bin/python -m pytest -q timeseriesdataset/tests`: **138 passed, 1 skipped**.
- `./ts_env/bin/python -m compileall -q timeseriesdataset`: passed.
- The refreshed Viewer payload preserved all 20 clip records exactly.
- The skipped test requires PyAV (`av`), which is not installed in this environment.
- The local Python 3.12 environment has torch and CLIP, but no CUDA or MPS device.
- `tailscale status` failed with `Failed to load preferences`, so no remote GPU run was available from this session.
- The workspace is not a Git repository, so ordinary `git diff --check` could not run. A trailing-whitespace scan of changed Python files found none.

## What is required before a 90+ rating is supportable

1. Run the configured `shot_first` + CLIP extraction into a fresh output root on the three known cases (Farmer, Brubaker, Quintana); inspect the resulting raw arrays in the fixed Viewer and verify segment/PTS correspondence.
2. Review all 20 existing clips for pitcher identity, continuous tracking, shot boundaries, full pitch coverage, and left/right joint mapping. Do not count `unknown` or `unreviewed` as correct.
3. Add manual COCO-17 reference landmarks on representative pre-release, release, and follow-through frames, then report localization error and wrong-person/missed-segment counts.
4. Freeze the extraction configuration and verify it on new clips after correcting any failures.

Until those observations exist, claiming 90+ would overstate what the current code and tests establish. The code now prevents several known review/synchronization errors, but automated tests alone cannot prove that a pose belongs to the real pitcher or that its landmarks match the video.
