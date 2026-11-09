# RQ2 closeout and RQ3 handoff

> Jihye → Changmin · 2026-11-09 · RQ2 results and late-window QC complete. [팀원용 요약](HANDOFF.md)

## Status and first task

RQ2 used only the fixed training games. PKH to detected FS is the tested primary window. Its small same-zone pairwise tempo association survived several sensitivity checks. The geometric summaries gave no clear association in the tested comparisons. Use detected FS as the common retrospective cutoff for this RQ3 comparison. Exclude every post-FS feature and the FS-to-BR* duration. Left knee through FS remains an input candidate. The late-window exclusion reflects limited frame support and sensitivity to event boundaries. RQ3 model performance is open.

Begin with an FS-anchored retrospective pilot within the 43 training games. Check feature lineage, usable-frame coverage, label mapping, and the same evaluation pitches before fitting a frequency prior, context-only and regularized logistic baselines, and one small sequence model. Keep 13-zone as primary, recorded inside/outside as secondary. Choose inputs and models before the locked test evaluation. Verify game independence and input availability at detected FS separately.

## Data and evaluation boundary

- Cole, right-handed, four-seam fastballs, 2022–2023. Fixed split approved 2026-11-08. Train 43 games/1,040 pitches, validation 10/249, test 13/333. Game and pitch IDs were disjoint across splits. RQ2 used train labels only. Train counts vary by feature and question, with the 960-pitch, 43-game cohort as a reference, not an RQ3 eligibility rule.
- The branch includes `data/splits/Gerrit_Cole_FF_split_v1/train_manifest_v1.csv`. Use the team's `Gerrit_Cole_FF_split_v1.zip` for the fixed split decision, game list and remaining manifests at the same directory. Identify games via `game_pk` and join a pitch using `pitch_uid`/`video_id` with game ID agreement.
- Source labels use Savant raw 1–9 and 11–14, mapped once to `zone_id` 0–8 and 9–12. Recorded inside/outside uses those ranges. `Ball` and `Called Strike` are separate umpire-call outcomes from the supplied sample. Raw zones and outcome labels stay on the target side of the join. Use only pre-pitch context. Count availability differs across the position groups and camera view is unknown in the current cohort.
- Restore the team's non-affine Cole delivery at `data/preprocessed/GerritCole_v2_no_affine/`. The run is `data/runs/gerrit_cole_v2/` inside that delivery. Team agreement used a fixed preparation torso scale and no camera affine correction. Source FPS is approximately 60 in the 960-pitch cohort and the analysis samples are at 29.97 FPS.

## Evidence and inputs

| Item | Verified result and files |
| --- | --- |
| RQ1 consistency | Training-only DBA, 9 features, 960 pitches/43 games for the main profiles. Equal-game mean/SD and within/between-game components are in [mean profiles](../GerritCole_RQ1_results_20261109/figures/rq1_dba_mean_sd.png), [phase variation](../GerritCole_RQ1_results_20261109/tables/phase_variation.csv) and [method sensitivity](../GerritCole_RQ1_results_20261109/tables/matched_method_sensitivity.csv). Right elbow RMS SD was 9.32° for PKH→FS and 27.29° for FS→BR* on the DBA reference. Treat the late result as observational. The late detected-event and DBA-mapped durations differ substantially. [Duration comparison](../GerritCole_RQ1_results_20261109/timing_comparison/tables/duration_pair_summary.csv) |
| Same-zone pair comparisons | PKH→FS, game-equal different-zone minus same-zone pair distance. Left knee n=959, +0.096°, p=0.1315. Right elbow n=960, −0.121°, Holm p=0.6642. Wrist–pelvis distance n=960, −0.000028 torso lengths, Holm p=0.9663. Original-duration difference +5.52ms (95% CI 1.96 to 9.10ms, Holm p=0.0261 for three outcomes including tempo). [Knee](../GerritCole_RQ2_pilot_20261109/tables/summary.csv) · [Other outcomes and sample](../GerritCole_RQ2_followup_20261109/README.md) |
| Timing robustness | One-game-at-a-time omission +4.87 to +6.06ms. Pair-count-weighted +3.52ms. Stricter event QC +5.26ms on 841 pitches. On 930 matched pitches, independent ±1-row perturbations gave median +4.15ms (unshifted +5.92ms). 28 of 43 games had positive effects. Exact count matching had limited support. [Robustness](tables/timing_sensitivity.csv) · [Context](../GerritCole_RQ2_context_20261109/README.md) |
| Location inside/outside | 350/610 pitches, 43 games. Game-equal inside minus outside: duration −0.36ms, elbow +0.04°, knee −0.76°, wrist–pelvis −0.0006 torso lengths. All individual CIs cross zero. All four Holm p-values are 1.000. Signed geometric changes use median of last three original pre-FS rows minus median of the first three at PKH. [Results, CIs and sensitivity](tables/location_summary.csv) |
| Direction and umpire-call comparisons | Inside nine-zone elbow/vertical +0.14° per row (321/41), wrist x/horizontal −0.0042 torso lengths per column (324/42), with CIs crossing zero and Holm p=1.0000 and 0.6808. Thirteen-zone elbow omnibus partial R² 0.00593, p=0.9654 (960/43). Called strike/ball n=959 (374/585), angle RMS and tempo differences had no clear support. [Directional and concentration results](../GerritCole_RQ2_secondary_20261109/README.md) · [Omnibus](../GerritCole_RQ2_elbow_zone_20261109/README.md) · [Calls](../GerritCole_RQ2_ball_strike_20261109/README.md) |
| FS and late-window quality | FS display-neighbor points represented different real intervals before and after FS. Reconstructed original, event and DBA values agree with their stored mappings. The late QC applied to 960/43 did not use location labels in its statistics. See [late decision](README.md#후기-구간-사용-판단), [pitch-level QC](tables/late_phase_pitch_qc.csv), [support](tables/late_phase_support.csv) and [paired shifts](tables/late_phase_sensitivity.csv). |

- [Per-pitch signed deviation and timing table](../GerritCole_RQ1_results_20261109/timing_comparison/tables/rq2_motion_timing_handoff.csv) includes `video_id`, `pitch_uid`, `game_pk`, signed deviations, original duration `duration_ms__pkh_to_fs` and event methods. [Sample and context QC](tables/sample_audit.csv) adds membership, location, event quality and timestamp metadata. These are references for selecting candidates from train results.
- RQ1 `rq1_arrays.npz` keys `DBA_X`, `Event_X`, `DBA_nosmooth_X`, `phase_axis`, `valid_mask`, `interpolation_involved` and `source_time` describe the stored RQ1 comparisons. Those full-motion alignments and deviations are unsuitable as ready-made pre-release features. Use the delivered original-time `features/features_ts_nosmooth.npz` and `pose.npz` to construct cutoff-specific inputs.
- In the run, `pose.npz` contains normalized keypoints in `A`, masks `valid`, `interpolated`, `frame_keep`, `kp_conf`, and timing `timestamps_sec`/`frame_indices`. Slice the packed frame dimension via `video_id` and cumulative `length`. The unsmoothed feature NPZ shares `video_id` and `length`, with `X` and `feature_names`. Use `s4_events.csv` for retrospective event locations and the feature registry under `features/feature_dictionary.csv` for joint and time dependencies. Labels/context are at `data/labels/labels_context.csv` relative to the delivery root.

## RQ3 input and leakage contract

| Comparison | Question |
| --- | --- |
| S / U / T / Q | Static single frame, unordered multi-frame summaries, explicit temporal summaries, ordered sequence. Compare with frequency prior and pre-pitch context-only, then context plus pose. |
| E1 → E2 | Cutoff-specific DTW-aligned geometry with and without permissible original-time duration or prefix time-map features. |
| E1 → E3 | Same geometric features with DTW alignment versus on their original physical time axis. |
| E3 → E4 | Original-time geometry versus original-time normalized keypoints. E4 adds coordinate information, so any gain has multiple plausible sources. |

Match observation start, the detected-FS cutoff, evaluation pitches, split, masks where feasible, and model family/budget for sequence comparisons. Use elapsed seconds or delta-t and separate valid, interpolated and padding masks. Check coverage and whether QC or padding patterns alone predict labels. Fit scaling, imputation and references inside each training fold. Recompute DTW on the observed prefix against a training-fold reference. A full-motion path truncated at FS and an all-data template both violate the intended isolation. Centered smoothing and central-difference speeds can use later frames. Select an unsmoothed stream or recompute transforms within the prefix. FS/BR* annotations were detected from the full clip, so the starting pilot is retrospective. In particular the FS detector uses BR* information, and FS→BR* duration would also require a future event at an FS cutoff. Evaluate input and model choice within training/validation and use the fixed test games for final evaluation after selection.

Use macro-F1 for 13-zone, with per-zone support/recall, log loss, confusion matrix and game-level uncertainty. A paired comparison uses the same evaluation pitches. Compare a small regularized tabular baseline and a compact GRU/LSTM or TCN first. Extend the model only when training-game results consistently support it. These recommendations are candidate settings rather than verified RQ3 outcomes.

## Reproduction

The late QC and location analysis use Python/NumPy, with Matplotlib for the location figures. From the repository root, restore the shared delivery and split manifests, then run into new output folders.

```powershell
python -B analysis/GerritCole_RQ2_location_followup_20261109/audit_rq2_late_phase.py --project-dir . --output-dir analysis/rq2_late_phase_rerun
python -B analysis/GerritCole_RQ2_location_followup_20261109/analyze_rq2_location_followup.py --project-dir . --output-dir analysis/rq2_location_followup_rerun
```

The late audit compares detected boundaries with four legal single-event one-row shifts on the same pitches. See [QC method and units](README.md#후기-구간-사용-판단). It establishes sensitivity under the stated conditions. Independent video adjudication of actual release, a late-zone association test, and RQ3 model performance remain outside the evidence generated here.
