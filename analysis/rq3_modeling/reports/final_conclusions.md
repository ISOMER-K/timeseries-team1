# RQ3 conclusions (E0–E6 Validation complete; original E7 attempt failed; recovery separately gated)

E0 verified the user-confirmed fixed split, source joins and cutoff reconstruction. Candidate source hashes and split manifests match the approved decision. Original v1 raw-keypoint bytes were absent for bytewise comparison; no alternate re-extraction was used.

E1 completed all 16 B0–B3 fits and produced Train/Validation metrics. E2 `PASSED` completed 100/100 T01–T14 fits on the 1,223-pitch common FS-prefix cohort.

E3 `PASSED_WITH_AMENDMENT` has a completed fixed-config replay on the same 1,012 Train pitches from 43 games and 211 Validation pitches from 10 disjoint games. A deterministic Train-only medoid initialized two prefix DBA iterations; per-channel geometry scaling, D+ elapsed-time/duration scaling, and classifier preprocessing used Train only. The template and full 1,012×211 pairwise distance matrices were computed without Test targets. D and D+ share the geometry-only template path; D contains geometry and D+ adds source elapsed time and duration. 40/40 fixed model-target-representation fits completed; Q03 uses a bounded fixed shapelet transform and probability-capable RandomForest, Q04 uses fixed RidgeClassifier without internal CV and has log loss unavailable, and Q09/Q10 use fixed PyTorch models without internal validation splits. Q11 was implemented and fit on K_time under E5 with the validated skeleton mapping.

E3 Validation comparisons are descriptive only. See `e3_metrics.csv`, `e3_paired_comparisons.csv`, `e3_summary.json`, executed Notebook 04, and the ignored `outputs/` artifacts referenced by hash. At the E3 checkpoint, Test target values parsed: 0; Test predictions: 0; Test metrics: 0. No selection freeze existed at that checkpoint; E6 later created an explicitly exploratory lock after Validation results were visible.

E3 replay details and the preserved original hashes are in `e3_repair_amendment.json`. It restores complete probabilities for 7,596 available Validation rows and saves 480 per-epoch Train-loss values. All predicted class rows and the non-loss aggregate metrics match exactly; 12 log-loss values differ by at most 1.2655276e-8 (documented posthoc tolerance 2e-8). The legacy `config_hash` is outcome-sensitive; the newly added deterministic `fit_config_hash` excludes measured loss fields. Independent review approved the E3 repair with a documented 2e-8 posthoc log-loss tolerance; E4/E5 comparisons were revalidated.

The 29-entry registry records 29 DONE, 0 FAILED, 0 BLOCKED_DEPENDENCY, and 0 SKIPPED_BY_PREDEFINED_RULE candidates after E5. Q01–Q10 were attempted on fixed D/D+ inputs; Q11 was implemented and fit on K_time under E5. E5 Train/Validation results are recorded; E3 repair review approved with amendment before E6. At that checkpoint E6 was eligible to proceed and Test remained frozen; E6 later ran and E7 subsequently accessed the 333 Test target rows once before its paired-report failure.

RQ1/RQ2 findings remain context only: tested geometry comparisons did not show clear associations, while the same-zone PKH→FS timing difference was a small exploratory signal.


## E4 original-time geometry comparison

E4 has 24 final Q05–Q08 conditions over D_matched, R_no_time and R_time for both targets, on the same 1,012 Train pitches/43 games and 211 Validation pitches/10 disjoint games. Independent review found padded intermediate activation leakage in the original Q05/Q06 CNN/TCN fits. After applying the frame mask after each convolution/activation, all 12 affected Q05/Q06 conditions were refit with unchanged settings; Q07/Q08's packed-sequence fits were retained. The final merged output has 24/24 complete conditions, 480 epoch-wise Train-loss rows, and 0 Test targets/predictions/metrics. Length-invariance tests compare each observed prefix with padding lengths 5 and 12; Q05/Q06 maximum output difference is below 1.5e-8 and Q07/Q08 are unchanged. Independent review approved the corrected E4 evidence before E5 began.

R keeps the original source timestamps, elapsed values, per-joint valid/interpolated masks, geometry-observed masks and explicit padding mask. CNN/TCN pooling excludes padded frames and zeros padded inputs; GRU/LSTM use packed sequence lengths. Each representation's continuous scaling/imputation is fit on Train only. Per-epoch Train losses are saved in `e4_training_loss.csv` and visualized in Notebook 05. E3 now stores 480 per-epoch Train-loss values from the fixed-config replay; Notebook 04 plots the curves. Validation deltas are descriptive and do not isolate a pure causal time effect because the time-enabled representation has two additional input channels. E4 completed without Test target access or Test predictions/metrics; the later E7 one-time target access and failure are documented below.


## E5 original-time keypoint comparison

E5 `PASSED` completed 18/18 fixed fits on the same 1,012 Train and 211 Validation detected-FS prefixes. Q06/TCN and Q07/GRU each use R_no_time, R_time, K_no_time and K_time for both targets; Q11/ST-GCN uses K_time for both targets. The 16 Q06/Q07 fits form the fixed 2×4-input×2-target matrix, and two Q11 fits complete the stage. R/K share source confidence, valid, interpolated, source-observed, confidence-observed, padding masks and the exact original elapsed/delta-t axis; K is rebuilt from FS-cropped xy_raw rather than full-clip pose.A. Q11 uses the source role-joint order and a fixed symmetric anatomical chain/torso graph with self-loops; invalid joints and padded frames are masked through spatial/temporal blocks. The 16 descriptive paired comparisons use the same 211 Validation pitches across 10 disjoint games. For zone_id with time features, Q06 macro-F1 is R=0.0556 versus K=0.0459, and Q07 is R=0.0811 versus K=0.0505. These small-cohort Validation differences do not isolate a pure timing effect; K has 24 coordinate channels versus R's 17 geometry channels, and Q06/Q07 parameter counts also differ by input. Train-only scaling/imputation was used. E5 completed without Test target access or Test predictions/metrics; E6 and the later E7 attempt are described below. Independent review approved E3 repair before E6.


## E6 exploratory selection and paired evidence

E6 `PASSED` completed 40 Validation pair rows across all seven registry comparisons P01–P07, with 10,000 whole-game cluster bootstrap resamples per row over the common 211 pitches/10 games. It also completed 4 Q06 QC-only/padding-only fits and 4 extra-seed refits; the three-seed diagnostics were selected posthoc from existing E5 Validation macro-F1 and remain exploratory. The original README supplied metric/interpretation principles but no numeric threshold or `selection_rules.yaml`; those operational rules were added after prior Validation results were visible, and are not described as preregistered. The resulting E7 candidate lock contains 22 unique model-target-input conditions, including B1/B2 and matched D/D+, D_matched/R_time, and R_time/K_time pairs. E6 did not read Test labels or create Test predictions or metrics.

## E7 original one-time Test attempt

The original authorized final attempt refit all 22 frozen conditions on Train+Validation and persisted 7,110 targetless predictions. The prediction artifact contains no truth column. The runner then read the 333 approved Test target rows once and computed candidate metrics in memory, but stopped at P05/zone_id pair assembly: it selected Q04/D+ (the first D+ candidate) instead of the frozen Q06/D versus Q06/D+ pair. No metric values were exposed, and no original E7 Test metric, per-class, confusion, paired-comparison, refit-log, input-audit, or summary table was persisted. The failure and artifact hashes are recorded in `e7_post_target_failure_amendment.json`; its `rescore_permitted=false` value remains unchanged.

The pair resolver was corrected after target access to use the model IDs in the frozen `matched_pair_winners` table. The synthetic regression covers Q04/D+ preceding the selected Q06 D/D+ pair. This change did not alter candidate selection or E6 results and was not rerun against Test. The pre-run lock is archived; its originally reviewed code hashes describe the code used for the consumed attempt.

## E7 separately gated existing-prediction recovery

A standalone recovery CLI defaults to no-label preflight. It verified the original prediction SHA and row count, the 22 frozen conditions, per-condition pitch/game identity, the common 321-pitch FS-prefix set, and exact P05/P06/P07 winners. Because the Test manifest directory is unavailable in this workspace, full identity is anchored to the four identical E1 prediction ID/game maps and the immutable prior E7 access record's 333-row count and marker hash. Preflight passed with 7,110 predictions, 333 pitches/13 games, and a shared 321-pitch/13-game FS cohort.

Scoring ran once under the separate authorization JSON in `reports/e7_recovery/`. The recovery used only the existing prediction/probability CSV, joined the authorized target rows by `pitch_uid`, checked `game_pk`, observed status and existing `zone_id`, and derived labels through the existing encoders. It accessed 333 targets once under a distinct exclusive access marker. The outputs contain 26 metric rows: four full-333 E1 context rows and 22 rows on the shared 321-pitch FS cohort (including E1 baselines restricted to those IDs). The confusion report has 195 fixed-class rows, including absent classes; the paired report has six P05/P06/P07 × both-target comparisons on identical 321 pitches and 13 games using 10,000 whole-game bootstrap replicates. No fit/refit/new predict occurred. This is technical rescoring of existing predictions, not a new independent evaluation, and does not change the original amendment's `rescore_permitted=false`.

Paired differences are right-minus-left macro-F1; intervals are 95% whole-game bootstrap percentiles:

| Pair / target / winner | Δ macro-F1 | 95% CI |
|---|---:|---:|
| P05 · outside · Q08 | +0.0047 | [−0.0431, +0.0469] |
| P05 · zone_id · Q06 | −0.0125 | [−0.0381, +0.0142] |
| P06 · outside · Q08 | −0.0469 | [−0.1073, +0.0153] |
| P06 · zone_id · Q06 | +0.0281 | [+0.0055, +0.0521] |
| P07 · outside · Q06 | −0.0014 | [−0.0596, +0.0438] |
| P07 · zone_id · Q07 | −0.0102 | [−0.0395, +0.0186] |

These post-selection comparisons are descriptive, use only 13 games, and have no multiplicity adjustment; they do not support a confirmatory performance claim.

`reports/e7_recovery/README.md` and `recovery_audit.json` record the exact original failure cause: P05/zone_id assembled Q04/D+ rather than the frozen Q06/D vs Q06/D+ pair, so no original E7 metric tables were persisted. They keep the recovery authorization, access marker, and output hashes separate from the immutable failure amendment.

E8 Notebook 08 was rebuilt and executed after recovery. It reads the original failure amendment and recovery report tables only; it does not open Test labels or the prediction CSV. E8 summary and `notebook_execution.json` distinguish `e7_test_metric_rows_persisted=0` for the original failed attempt from 26 separately persisted recovery metric rows. The original prediction file, target-access marker, reservation, authorization, and immutable amendments remain preserved.
