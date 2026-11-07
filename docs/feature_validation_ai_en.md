# Feature validation — AI handoff addendum (2026-11-07)

Script: `feature_validation.py` (project root). `python feature_validation.py [config.yaml]` (default `config_gerrit_cole.yaml`, ≈50 s).
Input: uncalibrated run `data/runs/gerrit_cole_v2/` (`features_scalar.csv`, `feature_dictionary.csv`, `features_ts.npz`, `features_ts_nosmooth.npz`, `s4_events.csv`).
Output: `<run>/feature_validation/`. Human report: `docs/feature_validation_ko.md`.
Sample: `analysis_set == "main_FF_2022_23"` (1,622 pitches, 66 games). **No labels used** (zone/result). Label-based relevance must wait for the game split and be fit on training games only.

## Outputs
| file | content |
|---|---|
| `spearman_matrix.csv` | 259×259 Spearman rho (pairwise complete, `min_periods=200`) |
| `spearman_heatmap.png` | matrix in complete-linkage leaf order, group colour strip |
| `redundant_clusters.csv` | clusters with size > 1: size, representative, members |
| `vif_drop_order.csv` | greedy VIF elimination order (step, feature, VIF at drop) |
| `granger_results.csv` | per series (smoothed/unsmoothed) × pair × direction × lag: n_pitches, median_len, reject_rate_005, median_p, surrogate_reject_rate, pooled_partial_r2, surrogate_pooled_partial_r2 |
| `lagged_xcorr.csv` | mean (over pitches) correlation of differenced series at lags −3..+3 (positive = cause leads), peak lag |
| `ts_stance_noise.csv` | per time-series feature: median detrended SD inside the stance window |
| `feature_screening.csv` | one row per scalar feature (261): group, source_relationship, fit_scope, coverage, game_eta2, cluster, cluster_size, representative, is_rep, max_abs_rho_in_cluster, vif_initial, in_low_vif_set, smooth_sens, noise_ratio, release_frame_snapshot, tier, tier_reason |
| `reliability_overview.png`, `validation_log.txt` | figure, console log |
| `fig_multicollinearity_examples.png`, `fig_vif.png`, `fig_granger_partial_r2.png`, `fig_granger_reject_rate.png`, `fig_granger_xcorr.png`, `fig_smoothing_examples.png`, `fig_game_effect_examples.png`, `fig_screening_by_group.png` | evidence figures (`evidence_figures`, `smoothing_example`); copies in `docs/figures/feature_*.png` are embedded in the Korean report. Redundancy examples = one rho≈1 pair + two pairs with 0.90 ≤ rho < 0.97 from different clusters; game-effect examples chosen among continuous features (> 200 unique values) |

## Method details and constants (top of the script)
- **Feature universe:** registry rows with `kind == scalar` and `source_relationship ∈ {direct, indirect, hypothesis}` (meta and qc excluded) → 261. Constants (`nunique ≤ 1`): `pelvis_x@pkh`, `pelvis_y@pkh` (origin = PKH pelvis ⇒ 0 by construction).
- **Redundancy:** distance `1 − |rho|` (NaN → 1), `linkage(method="complete")`, `fcluster(t = 1 − RHO_DUP)` with `RHO_DUP = 0.9` ⇒ every within-cluster pair has |rho| ≥ 0.9. Representative order: `MUST_KEEP` membership first → coverage (desc, rounded 3 d.p.) → `SRC_RANK` (direct 0 < indirect 1 < hypothesis 2) → within-cluster mean |rho| (desc).
- **VIF:** representatives with coverage ≥ `MIN_COV_VIF` 0.8 (208). VIF = diag(pinv(Spearman R)). Greedy drop of the max **among non-must-keep features** while > `VIF_MAX` 10 → 42 dropped, 166 remain (non-must max 8.5; all 28 must-keep ≤ 10 in the final set, `vif_final`). Using a rank-correlation matrix keeps VIF consistent with the Spearman view; it is not the OLS VIF on raw values.
- **Granger:** rows `[pkh_idx, br_idx]` on the original time axis (median 27 rows), pitches with `ok_pkh_br` and no NaN in the window for both series. First differences; for wrapped orientation features (`proj_shoulder_line_deg`, `proj_hip_line_deg`, `proj_throw_arm_deg`) differences are wrapped to [−180, 180) to remove ±360 jumps from the per-frame window. Lags 1, 2. Per-pitch OLS F test requires `n ≥ 3p + 6`. Pooled test: within-pitch demeaning of y and all lag columns (pitch fixed effects), partial R² = (RSS_r − RSS_u)/RSS_r. Surrogate: cause series taken from another pitch (`RNG = default_rng(0)` permutation, truncated to common length).
- **Reliability:** `smooth_sens` = median |smoothed − unsmoothed| at the event row ÷ SD across pitches (only `<f>@<event>` features whose base is a TS feature, 72). `noise_ratio` = TS stance noise (median over pitches of detrended SD in `[onset − stance_sec, onset]`, ≥ 5 finite rows, `stance_ok`) ÷ SD across pitches at that event. `game_eta2` = SS_between(game_id)/SS_total. Chance level ≈ (k−1)/(n−1) = 65/1621 ≈ 0.04.
- **Tiers:** exclude (constant or coverage < 0.5) → **must_keep** (in `MUST_KEEP`; any caution conditions are written to `tier_reason` as "확인할 점") → redundant (not representative) → caution if any of `smooth_sens > 0.30`, `noise_ratio > 0.50`, `game_eta2 > 0.50`, BR* single-frame snapshot (`@br_proxy`, `wrist_at_brproxy_*`), `fit_scope` starts with `all_data` → else core.
- **`MUST_KEEP` (28, fixed 2026-11-07 before any label use):** tempo `d_onset_pkh_ms`, `d_pkh_fs_ms`, `d_fs_br_ms`, `d_onset_br_ms`; leg lift `lead_hip_angle@pkh`, `lead_knee_angle@pkh`; stride `ankle_dist@fs`, `pelvis_x@fs`; lead leg `lead_knee_angle@fs`, `@br_proxy`; trunk `proj_trunk_tilt_deg@fs`, `@br_proxy`; rotation `proj_hip_line_deg@fs`, `proj_shoulder_line_deg@fs`, `proj_sep_lag_ms`, `tcross_shoulder_dx_ms`; throwing arm `throw_shoulder_angle@fs`, `throw_elbow_angle@fs`, `throw_shoulder_angle@br_proxy`, `throw_elbow_angle@br_proxy`; glove `glove_elbow_angle@fs`; release point `wrist_at_brproxy_x`, `wrist_at_brproxy_y`; speed `s4_wrist_peak_speed`, `peak_spd_pelvis`; sequence `tpeak_spd_pelvis_ms`, `tpeak_spd_throw_elbow_ms`; consistency `cons_rmse_all_prerelease`. `tcross_hip_dx_ms` was a candidate but dropped (rho 0.94 with `tcross_shoulder_dx_ms`). The script raises if a listed name is missing. Output `must_keep_features.csv` (area, meaning, metrics, `needs_check`).

## Results (main_FF, uncalibrated)
- Pairs: 33,411; |rho| ≥ 0.9: 0.3%, ≥ 0.7: 2.3%, median |rho| 0.09.
- 37 multi-member clusters covering 88 features → 208 representatives. Largest: `shoulder_dx@fs` (7: hip_dx@fs, bc_throw_elbow_x@fs, PKH→FS and FS→BR* deltas of shoulder_dx/hip_dx …). Typical causes: same quantity in two reference frames (`bc_*` vs `wrist_rel_shoulder_*`), event value vs phase min/max, SD vs range.
- VIF: 134/208 initially > 10; first drops `bc_throw_wrist_x@br_proxy` (172), `shoulder_dx@fs` (69).
- Granger (lag 1, pooled partial R² forward / reverse / surrogate):
  - `hip_dx → shoulder_dx`: smoothed 0.202 / 0.047 / 0.012; unsmoothed 0.062 / 0.005 / 0.020 → directional.
  - `throw_elbow_angle → spd_throw_wrist`: 0.085 / 0.001 / 0.002; unsmoothed 0.067 / 0.002 / 0.004 → directional (shared joints → partly mechanical).
  - `proj_trunk_tilt_deg → spd_throw_wrist`: 0.149 / 0.072 / 0.079; unsmoothed 0.166 / 0.001 / 0.072 → weak beyond surrogate.
  - rotation chain via line angles and shoulder→elbow: ≤ 0.012 forward, ≈ 0 reverse; unsmoothed ≤ 0.005 → negligible.
  - lead knee → hip line, pelvis translation → hip line: none.
  - Per-pitch F rejection rates are **miscalibrated**: surrogate rates mostly 0.2–0.56 (nominal 0.05) because all pitches share a stereotyped temporal profile. Do not report raw per-pitch rejection rates as evidence.
  - Differenced cross-correlation peaks at lag 0 for 5/8 pairs (others ±1–2 with small magnitudes) → 30 fps cannot resolve proximal-to-distal ordering at frame level.
- Reliability: smooth_sens > 0.3 for 12/72 (max `throw_elbow_angle@br_proxy` 0.55); noise_ratio > 0.5 for 10/72 (`hip_dx@br_proxy` 2.08, `hip_dx@pkh` 2.01, `lead_knee_angle@br_proxy` 1.77, `lead_knee_angle@pkh` 1.13). Stance noise is conservative (includes real micro-motion of the lead leg / glove).
- game_eta2: median ≈ 0.2; 27 representatives > 0.5, mostly PKH/windup wrist & elbow positions (`wrist_rel_shoulder_y@pkh` 0.85, `bc_throw_wrist_y@pkh` 0.85, `bc_throw_elbow_x@pkh` 0.82).
- Tiers: must_keep 28 (12 with check notes), core 111, caution 69 (template 26, game 25, BR* frame 16, noise 7, smoothing 7; a feature can have several), redundant 51, exclude 2. Recommended default input = must_keep + core = 139. Must-keep priority changed two representatives: `d_onset_br_ms` over `tmap_prerelease_ms`, `wrist_at_brproxy_y` over `bc_throw_wrist_y@br_proxy`.

## Pitfalls
1. Tier thresholds are heuristic, fixed before looking at labels. Changing them after seeing RQ results is selection on the outcome.
2. Spearman with pairwise deletion: the matrix need not be positive semidefinite; `pinv` is used for VIF. Missingness is low (coverage ≥ 0.93) so the effect is small.
3. `redundant` means "nearly the same ranking as the representative" in main_FF only. Re-run for other sets/pitchers.
4. Granger here is predictive precedence on 27-row windows at 30 fps, not causation. Smoothing is centred (±2 rows) and can create spurious lead/lag; always compare with the unsmoothed series and the surrogate.
5. `game_eta2` mixes camera and real game-to-game motion differences; it is a confound indicator, not a camera estimate. It increases on affine-calibrated coordinates (see the affine comparison doc).
6. The script writes only to `<run>/feature_validation/`. It does not modify `feature_dictionary.csv`; merging `tier`/`tier_reason` into `qc_result`/`decision` needs human confirmation.
