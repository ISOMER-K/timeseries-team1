# AI Agent Handoff — FMPT Darvish FF vs SL: data linkage, preprocessing, common features (v9)

Owner: 염준호 (YJH). Written by Claude, 2026-11-26. Work ID `YJH-Claude-FMPT-DARVISH-20261126`.
Human-facing Korean version: `docs/handoff_fmpt_darvish_v9_ko.md`. This file is the detailed one: implementation, choices + tradeoffs, variables, pitfalls.
No model performance has been looked at by this workstream. Every threshold below was fixed before any model was fit. Keep it that way.

---

## 0. Standing rules (from the user — obey them)

1. Directory layout: docs/instructions → `docs/`; data → `data/`; code → project root (currently `preprocessing/`); scratch/self-check files → `dummy/` (keep it tidy).
2. **Never modify or delete existing files without the user's explicit confirmation.** Create new files/versions instead (e.g. new config `_v7`, new run name, new delivery folder).
3. All human-facing docs and code comments in Korean (keep English technical terms as-is). AI handoff docs in English. Human and AI handoffs are separate files.
4. Notion: **add only**. Never edit/delete existing Notion blocks (including blocks we added earlier). Show location + content and get approval before adding. Record every added block id in `docs/notion_added_ids_20261126.json` (rollback = set `alive:false` + `listRemove` from parent content).
5. Plan changes: do not apply silently — document as revision candidates (`fmpt_plan_revision_candidates_*.md`) and let the user decide.
6. Leave FML (previous project) results untouched.
7. Reply to the user in Korean, concise.

---

## 0-3. v9 update (2026-11-27) — FF vs SL (slider) added

Team decision: for Darvish analyse BOTH FF vs ST (sweeper) and FF vs SL (slider). New SL data (separate extraction 2026-11-26, 1,642 clips) processed with the same pipeline and the SAME locked rules.
Delivery `data/delivery/yu_darvish_fmpt_v9_final/`: `ff_vs_st/` (= v8 unchanged), `ff_vs_sl/` (new, same layout), `pitch_table_all.csv`, `counts_by_comparison.csv`, README_ko.md. Read `docs/fmpt_sl_risks_20261127_ko.md` first.

- Correction: "Darvish source has 0 SL" (D-008) was true only for the earlier extraction (FF/ST/FC/SI only). D-008 (ST used as SL class for FF vs ST) still stands.
- Run `yu_darvish_fmpt_v9` (config `config_yu_darvish_fmpt_v9.yaml`, manifest `data/raw/manifest_ids_ffstsl_v9.csv` = old manifest_ids + SL rows, SL npz in `data/raw/keypoints_sl/`). Stages: `fmpt_locked_stages.py <cfg> data/runs/yu_darvish_fmpt_v6 s1` → `run_pipeline.py --only 2` → `fmpt_locked_stages.py … s4` → `run_pipeline.py --only 3`.
  The locked runner reuses v6 population-level thresholds (s1: no_motion quantiles per pitcher×fps_group, per-game box_cy/log-h medians and n_game; s4: interval ranges from v6 `s4_interval_ranges.csv`). Verified: FF/ST s1 decisions, s2 clean arrays (sample), s4 events and s3 pose identical to v6.
- Bank `data/features_fmpt/yu_darvish_fmpt_v9/fmpt_c9_ffsl_v1` (`fmpt_feature_bank.py <cfg v9> --version fmpt_c9_ffsl_v1 --types FF,SL --class-map FF:FF,SL:SL`). FF rows identical to v6 bank.
  FS rule: `fmpt_fs_rule.py --method fixed --fixed-ms 282.057 --lower-ms 60 --max-ankle-height 0.10` (v6 lock values, not refit; lock json has `locked_source`). FF flags identical.
- Delivery chain (env `FMPT_CMAP=FF:FF,SL:SL FMPT_MANIFEST=data/raw/manifest_ids_ffstsl_v9.csv FMPT_PICKLEBOT=data/raw/picklebot_darvish_rows_ffsl_v9.csv`):
  `fmpt_delivery_package_v9.py` (pass1, no extras) → `fmpt_contract_extras_v9.py` (pass1) → `fmpt_plan_contract_prep.py pass1 dev feed data/qc/contract_v9_ffsl` → `fmpt_delivery_package_v9.py … extra_exclusions.csv` (final) → `fmpt_contract_extras_v9.py` → copy `fml_prior_test_games_darvish.csv` and `features/fmpt_c9_registry_extras.csv` from v8 (both were hand-made in v7; definitions only) → `fmpt_alignment_compare.py` → `fmpt_plan_contract.py` → `fmpt_feature_qc.py <bank> <dev> <allowlist> <D>/qc` → `fmpt_context_confound.py` (move M0b csv to features/) → `fmpt_v9_assemble.py` → `fmpt_variants.py <cfg> <D> <D> <dev>` → `fmpt_v9_finalize.py <D>`. Pass1 folder moved to `dummy/`.
  `_v9` copies exist only so the original scripts stay untouched (defaults reproduce originals).
- Verified: FF identical across the two comparisons (split, final_stage, include_*, all matrices M1/M3/M5/U for C9/A8 × both windows).
- FF vs SL counts: main FF 950 / SL 458 (164 games, 97 both). Season confound → recommended main `include_main_same_season` (2019–2023; FF 409 / SL 448; train 260/307, val 73/82, test 76/59), sensitivity `include_main_same_game` (FF 414 / SL 432, 97 games). brwin C9 3,372.
- SL M0b: no PickleBot source rows for SL → built in PickleBot format from statsapi feed (count/inning/side agree 100% on FF/ST). Outs/runners/score from statsapi for all. `fmpt_v9_assemble.py` rebuilds `pitch_context_M0b_full.csv` (FF rows equal v8).
- Refit for FF vs SL cohort (label-blind): DTW reference (train main FF+SL), feature QC (keep 54 / flag 19 / exclude 0). Not redone: affine comparison. SL FS video review DONE 2026-11-27 (염준호, 1 person; train SL 40 = 20 main + 20 QC-excluded (fs_early 7, fs_late 6, fs_ankle_high 7), seed 20261127, `preprocessing/fmpt_fs_review_sl_sample.py`, same tool with localStorage key `fmpt_fs_review_sl`): QC-excluded readable 7/7 wrong (−9 −9 +4 / +3 +4 +5 / +3 frames) → QC works on SL; main readable 9/20, 7/9 within ±2 (78%; misses +4, +8, auto later; one has ankle height 0.0997 just under 0.10). Too few to test the ≥90% criterion; not_visible 60%. Files `ff_vs_sl/contract/fs_video_review_sl/`, note `ff_vs_sl/contract/FS_VIDEO_REVIEW_NOTE_ko.md`. Recommend reporting `include_sens_plant` for FF vs SL.
- Extraction check (same seasons, 60 fps): quality metrics ≈ equal (kp conf 0.884 vs 0.880, interp 27% vs 26%); SL fs_missing +3.4 pp, fs_late +2.4 pp, main retention 30.9% vs 34.7%; FS ankle height median 0.104 vs 0.069.
- Pending: Notion record for the SL addition + D-008 correction (needs user approval); split owner may want SL-aware stratification.

## 0-2. v8 update (2026-11-26 night) — team feedback: ST labeling, A-plan features, PKH→BR*−1 full window

> **Label warning**: Darvish's "SL class" is actually **ST (sweeper)**. Report it as **"FF vs ST (sweeper; SL class)"**. `pitch_class` stays 'SL' for code compatibility;
> the human label is the new `pitch_type_display` column (`pitch_table.csv`, every `uid_order.csv`, `label_mapping.csv`). Do not pool it with other pitchers' SL (regular slider).

Delivery: `data/delivery/yu_darvish_fmpt_v8_final/` = v7 + additions below (v7 main cohort, B-plan C9 features and all existing values unchanged).
Code: `preprocessing/fmpt_variants.py` (build + checks), then `preprocessing/fmpt_v8_finalize.py` (labels, cohort columns, registry). Args in the docstrings.

- **A-plan features (A8)** = past FML RQ1 (Cole) feature_scope 9 minus `spd_throw_wrist`: `throw_elbow_angle, lead_knee_angle, throw_shoulder_angle, proj_trunk_tilt_deg, bc_throw_wrist_x, bc_throw_wrist_y, shoulder_dx, throw_wrist_pelvis_dist`.
  Same formulas (`s8_features.compute_ts_features`); same coordinate stream as C9 (`xy_unsmoothed`, PKH-pelvis origin, per-pitch L), same PKH→FS window, same 32-pt linear phase, same rows/order as `contract/matrices` (1,528 main).
  Overlap with C9 = 4 features. Matrices `contract/matrices_A8_pkh_fs/` (M1 8, M2 16, M3 24, M4 280, M5 281, U 56). Columns named `@start` (PKH) / `@end` (FS).
  Interp mask per feature = any required joint interpolated (bc_*: wrist + both hips; trunk tilt / shoulder_dx: both shoulders (+ hips)).
- **Full window PKH → BR*−1** (no FS split), for C9 and A8. Universe = pose pitches with `ok_pkh_br` (train-fitted PKH→BR* range) — FS QC NOT applied.
  Exclusions: prior_test_exposed, label_conflict, keypose NaN at start/end, coverage (max gap ≤ 2 frames, min valid phase ≥ 0.8; same locked rule recomputed on this window).
  End frame = br_idx − 1 (BR* itself and later never used). `available_at` = BR*−1 (retrospective). Includes FS→BR* arm action → cannot be read as "decodable at FS"; the Notion plan excluded FS→BR, so this is comparison/sensitivity only.
  Matrices `contract/matrices_{C9,A8}_pkh_br/` (uid_order has `stage`, `include_brwin`, `include_main_pkh_fs`).
- **Cohort columns** in `pitch_table.csv`: `include_brwin_C9`, `include_brwin_A8`, `brwin_stage_C9/A8` (`not_in_brwin_universe` if not ok_pkh_br), `include_both_windows` (= include_main ∧ both brwin; 1,526).
- Counts: PKH→FS main 1,528 (FF 950 / ST 578; train 1,044, val 252, test 232). brwin C9 3,346 (FF 1,996 / ST 1,350; 168 games; 2,330/508/508); A8 3,353. Both windows 1,526.
  The +1,820 brwin-only pitches are those removed by FS QC → **compare windows only on `include_both_windows`**, otherwise window and cohort effects are confounded. brwin ST share 40.3% vs main 37.8%. Median duration 968 ms.
- Checks (label-blind, no performance): truncation leakage (drop frames after end, recompute) 0 mismatches in all 3 variants; delta/endpoint/nesting OK; NaN 0 in selected rows.
  Between-game variance fraction (train selected, @start/@end): median C9 PKH→FS 0.33 (max 0.51), A8 PKH→FS 0.35 (max 0.56 `bc_throw_wrist_x@start`), C9 brwin 0.21, A8 brwin 0.25 → A8 screen-position/rotation features are somewhat more camera-sensitive. Full table `qc/variants_summary.{txt,json}`.
- Readers: `contract/reader_variants_example.py` (`load(variant, model, subset, split)`), registry `features/variants/variants_registry.csv`.
- **Branch pruning (proposal under team discussion)**: do not carry the full A/B × linear/DTW × window × delivery grid to modeling (validation is small: 148/104 → winner's-curse risk).
  Proposed: main = B(C9) + linear + PKH→FS; pick A vs B once on RQ1 validation BA with a rule written in Notion beforehand; DTW, full window (on include_both_windows) and affine = one sensitivity run each; delivery staging only on the surviving main; test used once. See `docs/fmpt_variants_pruning_plan_20261126_ko.md`. Not yet decided by the team — do not treat as locked.

## 1. Environment & paths

- Workspace project: `/home/claude/TimeSeriesProject_darvish_fmpt/` (cloud container). Shell has **no network** (pip/curl blocked). statsapi / GitHub / Notion were reached only through the user's built-in browser (Claude_Browser tools).
- User PC dataset (via device bridge): `C:\Users\duawn\OneDrive\바탕 화면\Darvish\mlb_pitch_dataset_v2_yu_darvish_ff_st_fc_si_20261123\`
  - game_pk was written into `raw/manifest.csv`, `metadata/candidate_manifest.csv`, `catalog/pitches.parquet` (backups `*_backup_20261125.*`).
  - `fill_gamepk_parquet_20261125.py` on the PC is obsolete (aborts with "already filled").
- Local copy of inputs: `data/raw/manifest_ids.csv` (game_id column == verified game_pk), `data/raw/keypoints/` (COCO-17 npz), `data/raw/meta_v2/statsapi/{darvish_date_to_gamepk_verified.csv, darvish_gamelog_2016_2023.csv}`.
- PickleBot rows for Darvish: `data/raw/picklebot_darvish_rows.csv` (moved into the project 2026-11-26). Columns: play_id, game_date, source_row_id, video_id, ..., pitch, count, inning, batter, video_link, pitch_result.
- Split from 창민 (split owner): `data/split/Yu_Darvish_FF_ST_game_stratified_v2/game_assignment_v2.csv` (cols game_pk, game_date, season, fps_class, FF_all, SL_all, FF_bank, SL_bank, split, ...).
- Team repo `jhkim23/timeseries-team1` is not attachable via add_repo (no access); read via the browser GitHub session, raw files at `/raw/<sha>/<path>`. Relevant: branch `cm` commit `ff6a1f8` (FML RQ3 reports, Cole precedent `cole_followup/README.md`).

---

## 2. Pipeline overview (what runs, in order)

`preprocessing/` = a flat copy of team pipeline_v2 + FMPT-specific scripts. The FMPT copies of `s3_normalize.py` and `s4_events.py` are **modified** (backward-compatible options; defaults reproduce the original).

| Step | Command | Output |
|---|---|---|
| 1 | `python preprocessing/run_pipeline.py preprocessing/config_yu_darvish_fmpt_v6.yaml --only 1 2 4 3` | `data/runs/yu_darvish_fmpt_v6/` (s1_selection.csv, clean/*.npz, s4_events.csv, pose.npz, s3_summary.csv, logs) |
| 2 | `python preprocessing/fmpt_feature_bank.py preprocessing/config_yu_darvish_fmpt_v6.yaml --version fmpt_c9_v2` | `data/features_fmpt/yu_darvish_fmpt_v6/fmpt_c9_v2/` scalar csv, shape npz, registry, leakage, eligibility |
| 3 | `python preprocessing/fmpt_fs_rule.py --bank <bank>/fmpt_c9_scalar.csv --train data/split_check/stratified_v2_minus_fmltest/development_games.csv --method robust --k 3 --lower-ms 60 --max-ankle-height 0.10` | `fs_rule_locked.json`, `fmpt_c9_analysis_flags.csv`, `fs_rule_report.txt` (same bank dir) |
| 4 | `python preprocessing/fmpt_delivery_package.py yu_darvish_fmpt_v6 fmpt_c9_v2 data/split/Yu_Darvish_FF_ST_game_stratified_v2/game_assignment_v2.csv yu_darvish_fmpt_v6_final data/split_check/stratified_v2_minus_fmltest/excluded_prior_test_games.csv` | `data/delivery/yu_darvish_fmpt_v6_final/` |
| 5 | `python preprocessing/fmpt_feature_qc.py <bank_dir> <development_games.csv> <allowlist.csv> data/qc/feature_qc_train_v6` | train-only feature QC |
| 6 | `python preprocessing/fmpt_context_confound.py <pitch_table.csv> data/raw/picklebot_darvish_rows.csv data/runs/yu_darvish_fmpt_v6/s3_summary.csv data/qc/context_confound_v6` | M0b context + class-mix tables |

Helpers: `fmpt_split_check.py --split --list --dev --out` (game-in-two-splits, coverage, writes development_games.csv); `fmpt_support_table.py` (funnel/confound/FS diagnostics to `data/cohort/fmpt_ff_st_20261125/<run>/`); `pq_fill_string_column.py` (pure-Python parquet column rewrite, see §8).

Stage order **1 2 4 3 is intentional**: s4 (events) must run before s3 (normalization) because s3 normalizes only `step3_target` pitches selected by s4. Stages 5–8 of pipeline_v2 (ref alignment, DBA, s8 features) are not used by FMPT.

Runtime: step 1 ≈ 70 s, bank ≈ 1–2 min.

---

## 3. Config variables that matter (`config_yu_darvish_fmpt_v6.yaml`)

| Key | Value | Why / pitfall |
|---|---|---|
| `dataset.name` | `yu_darvish_fmpt_v6` | Run dir name. **Changing configs in place overwrites runs — always make a new name.** |
| `stage1.analysis_sets` | single set `main_FF_ST_all`, query `pitch_type in ['FF','ST']` | User decision: one set for all seasons. Raw label is `ST`; class mapping ST→SL happens in the bank (`cmap`). If a manifest ever stores `SL`, the query and bank `--types` must change. |
| `stage2.target_fps` | 30 | All video resampled to 30 fps (2018–23 are native 60). Time resolution ≈ 33.3 ms → FS→BR* values lie on a 33.3 ms grid. |
| `stage4.range_min_sd_sec` | 0.1 | B4. Without it robust SD (MAD) collapses to 1 frame on train-only fits and the PKH→BR*/PKH→FS normal ranges become too narrow. |
| `stage4.range_fit_games_file` | `data/split_check/stratified_v2_minus_fmltest/development_games.csv` (118 games) | s4 normal ranges are fit on train games only. The script detects the key column (`game_pk` vs `game_id`) — manifest `game_id` holds game_pk values. |
| `stage4.fmpt_rescue_br_fail` | true | Only read by the FMPT copy of s4. Pitches failing PKH→BR* range but OK on PKH→FS are normalized anyway (`rescued_br_fail=True`) and excluded from main. |
| `stage4.fs_*` (persist/fallback options) | not set (defaults) | Added for the rejected B1 attempt. Defaults reproduce v3 exactly (regression-tested). Do not enable without re-reading `docs/fmpt_fs_rule_B1_check_20261126_ko.md`. |
| `stage4.fs_ground_window_sec` | (pipeline default 0.3) | Ground = median front-ankle y over BR*..BR*+0.3 s; used by the ankle-height QC. |
| `stage3.affine_method` | none | Game-level affine correction is off (would use other pitches of the same game). |
| `stage3.L_fallback` | `pkh_self` | B7 (v6). Scale L = stance torso length; if missing, the pitch's own PKH torso (±0.1 s). Old default `game_median` borrowed the median of other pitches in the same game (cross-pitch dependency, contradicts Notion §3 "per-pitch fixed torso scale"). |

---

## 4. Events and QC — exact definitions

- **PKH** peak knee height, **FS** foot strike, **BR\*** wrist-speed peak (proxy for ball release, *not* real release). Analysis window: PKH→FS only.
- FS detection: primary rule `ankle_plant`; fallback `ankle_speed` when primary fails. Column `fs_method` (QC only).
- Exclusion stages in `fmpt_delivery_package.py` (`ORDER`, first hit wins → `final_stage`):
  `prior_test_exposed → no_keypoint → s1_drop → s4_detect_fail → fs_missing → pkh_fs_out_of_range → kp_nan → rescued_br_fail → fs_early → fs_late → fs_ankle_high → main`
- `fs_early`: `d_fs_br_ms > 282.057` (robust: train median 133.5 + 3 × robust SD 49.52; fit on 2,068 train pitches / 118 games, pooled over classes, rescued pitches excluded from fit).
- `fs_late`: `d_fs_br_ms < 60`. Robust symmetric lower bound was −15 ms (useless; right-skewed distribution). 60 ms came from a label-blind train eyeball check (13/20 below 60 were FS errors; `data/qc/fs_short_check_train_blind_20261126/`). **Equivalence check (v6):** train q05 = 33.4 ms; there are zero values in (33.4, 60) because of the 30 fps grid → "< q05" and "< 60" exclude identical pitches. If target_fps ever changes, this equivalence breaks — re-derive.
- `fs_ankle_high`: `qc_fs_ankle_height >= 0.10` (torso units, + = above ground). Computed in `fmpt_feature_bank.fs_ankle_height(xy_s, L, t, fs, br, ground_sec)` on **smoothed** coordinates (`clean/*.npz: xy`) with `torso_px` from s2, ground from post-BR* frames → QC-only, uses post-FS info, **never a model input**. Lock check: train ankle_plant FS height p99 0.0686 < 0.10 (30 fps 0.061, 60 fps 0.071).
- Lock: `fs_rule_locked.json` records thresholds, params, train file sha256, n fit, ankle rule. `fmpt_fs_rule.py` refuses to overwrite an existing lock unless `--force` (then document why). New run name ⇒ new lock dir; that is the intended way to refit.
- Analysis sets (`include_*` in `fmpt_c9_analysis_flags.csv` / `pitch_table.csv`):
  `include_main`; `include_sens_all` (bank + no key-pose NaN, no FS/BR exclusion); `include_sens_causal` (main + s2 cleaning did not touch frames at/after FS); `include_sens_plant` (main + fs_method == ankle_plant); `include_sens_rescued` (main + rescued pitches passing FS rules); `include_sens_no_height` (main without the ankle-height rule).
- Prior-test exclusion (D-016): 5th arg of `fmpt_delivery_package.py`. Exposed pitches get `final_stage=prior_test_exposed`, `split=excluded_prior_test`, all `include_*` False. This happens in the delivery step only — **the bank and the analysis_flags file still contain exposed pitches** (flags there are not exposure-aware). Always select samples from the delivery `pitch_table.csv`, not from `fmpt_c9_analysis_flags.csv`.
- `link_audit.csv` will show `split_manifest_split_conflict = 244`: all are exposed pitches relabelled `excluded_prior_test` (+1 exposed game 529792 not in 창민's split). Expected, not a bug.

---

## 5. Features (C9 bank, `fmpt_c9_v2`)

- 9 signals: 8 projected 2D angles (throw/glove elbow, throw/glove shoulder, back/lead hip, back/lead knee) + `throw_wrist_pelvis_dist` (torso units).
- Blocks / models: KeyPose @PKH, @FS (M1 = @FS, M2 = both), Delta FS−PKH (M3), 32-point time-linear phase PKH→FS (M4, `fmpt_c9_shape.npz: X (N,32,9)`, `valid`, `interp`, `video_id` order), `timing_pkh_to_fs_sec` (M5), summaries mean/SD/min/max (U). 73 model inputs total (64 scalar + 9 shape channels).
- Coordinates: **unsmoothed** (`clean/*.npz: xy_unsmoothed` via `tc.normalize_px`), origin = PKH pelvis center, unit = per-pitch torso L, y up. Event detection and the ankle-height QC use **smoothed** coordinates (documented difference from Notion "unsmoothed event pose").
- No parameters are fit on data inside the bank → standardization/PCA etc. must be fit by analysts on training folds only.
- Leakage tests per pitch (`fmpt_c9_leakage.csv`): L1 bank recomputed from FS-truncated series; L2 C9 recomputed from FS-truncated coordinates — both 3198/3198 identical; L3 flags upstream s2 interpolation/outlier removal touching FS (428 / 81) → `include_sens_causal`.
- Allowlist: `features/model_input_allowlist.csv`; denylist: `features/NOT_model_inputs.txt` (ids, labels, event indices/times, `d_fs_br_ms`, `d_pkh_br_ms`, `fs_method`, all `qc_*`, `L_source`, `timing_pkh_to_fs_frames`). `timing_pkh_to_fs_frames` is denied because frames ≠ seconds across native fps; use `timing_pkh_to_fs_sec`.
- Mask columns `mask_interp_*` and `*_interp_frac` are masks, not inputs (37 listed in allowlist with role mask).
- v5→v6 change (B7): only 7 columns change (`throw_wrist_pelvis_dist@pkh/@fs`, its delta, its 4 summaries) for the 951 pitches whose L_source was game_median (median |rel change| 5.2%); shape channel 9 likewise. All angles, timing, QC, include_* identical (verified).
- Feature QC (B8, `fmpt_feature_qc.py`): train games, include_main, class columns dropped before computing. Pre-specified rule in the docstring (exclude: missing>20%, constant, physically impossible; flag: missing>5%, interp>20%, >1% with |robust z|>6, |r|>0.98 redundancy). Result: 0 exclude, 18 flag. Redundant pairs: `throw_elbow_angle@fs`~`delta_pkh_to_fs_throw_elbow_angle`, `lead_hip_angle@pkh`~`summ_lead_hip_angle_min`, `summ_lead_knee_angle_sd`~`summ_lead_knee_angle_min`. Most extreme-value flags (hip/knee @PKH) are caused by quick deliveries (B13), not by pose errors.

---

## 6. Context, confounds, M0b

- `pitch_context_M0b.csv` (from PickleBot by `video_id`; 4,061/4,061 matched): `balls`, `strikes` (parsed from `count` "b-s"), `inning_num`, `inning_half` (top/bot), `batter_side` (from "Name(L)"), `source_row_id`, plus `delivery_style_proxy`.
  - Allowed M0b inputs: balls, strikes, inning_num, inning_half, batter_side. **Forbidden:** `pitch_result` (post-pitch), mph/spin (pitch measurement), `pitch` (= label).
  - Missing: outs, base runners (not in PickleBot; could be added from statsapi `/api/v1.1/game/{pk}/feed/live` via the browser).
  - `delivery_style_proxy` = s3 `style`: quick if onset→PKH < `style_split_sec`, slow otherwise, unknown if onset missing, `not_normalized` if the pitch never reached s3. Pose-derived (pre-FS), unvalidated. Use for stratification/covariate, **not** as an M0b input.
- Confound summary (`qc/class_mix_by_factor.csv`): SL share in main: quick 41.8% / slow 35.3% / unknown 39.3%; count even 41.6% / ahead 31.9%; season 28–50%; batter L 39.6% / R 36.2%. camera_view is all `unknown` in the source → camera confound cannot be checked.
- **B13 (open, analysts' call):** quick delivery strongly changes PKH pose (train main: lead knee angle@PKH > 80° in 81% of quick vs 2% of slow; PKH→FS 0.70 s vs 0.90 s). Combined with the mild class mix this is a plausible confound for RQ1/RQ2/RQ3. Options recorded: report by delivery stratum; permute within game × delivery in RQ2; RQ3 per-stratum results; validate proxy with runner data.

---

## 7. Split & cohort facts

- 창민's v2: game-level, season×class stratified, seed fixed, train 128 / val 27 / test 27; Development = train. Same-season games appear across splits → "new game, same pitcher", not future-season generalization (B5: v2 is primary).
- Prior FML test games (Darvish 15; Ohtani 12 in the same source file): `data/split_check/fml_prior_test_games_darvish.csv`. Darvish: train 10, val 2, test 2 (565131, 566051), 1 outside split (529792, no bank pitches).
- After exclusion: train 118 / val 25 / test 25 games; main games 161 (both classes: train 90, val 19, test 23). `game_class_support_main.csv` gives per-game FF/SL counts; with min-class ≥ 3: 46/13/10 games. RQ2 minimum is for the RQ2 owner to fix before evaluation (Notion §2 forbids arbitrary minima from us).
- If 창민 re-splits: replace `game_assignment_v2.csv`, regenerate `development_games.csv` with `fmpt_split_check.py`, then rerun steps 1–4 under a **new** run name (s4 ranges and the FS lock depend on the train list).

---

## 8. Pitfalls / gotchas (read before touching anything)

1. `game_id` in manifests and bank == game_pk (string/int dtype differs across files). Merging with outer joins produced fake "mismatches" once (NaN/dtype artefact) — cast to int64 before comparing.
2. `group_source == "game_id"` means "the game_id column was used", not a date proxy. If you ever see `date_proxy`, the lock is provisional.
3. `fmpt_support_table.py` used to overwrite outputs; output is now per-run dir — keep that.
4. game counts by `game_id` vs `game_pk` once double-counted games (fps unknown rows) — group by game_pk.
5. The FS-persistence option (B1) looks attractive but explodes FS-missing (431 → 2,240) due to keypoint jitter. Rejected run kept in `dummy/run_v4_rejected_B1_persistence`.
6. Ankle-height QC needs `br_idx`; rescued/BR-missing pitches have NaN height (n_missing_height = 0 in train for v6).
7. `fs_rule_locked.json` and `feature_qc_train_locked.json` are evidence that rules were fixed before performance. Never regenerate them in place; new run name instead.
8. Parquet patching: `pq_fill_string_column.py` rewrites one string column using Thrift compact protocol + snappy literal encoding, keeping other 46 columns byte-identical and ARROW:schema unchanged. Pure Python because pyarrow can't be installed (no network). Verified by re-reading; backup kept.
9. Notion: the Notion MCP connector is bound to the user's personal workspace (404 on team pages). Writes were done through the built-in browser logged into the team (hanyang) account via internal endpoints `loadPageChunk` / `saveTransactionsFanout` (ops: `set` new block + `listBefore` on parent `content`). A 400 "Invalid input" from saveTransactionsFanout meant the browser was logged into the wrong account (check `loadUserContent` → user 405d872b-…, spaces include eeb911c4-…). Page ids: decisions `41b911c4-9717-8130-a6f0-d0393864b2a0`, handoff `41b911c4-9717-81f8-8a0c-f62168e9d2b8`, design `41b911c4-9717-8105-89ac-c8030b6b0254`, AI log collection `41b911c4-9717-81ef-aca1-000b18a6cf9e`.
10. Deletion in the container: `rm` may be blocked in some sessions; and per user rule, ask before deleting anyway.
11. Bank row count 3,198 includes exposed games; README main counts exclude them.

---

## 9. Decision log (IDs as posted/drafted in Notion)

D-008 ST=SL (Darvish only) · D-009 game_pk via statsapi + 3 checks · D-010 all 30 fps, single set · D-011 use 창민 split v2 · D-012 FS window [60, 282.1] ms · D-013 BR rescue → sensitivity only · D-014 s4 ranges on train + min SD 3 frames · D-015 ankle height ≥ 0.10 exclusion · D-016 exclude 15 prior FML test games · D-017 (posted 11/26 15:30) Notion-based resolution of B2/B3/B5/B7/B8/B10/B11/M0b → v6.
Tradeoffs worth remembering: B1′ chosen over fixing the FS detector (detector fix destroyed coverage); exclusion costs class balance (SL 40.0% → 37.7%) and hits 60 fps seasons harder — mitigated by sensitivity sets rather than per-fps thresholds (per-fps p99 both < 0.10, so one threshold is justified).

## 9b. Contract extras (added 2026-11-26 17:20, user-approved)
- `preprocessing/fmpt_contract_extras.py <config> <bank_dir> <delivery_dir>` → framewise npz (ragged via `offset`; X/valid/interp (F,9), t_sec, t_rel_sec, phase_u, frame_index_src, idx_run, kp_conf_min), `lineage.csv`, `run_metadata.json`, `qc/pose_quality_joint_phase_game.csv` (+ `_by_class`), `qc/pose_quality_pitch_flags.csv`, `label_mapping.csv`. Self-check: rebuilt @PKH/@FS/32-pt shape equal the bank for 3198/3198. Raw keypoint sha256 recomputed: 3946/3946 match manifest (115 pitches have no keypoint file).
  - In the quality table `valid` is post-cleaning (≈1.0); raw-state signals are `low_conf_raw_frac` (score < conf_thr 0.3) and `removed_*`; `max_consec_missing_*` counts pre-interpolation missing runs.
- `preprocessing/fmpt_alignment_compare.py <delivery_dir> <development_games.csv>` → candidates A linear (existing shape), B endpoint-anchored multivariate DTW (Sakoe–Chiba band 0.25 on normalized indices) to the train-only, label-free mean reference with per-channel robust scale, C actual time 0–0.9 s. Writes `qc/alignment_compare_locked.json` and refuses to rerun if it exists. No pitch_class column is read (pitch_table loaded with usecols).
  - Results: split-half (game-level, seed 20261126) RMS A 0.100 / B 0.062 / C 0.124; between-pitch variance A 0.449 / B 0.214 / C 0.637; DTW query-stall median 19% (p95 50%), 21.8% of pitches touch the band edge, mean |phase shift| 0.046. A–B pointwise r 0.83–0.93.
  - Recommendation: A primary; B/C sensitivity. Affine before/after comparison not done (affine disabled; game-level affine would use other pitches).
- `features/fmpt_c9_registry_extras.csv`: 27 rows (framewise, shape_dtw, abs_time). Registry `coordinate_system` text corrected in place (user-approved) from "stance torso length" to per-pitch L for all 73 rows; generator string in `fmpt_feature_bank.py` updated too.

## 9c. Affine before/after (2026-11-26 17:40)
- New s3 option `stage3.affine_template_games_file` (default unset = original behaviour: template = mean of all game means). When set, the template uses only listed games; each game's transform is still fit on that game's own stance poses (per-game transductive, label-free, pre-PKH only).
- Runs: `yu_darvish_fmpt_v6_affS` (config `_v6_affS`, method S, template all games) and `yu_darvish_fmpt_v6_affS_trainT` (config `_v6_affS_trainT`). Same events/QC as v6 (s2/s4 identical); banks `fmpt_c9_v2` with leakage 3198/3198. No fs_rule lock / delivery package was built for them — they are coordinate sensitivity only; join on video_id and use v6 `pitch_table.csv` include flags.
- `preprocessing/fmpt_affine_compare.py <delivery> <dev.csv> none=<bank> S=<bank> S_trainT=<bank>` → `qc/affine_compare_{summary.txt,features.csv,skeleton.csv}`. Train include_main only, class column not read.
- Result: applied 157/159 FF/ST games; pipeline split-half fails for both (held-out between-game reduction −2.4% / −2.6%, worst key −62%); between-game variance fraction @PKH 0.336→0.328, @FS 0.346→0.348; feature change median 0.13 within-game SD, max 0.68 (throw_elbow_angle@pkh); bone-ratio changes <1%. Recommendation: keep none as primary; S_trainT shipped as `features/sensitivity_affine_S_trainT/`.

## 10. Open items
- Cole / Ohtani FF/SL: data location unknown. Re-check raw SL/ST definitions per pitcher (D-008 does not generalize).
- B13 delivery handling, RQ2 minimum — analysts.
- Optional: outs/runners from statsapi.
- Notion D-017 + v6 update: posted 11/26 15:30 (ids in docs/notion_added_ids_20261126.json, now 99; one of our own blocks (cbc2cae8) was edited at the user's request — old text kept under "edited").
- Directory layout (cleaned 2026-11-26, user-approved): `docs/` current docs, `docs/archive/` superseded docs and per-version doc copies
  (`delivery_v3..v5_docs`, `docs_before_v6`, `handoffs_superseded`); delivery packages keep only data + `README_ko.md`;
  `data/runs/` keeps v5, v6 only (v1–v4 run dirs deleted; their banks remain in `data/features_fmpt/`);
  `dummy/` keeps `logs/`, `fs_short_check/` (blind FS check evidence), `run_v4_rejected_B1_persistence/` (B1 evidence),
  `received_handoff_bundle_20261125/` (original bundle received from the user), `gamepk_check_20261125/`, latest delivery zip.

---

## 11. Divergences from the Notion plan (complete list; Notion originals were never edited)

Source of truth: Notion [연구 설계와 실험 방법] 11/24 (page `41b911c4-9717-8105-89ac-c8030b6b0254`) and D-001–D-007. The Korean table with the same 18 rows is §4 of `docs/handoff_fmpt_darvish_v9_ko.md`.

1. D-007 "do not merge SL/ST arbitrarily" → Darvish ST = SL class (source has 0 SL). Darvish-only (D-008).
2. Verified game_pk join → no Statcast join existed; statsapi gameLog date match + 3 checks (home/away vs Top/Bot, clip count ≤ pitches, playId present in feed/live) (D-009).
3. Task order T01→T09→T03/T02→T04 → bank built before split (no fitted params); only QC locking waits for split.
4. Split: 창민's v2 (season×class stratified, same seasons across sets) = "new game" generalization, not future seasons (D-011, D-017).
5. Prior-test cleanup → 15 games removed after split (precedent removed before split); assignments of other games kept (D-016).
6. Camera/delivery/count confound → done except camera (all `unknown`). Delivery confound found (B13).
7. Metric rule for single-class games/folds → not set by us; table provided; RQ2/RQ3 owners must pre-register.
8. Raw 17-joint ↔ cleaned joints lineage → raw npz untouched in dataset; our outputs keyed by `video_id`/`keypoint_file` with frame index, timestamps, masks.
9. Per-pitch fixed torso scale → was violated by the inherited pipeline (`game_median` fallback); fixed in v6 (`L_fallback: pkh_self`).
10. Event normalization and DTW are *candidates* → bank provides only time-linear 32-point PKH→FS phase. No DTW / alternative alignment produced. If analysts add DTW, the reference must be label-independent and chosen on training games (Notion §3).
11. "Unsmoothed event pose" → features unsmoothed; event detection + ankle-height QC on smoothed coordinates.
12. Actual timestamps → yes, but everything resampled to 30 fps (≈33 ms resolution) (D-010).
13. BR* proxy / FS→BR excluded → consistent (post-FS used only for QC; deny-listed; `available_at` in registry).
14. Feature candidates (raw x/y, area, 2D orientation) → only C9 (8 angles + wrist–pelvis distance), as in the "입력 기본안".
15. Numeric QC locked after development audit → new detailed rules invented (none in plan): D-012–D-015.
16. Retention/class mix (not in plan) → main = 52% of bank (non-exposed), SL 40.0% → 37.7%, 60 fps seasons lose more.
17. Main pitcher chosen by FF/SL support & quality → only Darvish processed; not a team decision; Cole/Ohtani pending.
18. M0b pre-pitch context → PickleBot count/inning/batter side only; outs/runners missing.

## 12. What each downstream role must know

All roles
- Select samples from delivery `pitch_table.csv`. Bank (`fmpt_c9_scalar.csv`, `fmpt_c9_shape.npz`) and `fmpt_c9_analysis_flags.csv` still contain the 245 exposed pitches; join on `video_id` and filter by `include_main` / `split != excluded_prior_test`.
- Shape npz row order = its own `video_id` array (not the scalar csv order). Always index by video_id.
- Inputs = allowlist only; masks are not inputs; `timing_pkh_to_fs_sec` not `_frames`.
- Fit any scaler/PCA/feature selection inside training folds. Units are mixed (deg, torso, s).
- Class balance in main: SL 37.7% (train 36.2%). Use BA; report sensitivity sets.

RQ1/RQ2 (지혜)
- Game-equal weighting is primary (Notion §6); `qc_counts_by_game.csv`, `game_class_support_main.csv`.
- Within-game permutation needs both classes: 90/19/23 games (train/val/test). Pre-register minimum per class.
- B13: stratify or condition on `delivery_style_proxy` (quick/slow/unknown/not_normalized). Proxy = onset→PKH duration threshold `style_split_sec` in s3; unvalidated; "unknown" = onset missing.
- Redundant feature pairs (|r|>0.98 on train) listed in `qc/feature_qc_train.csv` — treat as one signal in FDR families.

Split / RQ3 (창민)
- Current effective split: v2 minus 15 games. Main pitches exist in 112/24/25 games.
- Re-split procedure: §7 above. Must use a new run name because s4 ranges + FS lock depend on the train list (they are fit on train games).
- Model blocks via allowlist `models` column (M1 @FS; M2 @PKH+@FS; M3 +delta; M4 +shape; M5 +timing sec; U summaries). M0b columns: balls, strikes, inning_num, inning_half, batter_side. Do NOT feed `delivery_style_proxy` into M0b (pose-derived).
- Seasons 2016–17 (native 30 fps) vs 2018–23 (native 60 fps) have different QC pass rates; inspect per-season metrics.

Integration (동후)
- Notion locations and rollback ids: §8 item 9 and `docs/notion_added_ids_20261126.json` (90 ids). Nothing committed/pushed to git.


## 13. v7 (2026-11-26 evening) — execution-plan contract (Notion attachment FMPT_agent_execution_plan_20261122.md, T01/T02/T04)
- **Read the execution plan itself** (Notion page 41b911c4-9717-8105-89ac-c8030b6b0254, file blocks; download via getSignedFileUrls and open the signed URL in a browser tab — fetch() from app.notion.com is CORS-blocked). It fixes file names and required columns; earlier deliveries were checked only against the Notion page text and missed them.
- statsapi pitch feed: pulled in the user's browser (statsapi.mlb.com origin, 183 × /api/v1.1/game/{pk}/feed/live, pitcher 506433 only), saved as a blob download; Electron left it as a `.tmp` in Downloads (save dialog never finalized) — staged that file and copied to `data/raw/meta_v2/statsapi/darvish_statsapi_pitch_feed.csv` (17,329 Darvish pitches). Pre-pitch count = count after the previous pitch in the PA; outs/runners/score pre-PA = state after the previous play in the same half-inning (steals within a PA are not reflected).
- Exact join on play_id: 4061/4061, game_pk agree 4061. Label conflicts (PickleBot vs statsapi): FF→SI ×4, ST→SL ×1 → quarantined (D-018).
- `preprocessing/fmpt_plan_contract_prep.py <delivery_v6> <dev.csv> <feed.csv> data/qc/contract_v6` → label_conflicts, coverage_by_pitch, coverage_rule_locked.json, extra_exclusions.csv (45 coverage_fail in bank + 5 label_conflict).
- `fmpt_delivery_package.py` 6th arg = extra exclusion csv (video_id, stage, detail); stages `label_conflict` (after prior_test_exposed) and `coverage_fail` (after kp_nan); both force all include_* False. **Rebuilding an existing delivery folder in place was blocked (overwrite of user files) → always write a new folder** (v7).
- `fmpt_plan_contract.py <config> <bank> <delivery> <feed> <prep>` → `contract/` (T01 manifest family, registry with plan columns, matrices M1–M5/U + uid_order + representation_manifest, structural_checks, roundtrip_32, qc_rules.yaml, availability_audit). Note: the bank csv stores 6 significant digits → delta check uses atol 2e-3. U follows the plan (32-phase summaries), unlike bank `summ_*` (frame summaries).
- v7 reruns: contract_extras, feature_qc, context_confound (+ `pitch_context_M0b_full.csv` with statsapi outs/runners/score), alignment_compare, affine_compare — all into the v7 folder.
- FS video review (T02): sample of 60 random (30/30) + 20 risk, label-blind (`data/qc/fs_video_review_v7/review_blind.json`; key with classes in `review_sample_key.csv` — do not open before reviewing). Video time = keypoint timestamps (checked by overlaying ankles on R01). AI reading on the CF broadcast view could not localise contact within ±2 frames → not used. Human tool: `contract/fs_video_review/fs_review_tool.html` (localStorage progress, CSV export) → `preprocessing/fmpt_fs_review_eval.py`. Until then FS reliability = "not video-validated".
- Main v7: FF 950 / SL 578; train 666/378, val 148/104, test 136/96; 161 games (both classes 90/19/23).
- FS video review DONE (2026-11-26 18:17, reviewer 염준호, 1 person, label-blind): readable 47/80 (33 not_visible, 18 of them fs_ankle_high). Main (QC-passed) pitches: 20/21 within ±2 frames (FF 13/14, SL 7/7), median diff +1 frame (auto later; plant vs contact). QC-excluded pitches: 24/26 wrong (fs_late auto +3..+4 frames; fs_early −10..+12). Raw auto FS without QC: 58%. Results in `contract/fs_video_review/event_review*.{csv,json}`; key unblinded after review. Note `review_sample_key.csv` has NaN final_stage for the risk rows (pandas groupby.apply dropped the column) — eval output was re-merged with pitch_table; use `event_review.csv`, not the key, for stages.
