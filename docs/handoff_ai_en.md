# AI Agent Handoff — 2D Pitching Pose Time-Series Pipeline (v2, game-level affine variant)

Audience: AI coding agents working for other team members.
Scope: data preprocessing and feature engineering only (stages 1–8 + label join + RQ3 input builder + verification tools). RQ1–RQ3 analyses and models are out of scope.
Dataset: Gerrit Cole (RHP), 6,131 broadcast clips, Baseball Savant 2016–2023. **Analysis scope is RHP only** (LHP code paths exist but are out of scope).
Last updated: 2026-11-07 (v2 aligned with the team design docs + game-level affine camera calibration, method S). Human research log: `docs/handoff_human_ko.md` (Korean). Decision records: `docs/decisions/D01–D07` (Korean). Name/file maps: `docs/mapping_tables.md`.

Read §0, §1, §3, §11 before touching anything.

---

## 0. What v2 changed (2026-11-06; affine applied 2026-11-07)

The team design docs (`project_design.md`, `project_design_detailed.md`, `AI_HANDOFF_project_design.md`, `team_execution_checklist.md`) were compared against this pipeline. Outcome:

| Item | Change | Where |
|---|---|---|
| A1 game grouping | `game_id` = **`game_pk`** (was date proxy). Verified 1:1 with dates (227 games) → identical grouping, results unchanged. `group_source` column | `prepare_inputs.py`, `io_adapters.load_manifest`, config |
| A2 pitch unit | `pitch_uid` carried through all tables (all 6,131 unique → 1 video per pitch) | same |
| A3 proxy naming | `trunk_tilt_deg`→`proj_trunk_tilt_deg`, `sep_lag_ms`→`proj_sep_lag_ms`, `release_throw_wrist_*`→`wrist_at_brproxy_*`, `<f>@br`→`<f>@br_proxy`; `s4_events.br_definition` | `s8_features.py`, `s4_events.py` |
| A5 raw linkage | `raw_sha256`, `raw_version` per clip in `data/raw/manifest_ids.csv` | `prepare_inputs.py` |
| A6 lineage test | round-trip acceptance test, 11 checks | `verify_lineage.py` |
| A7 per-feature masks | `valid_mask`, `interp_mask`, `timestamps_sec`, `frame_indices` in `features_ts.npz` | `s8_features.py` |
| A8 alignment comparison | DBA vs event-piecewise vs global linear | `compare_alignment.py`, D04 |
| B1 camera | **game-level affine S applied** (team plan); `pose.npz` stores `A` (calibrated), `A_uncal`, per-clip `affine`/`affine_applied`, `affine_method="S"`, `coord_stream="A"`. Split-half validation still fails (S: +45% between-game spread at non-anchor events) — §3.3, D01 | `s3_normalize.py` (`Affine`), `ts_common`, D01 |
| B2 scale | fixed torso scale kept; 14 Osawa per-frame-denominator variants added (`osawa_*`) | `s8_features.py`, D02 |
| B3 DBA | path QC columns; documented length inheritance | `s7_dba_align.py`, D03 |
| C1 template scope | `make_template()`, `align_clips()`, `select_members()`, `stage7.member_ids_file` | `s7_dba_align.py` |
| C2 RQ3 inputs | S/U/T/Q + prefix DTW (P) per cutoff, scope-labelled; nothing dropped | `rq3_inputs.py`, D06 |
| C3 timing resolution | native-60fps helper run compared once (D07); **off in the main run (30 fps unification)**, optional via `stage8.native_events_run` | `config_gerrit_cole_native60.yaml`, D07 |
| C4 smoothing variant | `xy_unsmoothed` in clean; `features_ts_nosmooth.npz` | `s2_clean.py`, `s8_features.py`, D07 |
| D1 registry | `feature_dictionary.csv` now has 27 columns (definition + scope + empty result columns); 391 rows | `s8_features.build_dictionary` |
| D2 new candidates | G04, G06, T02, T03 (sd/range/path length), Q01 (bone-length CV), shank lengths | `s8_features.py` |
| D3 labels | `data/labels/labels_context.csv` (13-zone etc.), audits | `prepare_inputs.py` |
| E1–E4 tempo | time map `time_at_template`, `tmap_*_ms`, `warp_dev_*`; `warp_ratio_*` demoted to QC | `s8_features.py`, D07 |
| Labels/IDs input | keypoints stay **v1** (`GerritCole.zip`); v2 manifest used for IDs only | D05 |

Output run: `data/runs/gerrit_cole_v2_affine/` (file/key reference: `docs/results_README.md`). The previous run `data/runs/gerrit_cole/` and all pre-generalization legacy folders were deleted on 2026-11-06 with the lead's confirmation. Regression results against them are recorded in §7.2. An uncalibrated sibling run (`gerrit_cole_v2`, `affine_method: none`) exists in the separate `TimeSeriesProject_v2` delivery; stages 1, 2, 4 are byte-identical to this run (§7.7).

---

## 1. Ground rules for agents (from the project lead)

1. **Directory layout:**
   - documents → `docs/` (decision records → `docs/decisions/`)
   - data → `data/` (raw inputs `data/raw/`, v2 metadata copies `data/raw/meta_v2/`, labels `data/labels/`, pipeline outputs `data/runs/<dataset>/`)
   - code, dataset config YAMLs and `run_all.sh` → `preprocessing/` (top level holds only `data/`, `docs/`, `preprocessing/`). `config.ROOT` = parent of `preprocessing/`; data paths in configs resolve against it, config file names resolve cwd → `preprocessing/` → root, so scripts run from any folder
   - your scratch/check scripts and temp outputs → `dummy/` (keep it tidy; logs in `dummy/logs/`; delete test outputs when done)
2. **Never modify or delete existing files without explicit human confirmation.** This includes overwriting `data/runs/<dataset>/` by rerunning stages. Adding new files in the right place is fine. Prefer a new `dataset.name` for experimental reruns.
3. **Language:** human-facing docs and code comments/docstrings in Korean, keeping technical terms and identifiers in English. Agent-facing handoff docs in English.
4. **Research commitments (do not contradict without the team):**
   - **2D only**, no 3D reconstruction/lifting. Name 2D proxies as proxies (`proj_*`, `*_brproxy`). Never name a feature "release point", "hip–shoulder separation", "MER", "trunk rotation".
   - **Overlap is not consistency.** Tempo is kept separately (event durations on original timestamps; time map).
   - **RQ2 at individual-pitch level** (not one template per zone).
   - **Camera:** `A` is game-level affine calibrated (method S) per the team plan, **but the calibration failed its pre-registered split-half validation**. Never write "camera differences were removed". Keep the analysis-design controls too (within-game comparison, game-equal weighting, game_pk splits) and check between-game conclusions on `A_uncal`.
   - **Game unit = `game_pk`; pitch unit = `pitch_uid`.**
   - **RQ3 is retrospective pre-release**: events are found with the full clip. Never feed full-clip DTW path prefixes as "pre-release" inputs; use `rq3_inputs.py` (prefix DTW) and label scopes.
   - **Labels are kept out of pose feature files.** Zone/result-derived values must never become model inputs.

---

## 2. Architecture

```
preprocessing/ (all code below)
config.py                  CODE_DIR, ROOT, DEFAULTS + load_config(yaml/json) + frames(sec,fps) + odd_window(sec,fps)
config_gerrit_cole.yaml    main dataset config (name: gerrit_cole_v2_affine, stage3.affine_method: S)
config_gerrit_cole_native60.yaml   OPTIONAL helper run: 60fps clips only, target_fps 60, stages 1,2,4 (C3). Not used by the main run
run_all.sh                 one-shot: (prepare_inputs if needed) → stages 1–8 → rq3_inputs → verify_lineage → compare_alignment → export_compact
prepare_inputs.py          builds data/raw/manifest_ids.csv (v1 manifest + v2 IDs + pitch fix + sha256) and data/labels/*
skeletons.py               keypoint formats → ANAT12 (l/r) → ROLE_JOINTS (throw/glove/lead/back)
io_adapters.py             load_manifest(cfg) → standardized DataFrame; read_clip(cfg,row) → canonical clip
ts_common.py               run_paths, JOINT_GROUPS, phase_labels, pack/unpack, save/load_pose, load_features_ts,
                           load_aligned, pmap, fill_nan_time, dtw_subseq, dtw_symmetric_assoc, map_event_to_ref,
                           AFFINE_METHOD, affine_method(cfg), coord_stream(cfg), apply_affine, normalize_px (px → A incl. affine)
s1_select.py … s8_features.py   each exposes run(cfg); CLI: python sN_*.py <config.yaml>
run_pipeline.py            python preprocessing/run_pipeline.py <config.yaml> [--from N | --only N ...]; order 1,2,4,3,5,6,7,8
rq3_inputs.py              python preprocessing/rq3_inputs.py <config.yaml> [--template-ids <csv>]   (after stage 8)
verify_lineage.py          python preprocessing/verify_lineage.py <config.yaml> [n_games]             (after stage 8)
compare_alignment.py       python preprocessing/compare_alignment.py <config.yaml>                    (after stage 8)
export_compact.py          compact shareable pose (pose_compact.npz) + loader
rebuild_features.py        rebuild large feature arrays from pose_compact.npz (no clean/ needed; skips the nosmooth variant)
restore_package.py         rebuild the original tree from transferred pieces (_transfer/: zips + *.partNNofMM.npz)
dummy/pack_transfer.py     internal: split the project into ≤29.5 MB pieces for chat delivery (see docs/delivery_guide.md)
dummy/test_generalization.py   synthetic LHP / multi-pitcher / format tests
```

**Full rebuild order:**
`bash preprocessing/run_all.sh` (≈5 min on 2 cores). It runs `prepare_inputs.py` only if `data/raw/manifest_ids.csv` is missing, then stages 1–8, `rq3_inputs.py`, `verify_lineage.py`, `compare_alignment.py`, `export_compact.py`. The current `data/runs/gerrit_cole_v2_affine/` was produced by exactly this script from an empty run folder.
Everything is 30 fps. The main config sets `stage8.native_events_run: null`, so there are no `*_native` columns. If you set it, the helper run must exist or stage 8 raises.

Workers are `ProcessPoolExecutor`; `TS_WORKERS=1` for sequential debugging.

### 2.1 Run folder `data/runs/<name>/` (`dataset.output_root` overrides `data/runs`)
| File | Stage | Content |
|---|---|---|
| `s1_selection.csv` | 1 | manifest rows + standardized cols (`pitch_uid`, `group_source`, …) + metrics + `keep`, `analysis_set`, `exclude_reasons`, `view_unverified` |
| `clean/<vid>.npz` | 2 | `xy` (T,12,2) cleaned px y-down; `xy_raw` resampled raw; **`xy_unsmoothed`** (steps 2-1..2-4, before SG); `sc`; `valid`, `interpolated`, `removed_reason`, `frame_keep`, `timestamps_sec`, `frame_indices`, `fps`, `fps_native`, `resample_method`, `torso_px`, `throws`, `joint_names` |
| `s2_summary.csv` | 2 | per-clip cleaning stats |
| `s4_events.csv`, `s4_interval_ranges.csv` | 4 | events + validity flags (+ `pitch_uid`, `group_source`, `br_definition`); ranges per group |
| `pose.npz`, `s3_summary.csv` | 3 | normalized coordinates (§3.3), `A_uncal`, `affine`, `affine_applied`, `affine_method`, `coord_stream` |
| `s3_game_calibration.csv`, `s3_validation.csv`, `s3_method_score.json` | 3 | per-(analysis_set, game) affine (applied, singular values, anisotropy, det, matrix); split-half validation of S/SH/M/MH |
| `s5_ref_align/` | 5 | `ref_info.csv`, `ref_summary.csv`, `ref_path.npz` |
| `quality/` | 6 | `noise_floor_by_pitch.csv`, `noise_floor_summary.csv`, `conf_by_phase.csv` |
| `alignment_dba/` | 7 | `templates.npz`, `template_info.csv` (+`fit_scope`), `dba_path.npz`, `dba_summary.csv` (+ path QC), `dba_compare.csv`, `dba_check_<pitcher>.png` |
| `features/` | 8 | `features_ts.npz` (+ masks), `features_ts_nosmooth.npz`, `features_aligned_dba.npz` (+ `time_at_template`), `features_release_window.npz`, `features_scalar.csv`, `feature_dictionary.csv`, `features_check.png` |
| `features/rq3_inputs/<scope>/` | rq3 | `cutoff_<ev>/{S,U,T}.csv, Q.npz, P_prefix_dtw.csv`, `rq3_inputs_dictionary.csv`, `rq3_log.txt`; `<scope>` = `all_data` or `training_only` |
| `lineage_check/` | verify | `acceptance_log.csv`, `acceptance_summary.txt` |
| `alignment_compare/` | compare | `sd_by_phase.csv`, `sd_profile_corr.csv`, `phase_rank.csv`, `event_error.csv`, `event_error_by_pitch.csv`, `alignment_compare.png`, `compare_log.txt` |
| `s*_log.txt` | all | stage logs |

### 2.2 Inputs and labels
| File | Content |
|---|---|
| `data/raw/manifest.csv` | v1 manifest (67 cols). **Do not edit.** |
| `data/raw/keypoints/*.npz` | v1 keypoints (COCO-17, `segment_selection_method = auto`) |
| `data/raw/meta_v2/manifest_v2_full.csv` | v2 manifest (132 cols). Its QC columns describe **v2** keypoints → do not apply to v1 |
| `data/raw/meta_v2/candidate_manifest.csv` | labels/context source (62 cols) |
| `data/raw/manifest_ids.csv` | **pipeline manifest**: v1 + `pitch_uid, video_asset_id, game_pk, pitcher_mlbam_id, at_bat_number, pitch_number`, `group_source`, `pitch` (corrected), `pitch_v1`, `raw_sha256`, `raw_version` |
| `data/labels/labels_context.csv` | per clip: `zone_source_raw`, `zone_scheme`, `zone_id` (0–12), `outside`, `zone_x_center/y_center` (inner only, NaN outside), `zone_dir`, `pitch_result_source`, `balls`, `strikes`, `outs_when_up`, `count_available`, `count_evidence`, `stand`, `p_throws`, `inning`, `inning_topbot`, `batter_mlbam_id`, provenance |
| `data/labels/label_audit_by_game.csv`, `label_audit.txt` | (pitch_type, game_pk) × zone_id counts; summary |

**Zone mapping:** Savant zones (catcher's view), with inner zones 1–9 as a 3×3 grid (1 upper-left … 9 lower-right) and outer zones 11 UL, 12 UR, 13 LL, 14 LR. The analysis `zone_id` maps raw 1–9 to 0–8 and raw 11–14 to 9–12. Inner centres are `x = (zid%3 − 1)·2/3` and `y = (1 − zid//3)·2/3` in a strike zone normalized to [−1,1]² (y up). These are category representatives, **not ball coordinates**. Outer zones get only a direction and `outside=1`.

---

## 3. Data model and conventions (most bugs come from here)

### 3.1 Input adaptation (`io_adapters`)
- **Manifest standardization:** `load_manifest` adds `video_id`, **`pitch_uid`** (falls back to `video_id`), `file`, `pitcher_id`, `throws`, `pitch_type`, `game_id`, **`group_source`** (= the configured game column name, e.g. `game_pk`; `date_proxy` if falling back to date; `single_game` otherwise), `date`, `season`, `fps_manifest`, `image_width`, `image_height`. Original columns are kept for queries.
- **Canonical clip** (`read_clip`): `kp` (T,12,2) role order, **pixels, y down**; `sc`; `t` seconds; `fi`; `box`; `cut`; `fps`; `box_from_keypoints`. Supports npz/csv/json/custom readers and coco17/halpe26/mediapipe33/openpose25/h36m17/custom formats (see `config.py` comments).
- `stage1.include_query` (new) filters manifest rows **before** anything else (used by the native-60fps helper run: `fps > 45`).

### 3.2 Role joints (RHP)
- `ROLE_JOINTS = [glove_shoulder, throw_shoulder, glove_elbow, throw_elbow, glove_wrist, throw_wrist, lead_hip, back_hip, lead_knee, back_knee, lead_ankle, back_ankle]`
- RHP: throw/back = right, glove/lead = left. Design-doc abbreviations: `RS = throw_shoulder`, `RH = back_hip`, `LK = lead_knee`, etc. (`docs/mapping_tables.md` §1).
- `ts_common.JOINT_GROUPS`: throwing_arm, glove_arm, trunk, lead_leg, back_leg.

### 3.3 Normalized coordinates `pose.npz` (`tc.load_pose(path)`)
- `A_uncal` (T,12,2) float32: origin = pelvis center at the PKH row (nearest valid within ±`origin_search_frames`), unit = L, **y up**. (LHP x-mirroring exists in code; Cole has `mirrored = False` everywhere.)
- **`A` = `[A_uncal, 1] @ affine`** (game-level affine, method S; design-doc `A`). `affine` (3,2) and `affine_applied` are per clip; non-applied clips (452 / 5,043, groups rejected by the guard) store identity and `A == A_uncal`. Top-level `affine_method="S"`, `coord_stream="A"`. `load_pose` returns `A_uncal`/`affine`/`affine_applied` when present (identity/False defaults otherwise).
- **Affine S fit** (`s3_normalize.Affine`): stance pose per clip = nanmedian of `A_uncal` over [onset − stance_sec, onset]; game mean = equal-weight mean of quick/slow style means (`affine_min_style` 3, else all-pitch mean); template = mean of game means per `analysis_set`; `M` = lstsq(game mean → template) on 12 points; guard: singular values in `affine_scale_range` [0.6, 1.6], anisotropy ≤ `affine_max_aniso` 1.6, ≥ `affine_min_stance` 5 stance clips. Group key `affine_group = [analysis_set, game_id]`. Result: 204/226 groups applied (22 rejected, all anisotropy > 1.6), singular values 0.63–1.29, anisotropy median 1.21 / max 1.57, det 0.63–1.22.
- **Always derive px → A with `tc.normalize_px(xy, r)`** (origin, L, y flip, mirror, then affine). It is used by the stage-8 nosmooth variant and `verify_lineage`.
- Pixel recovery: `x_px = A_uncal_x·L_px + origin_px[0]`, `y_px = origin_px[1] − A_uncal_y·L_px` (RHP); for `A`, first invert the affine.
- **L per pitch:** stance torso median (0.25 s before onset) → (pitcher, game_pk) median → PKH ±0.1 s. `L_source` in `s3_summary.csv`: stance 4,508 / game_median 535. Stage-2 `torso_px` (whole-clip median) is a different quantity used by s4 `leg_lift_amp`, `wrist_peak_speed`.
- Per-frame keys: `A, A_uncal, valid, interpolated, removed_reason (0 ok,1 tracking,2 low_conf,3 outlier,4 orig_nan), frame_keep, timestamps_sec, frame_indices, kp_conf (float16)`. Per-clip: `fps, origin_px, L_px, mirrored, affine, affine_applied`. Frames outside `frame_keep` are all-NaN.

### 3.4 Indices, time and DTW path semantics
- `*_idx` in `s4_events.csv` = **row index** in per-clip arrays (clean, pose, `features_ts`). `*_frame` = original video frame. `t_*` = original PTS seconds (not zero-based).
- After decimation by k, `frame_indices` step by k. After interpolation resampling, `frame_indices` = nearest source frame (duplicates possible; `verify_lineage` skips exact reverse mapping for those).
- **DBA path:** `dba_path.npz["path"]` per clip has template length L (77 for Cole). **`path[k]` = row index in that clip's `pose` arrays (full array, including rows outside `frame_keep`)** matched to template point k. Non-decreasing, steps 0..`maxstep` (3), no two consecutive 0-steps. Ends lie inside `frame_keep`.
- **Time map:** `tau[k] = timestamps_sec[path[k]]` (seconds on the original clip clock). Precomputed as `features_aligned_dba.npz["time_at_template"]` (pack_concat, same layout as `X`).
- All time parameters are seconds, converted per clip with `frames(sec, fps)` / `odd_window`. At target 30 fps: stance 7 rows, interp gap 2, SG 5/5, knee median 7, post-cut drop 3, excursion 5, ok tolerance 5, release window 36 (+1 = 37 rows).

### 3.5 Events (`s4_events.csv`)
- **PKH:** argmax of lead-knee height above pelvis over the **whole clip** (stage-2 torso units). Fails: `no_leg_lift`, `pkh_at_clip_start`.
- **onset (optional):** last pre-PKH frame below base + `onset_frac`·amp, within `onset_max_sec`.
- **BR (= BR\*, a proxy):** argmax of throw-wrist speed in PKH + `br_window_sec` (0.5–1.3 s). Uses post-release frames. **Not a measured ball release** (`br_definition = throw_wrist_speed_peak_proxy`). The v2 manifest's `release_event_frame` is empty for all clips, so BR* could not be validated.
- **FS:** first frame in [PKH + 0.2 s, BR) near the plant position with low ankle speed; fallback `ankle_speed`. Least stable event (see §7.5).
- **slow_motion:** fail if BR − onset > `slowmo_total_sec`.
- **Ranges:** per (pitcher_id, season): median ± 4 × max(1.4826·MAD, 1/60 s) → `ok_*`; `ok_fs = ok_pkh_fs & ok_fs_br`; `step3_target = detected & ok_pkh_br`; `use_release_align`, `use_phase_norm`. These ranges are fit on **all data** (QC flags only).

### 3.6 Phase labels (`tc.phase_labels`)
0 `pre_onset` [0,onset), 1 `windup` [onset,pkh), 2 `stride` [pkh,fs), 3 `arm_action` [fs,br] (release included), 4 `follow_through` (br,end], 9 `unknown` (no onset → pre-PKH 9; FS missing or `ok_fs` False → [pkh,br] 9, ≈10%). Cocking/acceleration merged (MER not observable in 2D; FS→BR ≈ 4 rows at 30 fps).

---

## 4. Stage specs (only what is not obvious from §3)

**Stage 1 (select)** — native fps, before resampling. Metrics `knee_range`, `wrist_peak_speed`, `both_ankles_low`, box stats. Rules: `no_file`, `manifest_rule` (`manifest_exclude`), `no_motion` (below `no_motion_quantile` of the reference distribution per (pitcher_id, fps_group); reference = `reference_filter` clips, exempt), `lower_body_out`, `tiny_box`, `view_outlier` (per (pitcher_id, game_id) ≥ `min_game_n`; horizontal shift alone not excluded). Analysis sets: first matching query. Warns if `pitch_uid` count < clip count.

**Stage 2 (clean)** — resample (decimate on integer ratio ± tol, else linear interpolation) → tracking segment → low-conf removal → spike outlier → short-gap interpolation (`interpolated`) → **`xy_unsmoothed` snapshot** → SG order 2 (arm 5 / body 5 rows at 30 fps).

**Stage 4 (events)** — §3.5. Adds `pitch_uid`, `group_source`, `br_definition`.

**Stage 3 (normalize)** — §3.3. Writes `affine_method`, `affine_applied` to `s3_summary.csv`; `s3_game_calibration.csv`; and (if `affine_validate`) the split-half validation of all four methods (`s3_validation.csv`, `s3_method_score.json`; seed `affine_seed` 0; halves per `game_id`; same criteria as D01).

**Stage 5 (reference DTW)** — per pitcher; reference = shortest `frame_keep` clip among `use_phase_norm & ok_fs & fs present`. Used only as DBA initialization and member selection (`ref_dtw_ok`).

**Stage 6 (quality)** — stance jitter (detrended RMS) as conservative noise floor; per-phase confidence (throw wrist 0.92 → 0.69 in arm_action).

**Stage 7 (DBA)** — refactored into reusable functions:
- `select_members(g, ok, p7, say)`: `ref_dtw_ok` & `member_query` & (optional) `member_ids_file` (CSV with `video_id` or `game_id`); fallback to all `ref_dtw_ok` if < `min_members`.
- `make_template(pose, members, ev, ref_path, cfg, say)` → `(template, tev, hist, chosen)`; init = nanmean of `A[ref_path]`; iterate symmetric-association averaging (band 0.25) with early stopping on member mean asymmetric cost.
- `align_clips(template, pose, ids, cfg)` → `[(path, cost)]`.
- `path_qc(path, maxstep)` → `path_zero_steps`, `path_max_step`, `path_maxstep_jumps` (written to `dba_summary.csv`).
- `template_info.csv` gets `fit_scope` (`all_data` or `restricted:<file>`).
- Cole v2 affine: members 1,592 (main_FF_2022_23 & ref_dtw_ok on calibrated `A`), chosen iteration 2 (cost 0.02065; uncalibrated run 0.01257), events onset **0** / pkh 11 / fs 35 / br 40 (onset at the first template point → the template has no `pre_onset` phase), template length 77 (**inherited from the shortest reference clip**), `dtw_ok` 4,926 / 5,043 (main 1,610 / 1,622), stage-5 `ref_dtw_ok` 4,856. Median 0-steps per path: 26 (of 76 steps).

**Stage 8 (features)** — `compute_ts_features(A, t, min_width)` → 96 columns in `TS_NAMES` order (defined by `SPECS = [(name, required_joints, is_derivative)]`):
- `bc_<joint>_x/y` (24), `pelvis_x/y`, 8 angles, `proj_trunk_tilt_deg`, `trunk_len`, rotation proxies (7), 11 distances (+`lead/back_shank_len`) + `throw_wrist_pelvis_dist`, 8 areas, `wrist_rel_shoulder_x/y`, `throw_wrist_shoulder_dist`, 3 orientations (`proj_shoulder_line_deg`, `proj_hip_line_deg`, `proj_throw_arm_deg`; `atan2(dy,dx)` **wrapped per frame** into `[c−180, c+180)`, `c` = `ORIENT_CENTER` = 250 / 275 / 0, overridable by `stage8.orient_center_deg`), 14 `osawa_*` (per-frame denominator `d(throw_shoulder, back_hip)`), 8 speeds, 5 angular velocities (`angvel_*`, incl. `angvel_proj_trunk_tilt`).
- **Masks** (`feature_masks`): `valid_mask = isfinite(X)`; `interp_mask = any required joint interpolated` (derivative features also check t−1, t+1), restricted to valid. Saved concatenated in `features_ts.npz` with `timestamps_sec`, `frame_indices`, `phase`, `rel_br`, `kp_conf`, `coord_stream`, `version`.
- **Smoothing variant:** `features_ts_nosmooth.npz` = `tc.normalize_px(clean.xy_unsmoothed, r)` (same origin, L **and the same game affine**), same `compute_ts_features`.
- **Aligned:** `features_aligned_dba.npz` = `X[path]` + `pitcher_id`, `phase_matched`, `template_phase`, **`time_at_template`**, `alignment_scope="full"`, `fit_scope="all_data"`. Use `tc.load_aligned` (template lengths may differ per pitcher).
- **Release window:** (N, 37, F) ending at BR*, `anchor="br_proxy"`.
- **Scalar (`features_scalar.csv`, 5 sig. digits, 295 cols):**
  - meta (+`pitch_uid`, `group_source`)
  - `d_*_ms` (30 fps). `d_*_ms_native` only if `stage8.native_events_run` is set (off in the main run)
  - `<f>@{pkh,fs,br_proxy}` for 25 snapshot features
  - `delta_pkh_to_fs_<f>`, `delta_fs_to_br_proxy_<f>`
  - `wrist_at_brproxy_x/y`
  - `peak_*`, `tpeak_*_ms`, `tcross_*_ms`, `proj_sep_lag_ms`
  - phase summaries `<f>_<windup|stride|arm_action>_<mean|min|max|sd|range>`
  - `throw_wrist_path_len_<phase>`
  - `cons_rmse_*`
  - `tmap_<phase>_ms`, `tmap_prerelease_ms`, `warp_dev_<pre-phase>`, `warp_ratio_<phase>`
  - quality: `conf_mean_*`, `interp_frac_*`, `stance_jitter_mean`, `bonelen_cv_*`, `osawa_O03_max_abs_dev`
- **`timing_from_path`:**
  - `tmap_<phase>_ms` = `tau[b] − tau[a]` over template phase boundaries (`b` = last index + 1, capped).
  - `warp_dev_<phase>` = mean over the phase of `(tau[k]−tau[k0])/(tau[k1]−tau[k0]) − (k−k0)/(k1−k0)`, where k0 = template onset (or pkh if onset < 0) and k1 = template br. Positive means the template point is reached later than linear progress.
- **Registry (`feature_dictionary.csv`, `REG_COLS`, 27 cols):** `name, kind, group, definition, joints, unit, reliability_2d, source, source_relationship (direct|indirect|hypothesis|qc|meta), osawa_id, variant_id, version, coordinate_stream, time_axis, available_at, alignment_scope (none|full|prefix), fit_scope (none|all_data …), event_dependency, mask_rule, interpolation_rule, variants_available, qc_result, rq1_result, rq2_result, rq3_result, decision, decision_reason`. The result/decision columns are intentionally empty for RQ owners (except O03 = `exclude_from_model (constant)`). Stage 8 logs scalar columns missing from the dictionary and dictionary names missing from the CSV — both must be "없음".

**RQ3 inputs (`rq3_inputs.py`)** — per cutoff in `rq3.cutoffs` (default `fs`, `br`; FS requires `ok_fs`), using only rows `[first frame_keep row, cutoff]`:
- `S.csv`: `S_<all 96 features>` at the cutoff row, `S_interp_frac`.
- `U.csv`: `U_<f>_<mean|sd|min|max>` for `rq3.summary_feats` (default 24 features), `U_n_frames`.
- `T.csv`: `T_dur_<a>_<b>_ms` for consecutive events up to the cutoff, `T_delta_*`, `T_slope_*` (per second, original time), `T_time_<ev>_to_cutoff_ms`, `T_peak_*`, `T_tpeak_*_ms` over [PKH, cutoff].
- `Q.npz`: `X` (N, W+1, 96), `valid_mask`, `interp_mask`, `t_rel_sec`, `rel_frame` (W = round(`sequence_sec`·target_fps) = 36).
- `P_prefix_dtw.csv`: the template is truncated at its cutoff event index and the clip at its cutoff row, then `dtw_subseq` is run again. Columns: `P_cost`, `P_end_gap_frames`, `P_start_idx`, `P_tmap_<phase>_ms`, `P_warp_dev_<phase>`, `P_cons_rmse_<group>`, `P_too_short`. `P_too_short` is set when the clip prefix has fewer than ⌊(Lc+2)/2⌋+1 rows; asymmetric DTW with no consecutive 0-steps has no path then. This guard fixed an IndexError in backtracking.
- Template: default = stage-7 template (`all_data`). With `--template-ids <csv>` (`game_id` or `video_id` column), it is rebuilt via `s7.select_members` (same `member_query`) + `s7.make_template` → output under `training_only/`.
- Cole: FS cutoff 4,517 clips, BR cutoff 5,043. A test with half the games as "training" gave 810 members; P values correlate 0.97–0.999 with `all_data` (test output deleted after the check).

---

## 5. Config cheat sheet (`config.py` DEFAULTS; all times in seconds)
- `dataset`: name, output_root, raw_dir, manifest, manifest_columns{video_id, **pitch_uid**, file, pitcher_id, throws, pitch_type, game_id, date, season, fps, image_width, image_height}, default_pitcher_id, default_throws, throws_regex, image_*_default, file_format, custom_reader, npz_fields, csv, keypoint_format, joint_index_override, coord_units, y_axis, score_missing_value
- `stage1`: **include_query**, manifest_exclude, reference_filter, reference_exempt, conf_thr, no_motion_quantile, view_cy_frac, view_logh, min_game_n, tiny_box_frac, ankles_low, bottom_cut, analysis_sets
- `stage2`: **target_fps (required)**, integer_ratio_tol, conf_thr, outlier_torso, jump_frac, size_ratio, size_jump_center_frac, cut_thr, excursion_max_sec, post_cut_drop_sec, segment_full_dur_sec, knee_median_sec, interp_max_gap_sec, sg_arm_sec, sg_body_sec, sg_min_window
- `stage4`: min_leg_lift, pkh_start_margin_sec, post_pkh_base_sec, onset_*, br_window_sec, fs_*, stance_sec, stance_valid_frac, slowmo_total_sec, range_k, range_group_by, range_min_sd_sec, release_align_min_sec, wrist_check_sec
- `stage3`: origin_search_frames, style_split_sec, L_dev, mirror_lefty, **affine_method** (none|S|SH|M|MH; this project S), affine_group, affine_min_stance, affine_min_style, affine_scale_range, affine_max_aniso, affine_validate, affine_seed
- `stage5`: maxstep, ok_tol_sec, ok_cost_quantile; `stage6`: stance_sec
- `stage7`: member_query, **member_ids_file**, min_members, max_iter, tol, patience, band
- `stage8`: release_window_sec, min_width, rotation_cross, **native_events_run**
- **`rq3`**: cutoffs, sequence_sec, summary_feats, template_ids_file

---

## 6. Name changes

### 6.1 v1 run (`data/runs/gerrit_cole`) → v2 runs (`data/runs/gerrit_cole_v2[_affine]`)
- `trunk_tilt_deg` → `proj_trunk_tilt_deg` (and in snapshot/phase-summary names); `angvel_trunk_tilt` → `angvel_proj_trunk_tilt`
- `<f>@br` → `<f>@br_proxy`; `release_throw_wrist_x/y` → `wrist_at_brproxy_x/y`; `sep_lag_ms` → `proj_sep_lag_ms`
- DISTS gained `lead_shank_len`, `back_shank_len` → **TS column positions shifted**. Always index by `feature_names`.
- `s4_events.csv` keeps `br_idx`, `t_br`, `d_fs_br_ms`, … (compatibility), adds `br_definition`.
- (The regression script that implemented this mapping was deleted with the v1 run.)

### 6.2 Legacy (pre-generalization) → role names
r/l → throw/glove (arms), back/lead (legs); `r_trunk_area` → `back_trunk_area`; `pitch`/`date`/`s5_dtw_ok` → `pitch_type`/`game_id`/`ref_dtw_ok`. (legacy mapping script deleted).

---

## 7. Verification results

### 7.1 Lineage acceptance test (`verify_lineage.py`, seed 7)
32 pitches from 16 games, across all 4 analysis sets. All **11 checks pass**: `raw_hash`, `clean_frames`, `clean_xy_raw` (≤1e-3 px), `pose_time`, `pose_A` (≤1e-5 torso; recomputed with `normalize_px`, i.e. including the game affine), `events`, `path_valid`, `aligned_features`, `time_map`, `reverse_to_raw`, `features_recompute` (≤1e-4).

### 7.2 Regression v2 vs v1 (run before the v1 run was deleted)
- Stage-1 `keep` identical. 3 clips moved `main_FF_2022_23` → `extension_60fps` (pitch FF→SI).
- Events identical (all `*_idx`). Uncalibrated coordinates identical (max diff 0) for all 5,043 (now stored as `A_uncal`).
- All 74 v1 time-series features identical under renaming (max diff 0).
- Scalar: 169 compared; only template-dependent columns differ (`cons_rmse_*` max |Δ| ≤ 0.089 torso, `warp_ratio_*` ≤ 0.17) because the template lost 3 members.

### 7.3 Alignment comparison (`compare_alignment.py`, D04)
1,486 main_FF clips (dtw_ok, onset & FS valid), same template axis.
Numbers below are on calibrated `A` (template events 0/11/35/40).
- **Event mapping within ±2 frames:**
  - DBA: PKH 99.5%, FS 94.3%, BR 99.1%
  - piecewise: 100% by construction
  - global linear: PKH 79.2% (median 2, p90 3 frames)
- **Phase ranking of between-pitch SD (pre-release):** identical across the three methods for 6 of 8 features. It differs for `lead_knee_angle` (piecewise only) and `bc_throw_wrist_x` (DBA only; windup ≈ stride). On uncalibrated coordinates the two sensitive features were `bc_throw_wrist_y` and `spd_throw_wrist` instead → alignment sensitivity itself depends on calibration.
- **SD-profile correlation vs DBA (pre-release):** piecewise 0.43–0.92, linear 0.54–0.95 (lowest: lead_knee_angle 0.43/0.63, proj_trunk_tilt 0.67/0.54).
- **SD magnitudes:** DBA is mostly the smallest (piecewise/DBA ratios 0.8–1.6). Treat DBA-axis variance as a conservative lower estimate.

### 7.4 Native-fps timing (D07)
Main_FF, 30 fps vs native 60 fps events (one-off comparison; the native columns are **not** in the main 30 fps output):

| Interval | Median abs diff | Correlation | Note |
|---|---|---|---|
| onset→PKH | 16.7 ms | 0.975 | |
| PKH→FS | 16.7 ms | 0.84 | FS lands ≈ half a frame earlier at 60 fps |
| FS→BR | 16.7 ms | **0.38** | between-pitch SD 46 → 36 ms |
| PKH→BR | 16.7 ms | 0.937 | |

The FS→BR interval at 30 fps is dominated by quantization and FS-detection noise.

Time map vs event durations:
- `tmap_prerelease_ms` vs `d_onset_br_ms`: r = 0.948 (uncalibrated 0.956).
- `tmap_stride_ms` vs `d_pkh_fs_ms`: 0.771 (uncalibrated 0.659).
- `tmap_arm_action_ms` vs `d_fs_br_ms`: −0.01 (uncalibrated −0.04). The template arm_action is only 5 points, so DTW traverses it nearly 1:1.

### 7.5 Smoothing sensitivity (D07)
Main_FF, smoothed vs unsmoothed:

| Feature | Median abs diff | p95 abs diff | Feature SD |
|---|---|---|---|
| `lead_knee_angle` | 0.28° | 2.0° | 29.7° |
| `throw_elbow_angle` | 0.8° | 13.8° | 43° |
| `angvel_throw_elbow` | 15.7°/s | **284°/s** | 375°/s |

Derivative features are smoothing-sensitive.

### 7.6 Other checks
- O03 max |value − 1| = 0.
- Bone-length CV (main_FF, pre-release medians, calibrated `A`): throw forearm 0.227, lead thigh 0.160, back shank 0.153, throw upper arm 0.140, back thigh 0.084, lead shank 0.094 (uncalibrated: 0.218 / 0.156 / 0.150 / 0.134 / 0.081 / 0.087).
- Orientation wrap-edge shares re-checked on calibrated `A` (|x − c| > 165°, all frames): shoulder 0.23%, hip 0.08%, throw arm 0.71% (uncalibrated 0.22 / 0.08 / 0.63%) → `ORIENT_CENTER` kept.
- Earlier: synthetic generalization tests (LHP mirror, multi-pitcher, 45 fps MediaPipe CSV, readers) passed. Release-frame snapshot features are frame-phase sensitive (45→30 fps: `throw_elbow_angle@br` median |Δ| 27°).

### 7.7 Calibrated vs uncalibrated run (2026-11-07)
- `s1_selection.csv`, `s2_summary.csv`, `s4_events.csv` byte-identical; `clean/*.npz` `xy` identical.
- Stage 3 with `affine_method: none` and the new code reproduced the uncalibrated run's `pose.npz` exactly (all keys).
- Split-half (v2, game_pk): S held-out between −0.449 (reduction; i.e. +45%), all keys −0.473, worst −1.556, within 0.030; SH −0.292/−0.270/−0.562; M +0.092/+0.019/−0.430; MH +0.070/+0.007/−0.361 → none pass. Old pipeline (date grouping) gave S −0.452.
- `features_scalar.csv`: 265 of 278 numeric columns change; 13 coordinate-free columns identical. E.g. `lead_knee_angle@fs` median |Δ| 1.6° (SD 9.0°), `throw_elbow_angle@br_proxy` 3.3° (SD 42°).
- Lineage 11/11 pass.

---

## 8. Decision log (choice → why → tradeoff). Full records: `docs/decisions/`.
| Decision | Why | Tradeoff |
|---|---|---|
| D01 game-level affine S applied (`A` calibrated, `A_uncal` kept) | team plan (design-doc default: calibrated `A` as the main stream); S = stance anchor = design-doc primary candidate; M/MH use BR* (RQ3 leakage, can erase real motion differences) | **fails** split-half criteria (S: +45% between-game spread at non-anchor events, worst +156%); transductive per-game fit; 452 clips uncalibrated. Report with `A_uncal` sensitivity |
| D02 fixed torso scale; Osawa per-frame as `osawa_*` | per-frame denominators inject projection/rotation changes and estimation noise | two parallel definitions; use names carefully |
| D03 DBA template | removes single-clip bias; better event agreement | length 77 inherited from shortest clip; ~26 zero-steps/path; `all_data` scope |
| D04 keep DBA, report robustness | most conclusions robust; DBA matches events without anchors | some phase rankings/curves alignment-sensitive |
| D05 keep v1 keypoints, join v2 IDs | coordinates practically identical; v2 only changed segment selection | v2 QC columns unusable; teammates on v2 keypoints may get different segments |
| D06 build all RQ3 inputs, label scope | RQ3 owner decides | users must filter by scope |
| Orientation features wrapped into fixed windows (not unwrapped) | unwrap splits clips by ±360° when line length ≈ 0; edges at rarest directions incl. event frames | centres are Cole/CF-camera specific constants |
| D07 event durations primary tempo; time map secondary; warp_ratio QC; native-60 durations | DTW zero-steps distort frame ratios; short-interval quantization | native only for ~60 fps clips (3,834) |
| Earlier: role joints, seconds-based params, decimate-or-interpolate, spike-only outliers, BR before FS, group-wise robust ranges, symmetric DBA + early stopping, slow-motion rule in stage 4, 1.2 s release window | see `docs/handoff_human_ko.md` §3–5 | |

---

## 9. Extending
- **New feature:** add to `SPECS`/`compute_ts_features` (time series) or `one()` (scalar) **and** `build_dictionary()`; set `source_relationship`, `available_at`, `alignment_scope`, `fit_scope`. Stage 8 logs mismatches. `rq3_inputs.py` and `verify_lineage.py` depend on `TS_NAMES` — rerun stage 8 first.
- **Training-only template (RQ3):** `python preprocessing/rq3_inputs.py config_gerrit_cole.yaml --template-ids <train_games.csv>` (column `game_id` = game_pk). For a training-only stage-7 run, set `stage7.member_ids_file` in a **new config with a new `dataset.name`** (do not overwrite the main run).
- **Switch to v2 keypoints:** set `raw_dir`/`manifest` to the v2 data, update `RAW_VERSION` in `prepare_inputs.py`, new `dataset.name`, full rerun, then rerun `verify_lineage.py`.
- **New camera view / pitcher:** check role/mirroring, `tcross_*` NaN rates, `proj_trunk_tilt_deg` signs, `stage8.rotation_cross`.

---

## 10. Open tasks
1. **Share D01 outcome with the lead:** calibration applied per plan but validation fails. Optional: training-games-only affine template for strict RQ3 evaluation (not implemented); similarity-transform (rotation + uniform scale) variant.
2. **RQ3 split** (owner: 창민) → then `rq3_inputs.py --template-ids` → `training_only` inputs.
3. Later candidates: G07 bilateral asymmetry, G08 signed area, T05 phase time ratio. T08 coordination is handed to the RQ1 owner (needs hypotheses).
4. Optional: template-length sensitivity (e.g. median length), multiple DBA initializations.
5. Housekeeping: done 2026-11-06 (legacy folders and the v1 run deleted with confirmation; see `docs/README.md`).

## 11. Pitfalls checklist
1. Row index (`*_idx`, `path[k]`) vs video frame (`*_frame`); `path[k]` indexes the **full** pose array, not the `frame_keep` subset.
2. `A` is game-level affine calibrated (S), y up — but the calibration failed validation. Never call it "camera-corrected" without that caveat; check conclusions on `A_uncal`. Never mix arrays across the calibrated and uncalibrated runs (templates, paths, phases differ).
3. BR = BR* proxy; events use the full clip → RQ3 is retrospective. Do not slice full-clip DTW outputs as pre-release inputs.
4. `fit_scope = all_data` features (`cons_rmse_*`, `tmap_*`, `warp_*`, `dtw_ok`, `ok_*` ranges) include evaluation games. **All coordinate features also depend on the per-game affine fitted with all games** (`fit_scope = per_game affine S (transductive)`).
5. `warp_ratio_*` is QC (zero-step artifacts), not tempo. Tempo = `d_*_ms` (30 fps, ±33 ms; FS→BR* is resolution-sensitive).
6. `features_ts.npz` column order changed in v2. Index by name.
7. Split by `game_id` (= game_pk); count pitches by `pitch_uid`.
8. Labels live in `data/labels/labels_context.csv`. Never merge zone/result columns into model inputs. Counts are missing for 32.5%; runners/score are empty.
9. `pitch_result_source` (Ball / Called Strike only) is a different outcome from zone in/out, and the sample contains only taken pitches.
10. v2 manifest QC columns describe v2 keypoints. Do not use them with v1 keypoints.
11. Rerunning a stage overwrites the run folder. Get confirmation. Rerun downstream stages after upstream changes. If you enable `native_events_run`, run the helper first.
12. `features_scalar.csv` has 5 significant digits. Use NPZ for exact comparisons.
13. pandas ≥ 3 string dtype: use `pd.api.types`, not `dtype == object`. Never save object arrays to npz.
14. Phase code 9 ≈ 10% (FS not trusted); filter `ok_fs` for phase work.
15. Orientation features are **not unwrapped**. Per-clip unwrapping was tried and failed: when the shoulder/hip line passes through zero on-screen length during rotation, unwrap miscounts the turn and clips split by ±360° (e.g. shoulder line at BR* spread −350…+385). Anchoring at PKH fixed PKH values but not later events. Final design: per-frame wrap into a fixed window whose edge is the rarest direction. The edge was chosen by a 5° search minimizing the max share within ±15° of the edge, over all pre-release frames and over PKH/FS/BR* frames separately: shoulder edge 70° (≤0.04%), hip 95° (0%), throwing arm 180° (≤0.67%). The first attempt used overall frames only (throw-arm edge 355°) and put 17% of BR* frames within 20° of the edge, so the event frames matter. **For another camera or pitcher, recompute the centres.** Values can exceed 360 or go below 0 by design (window, not [0,360)).
16. SG smoothing is centred (±2 rows), so the last ≈2 rows before a cutoff contain post-cutoff information. Check with `features_ts_nosmooth.npz` if critical.
17. The prefix-DTW `P_too_short` flag marks clips whose prefix cannot be aligned (no path exists).
