# AI Handoff — FMPT preprocessing & feature engineering: how we work (2026-12-07)

Read this first in a new session. It explains **how** the work is done: pipeline, folder layout, and doc style.
For **what** each delivery holds, read the per-delivery handoffs:
- `handoff_fmpt_darvish_v9_ai_en.md`
- `handoff_fmpt_darvish_v10_st_vs_sl_ai_en.md`
- `handoff_fmpt_cueto_v2_ai_en.md`

Human (Korean) version: `handoff_fmpt_workflow_ko.md`. This file supersedes `handoff_fmpt_role_ai_en.md` (11/25) for workflow matters.

## 0. Starting a new session

- **The workspace is probably empty.** Everything final lives on the user's PC (Windows, device `duawnsgh`, OneDrive desktop):
  - `바탕 화면\다르빗슈\fmpt_darvish_v10_st_vs_sl\`
  - `바탕 화면\johnny_cueto\fmpt_cueto_v2\`
  - Older material: `바탕 화면\다르빗\fmpt_darvish_v9\` (old device), `바탕 화면\쿠에토\` (original Cueto extraction).
- If the PC is not reachable, ask the user to open this chat in the Claude desktop app and add the folder.
- **Restore** by staging the PC folder into `/home/claude/<project>/` with the same relative paths. Each PC folder is a project root containing `data/ docs/ preprocessing/`.
- **Move the env file.** It sits in `preprocessing/` (`darvish_v9_env.sh` / `cueto_env.sh`), but the runners `source dummy/<env>.sh`.
- **Runner dependencies outside the folder** (all small, copy them in):
  - Both runners read `data/delivery/yu_darvish_fmpt_v8_final/features/fmpt_c9_registry_extras.csv`. Darvish also reads `.../fml_prior_test_games_darvish.csv` from the v8 folder.
  - The Cueto runner copies `data/delivery/yu_darvish_fmpt_v9_final/ff_vs_sl/contract/reader_example.py`.
  - The same files exist inside every newer delivery (`features/`, the delivery root, `contract/`), so recreate those paths from there.
- **`clean/` folders were NOT copied to the PC** (only `pose.npz` + s1–s4 csv/logs).
  - The feature bank reads `runs/<run>/clean/<id>.npz`, so a new bank (new class pair) needs `clean/` first.
  - To get it, re-run stage 2 from the raw keypoints. These are in the original extraction folders, or in the v9 team zip part1c for Darvish.
  - Stages 1/2/4/3 are deterministic; rerun and confirm `s4_events.csv` is identical.
- **Network is off:** no pip/npm. pandas and numpy exist; pyarrow does not, so use `preprocessing/minipq.py` for parquet. MLB/Savant sites are unreachable from the shell.

## 1. Standing rules (user's, strict)

- Layout: docs `docs/`, data `data/`, code `preprocessing/`, scratch `dummy/`.
- **Never modify or delete an existing file without the user's explicit confirmation.** New files are fine. Never overwrite a delivery folder; make a new version name.
- Never git commit or push.
- Reply in Korean, short. Keep technical terms and code in English.
- Docs come in pairs: Korean for humans (`*_ko.md`) and English for AI (`*_ai_en.md`). Figures use English text.
- Notion: **never edit the original Notion.** Any addition is shown to the user first (location + exact text) and done only after approval.
- Final outputs go into the user's PC folders as **folders, not zips**.
- Keep FML results untouched; FMPT always uses new paths and versions.
- When reporting, separate verified fact / file check / executed check / proposal / unverified.

## 2. Project context

- **Team:**
  - User 염준호: preprocessing / feature owner, role 4.1.
  - 지혜: RQ1/RQ2.
  - 창민: split, RQ3; also runs keypoint extraction.
  - 동후: integration.
- **FMPT:** same pitcher, two pitch types; can motion before release separate them?
  - RQ1: within- vs between-type variability.
  - RQ2: stability, train games only, game bootstrap.
  - RQ3: game-held-out classification with nested blocks M0a/M0b/M1–M5/U. Key contrasts M4−M3 and M5−M4; BA primary.
- **Deliveries so far:**
  - Darvish v9 (FF vs ST, FF vs SL).
  - Darvish v10 (ST vs SL).
  - Cueto v2 (FF vs SL, FF vs SI, SL vs SI).
- **Unusable or blocked:**
  - Samardzija: all clips 403.
  - Cole and Ohtani: old datasets were FF/SI only.

## 3. Pipeline principles (why it differs from FML)

The label (pitch type) is embedded in the motion, so **no test-game or label information may enter preprocessing**. Concretely:

- **Stages.** Run only stages 1 select → 2 clean (30 fps) → 4 events → 3 normalize (`run_pipeline.py --only 1 2 4 3`).
  - Stages 5–8 (reference, quality, DBA, 261 summary features) fit on all data, so they are not used.
- **Window PKH→FS only.**
  - Post-FS arm action reveals the grip.
  - PKH→BR* (last frame before BR*) is delivered only as a comparison variant (`include_brwin_*`, `matrices_*_pkh_br`).
- **C9 features, unsmoothed.** 8 projected angles + throw wrist–pelvis distance (`fmpt_feature_bank.py`). Smoothing could pull post-FS frames into pre-FS values.
- **Blocks:**
  - M1 C9@PKH, M2 C9@FS, M3 delta FS−PKH.
  - M4 shape: 32-point linear phase over PKH→FS — a time series on a progress-ratio axis.
  - M5 timing: real duration from original timestamps.
  - U: unordered summary (mean, SD, min, max of the 32 points).
  - M0b: pre-pitch context.
  - M4 and M5 are the sequential inputs.
- **Normal ranges and QC thresholds** are fit on **train games only**. The s4 `range_fit_games_file` is the split's `development_games.csv`.
- **FS-early rule: fixed and locked, never refit.**
  - Keep FS→BR* within [60, 282.057] ms and ankle height at FS < 0.10 (Darvish v6 lock).
  - Applied label-blind, before any performance is seen.
  - Lock files refuse overwrite without `--force`.
- **Leakage test:** recompute after truncating frames after FS; values must be identical. Also check roundtrip 32/32, NaN 0 in main, and the structural checks.
- **Split:** by game (`game_pk` required; a date is not a substitute), minus prior FML test games.
  - Darvish: split v2 by 창민 minus 15 FML test games.
  - Cueto: provisional split built by us with the same rule (`fmpt_build_split_provisional.py`), not yet confirmed by 창민.
- **Feature QC** (`fmpt_feature_qc.py`) uses train-main pitches only; it gives keep/flag, never a performance.
- **Analysis sets in `pitch_table.csv`:**

  | Column | Meaning |
  |---|---|
  | `include_main` | main set |
  | `include_main_same_season` | Darvish, 2019–23 |
  | `include_main_same_game` | games with both classes |
  | `include_sens_no_height` | without the ankle rule |
  | `include_sens_plant` | sure foot plant |
  | `include_brwin_C9` / `include_brwin_A8` | PKH→BR* variant |

- **y:** always use `class_id` from `contract/matrices*/uid_order.csv`. It differs per comparison (class order = runner argument order: C0 = 0, C1 = 1).

## 4. Recipes

### A. New class pair on an existing run (most common)

```
# Darvish (run yu_darvish_fmpt_v9, split v2 − FML test)
bash preprocessing/fmpt_v11_run_darvish.sh <C0> <C1> fmpt_c9_<c0c1>_v1 yu_darvish_fmpt_v<N>_<c0>_vs_<c1>
# Cueto (run johnny_cueto_fmpt_r2, provisional split)
bash preprocessing/fmpt_v11_run_comparison.sh <C0> <C1> fmpt_c9_<c0c1>_v1 johnny_cueto_fmpt_v<N>_<c0>_vs_<c1>
```

- **Chain:**
  1. `fmpt_feature_bank --types C0,C1 --class-map`
  2. `fmpt_fs_rule` (fixed values above)
  3. `delivery_package_v11` pass1, then `contract_extras_v11`, then `plan_contract_prep` (coverage + label conflict → `extra_exclusions.csv`)
  4. `delivery_package_v11` pass2, then `contract_extras_v11`
  5. Copy extras
  6. `alignment_compare` (DTW, train reference)
  7. `plan_contract_v11` (M1–M5/U matrices, `uid_order`)
  8. `feature_qc`
  9. `context_confound_v11` (M0b)
  10. assemble (`_basic` for Cueto, `_darvish` for Darvish: same-season / same-game sets + extraction compare)
  11. `variants_v11` (A8, PKH→BR*)
  12. `v11_finalize`
  13. Cueto only: unassigned-game brwin → False, and reader_example via sed
- **Classes and display.** `FMPT_CLASSES` / `FMPT_CMAP` are exported by the runner. Default FF,SL reproduces v10/v9 exactly.
  - A new raw code needs a reason line in `fmpt_contract_extras_v11.py` and a display name in `fmpt_v11_finalize.py` (RAWDISP).
  - Showing or changing these is an edit to an existing file, so it needs confirmation.
- **Guard.** `delivery_package` refuses an existing output folder. Move failed tries to `dummy/<name>_first_try_<date>/`, never delete.
- **After the run:**
  1. Move `<delivery>_pass1` to `dummy/`.
  2. If a multi-comparison bundle, build the top-level `pitch_table_all.csv` / `counts_by_comparison.csv` (Cueto v2 style).
  3. Check that shared classes are row-identical to earlier comparisons (split, stage, include_*, feature values).
  4. Write the docs (section 6).

### B. New pitcher from scratch (Cueto was the template)

1. **Inputs.** Copy the extraction's `raw/manifest.csv` and `raw/keypoints/` into `data/raw_<pitcher>/`.
   - Build `manifest_ids_<pitcher>_v1.csv` with the columns of `data/raw_cueto/manifest_ids_cueto_v1.csv`. For Cueto this was an inline exact join of catalog, candidate and manifest on `game_pk` (no script saved). `prepare_inputs_v2.py` is the Ohtani/Darvish-style alternative.
   - **Verify `game_pk`.**
   - Keypoint file paths are relative to `raw_dir`.
2. **Context feed.** `fmpt_pbp_to_pitch_feed.py <mlb_feed_dir> <out.csv> <pitcher_id>` reads the extraction's preserved `source_snapshots/mlb_feed`.
   - Check pitch-type agreement with the MLB feed. Conflicts are removed through the prep step.
3. **Config.** Copy `config_johnny_cueto_fmpt_r2.yaml`; change name, raw_dir, manifest and analysis_sets.
   - r1 fits ranges on all games and exists only to build the split.
4. **r1.** `run_pipeline.py <cfg_r1> --only 1 2 4 3`, then build the r1 bank.
5. **Split.**
   - Provisional: `fmpt_build_split_provisional.py <bank_dir> <manifest_ids> <out_dir> <label>`.
   - Real split from 창민: check it with `fmpt_split_check.py`.
   - Remove prior FML test games if a list exists; Cueto had none ("not confirmed").
6. **r2.** Set `range_fit_games_file` to train games and rerun stages 1/2/4/3.
7. **Env file.** Copy `dummy/cueto_env.sh` and change every path and description, then follow recipe A.
8. **Optional diagnostics:** `fmpt_support_table.py`, `fmpt_cohort_audit.py`.
9. **FS video review** (not done for Cueto): `fmpt_fs_review_sl_sample.py` → blind HTML tool → `fmpt_fs_review_eval.py`.

### C. New split arrives

- Normal ranges depend on train games, so **rerun from stage 4** (s4 → s3 → bank → chain). Then compare counts before and after.

### D. Regression check whenever code is copied or generalised

- Rerun an existing comparison with the new code into `dummy/` and diff against the delivered folder.
- Allowed diffs: label text and paths only.

## 5. Script map (`preprocessing/`)

- **Core stages:** `run_pipeline.py`, `s1_select.py`, `s2_clean.py`, `s4_events.py`, `s3_normalize.py`, `config.py`, `skeletons.py`, `ts_common.py`, `io_adapters.py`.
- **FMPT, in run order:**
  - `fmpt_feature_bank.py`, `fmpt_fs_rule.py`
  - `fmpt_delivery_package_v11.py`, `fmpt_contract_extras_v11.py`, `fmpt_plan_contract_prep.py`
  - `fmpt_alignment_compare.py`, `fmpt_plan_contract_v11.py`, `fmpt_feature_qc.py`, `fmpt_context_confound_v11.py`
  - `fmpt_v11_assemble_basic.py` / `fmpt_v11_assemble_darvish.py`, `fmpt_variants_v11.py`, `fmpt_v11_finalize.py`
- **Runners:** `fmpt_v11_run_comparison.sh` (Cueto), `fmpt_v11_run_darvish.sh`.
- **Older versions (`_v9`, `_v10`, no suffix)** are kept for reproducing old deliveries; do not edit them. New behaviour goes in a new `_v12` copy.
- **Configs:**
  - Darvish: `config_yu_darvish_fmpt_v9.yaml` (v6 rules).
  - Cueto: `config_johnny_cueto_fmpt_r2.yaml`.

## 6. Folder organisation

- **Workspace:**
  - Runs: `data/runs/<run>/`.
  - Banks: `data/features_fmpt/<run>/<bank>/`.
  - Splits: `data/split/<name>/` and `data/split_check/`.
  - Prep: `data/qc/contract_<...>/`.
  - Deliveries: `data/delivery/<name>/`.
  - Logs: `dummy/logs/`.
  - Pass1 and failed tries: `dummy/`.
- **Delivery names:** `<pitcher>_fmpt_v<N>[_<c0>_vs_<c1>]`.
- **Multi-comparison bundle** (Cueto v2, Darvish v9): one subfolder per comparison (`ff_vs_sl/` ...), each in the full v9 format, plus top-level `README_ko.md`, `pitch_table_all.csv`, `counts_by_comparison.csv`, the handoff pair and the team briefing.
- **Inside a comparison folder:**
  - Root: `pitch_table.csv`, `exclusion_log.csv`, `lineage.csv`, `label_mapping.csv`, `development_games.csv`, the exposure list, `delivery_log.txt`.
  - `contract/`: `matrices*/` with `uid_order.csv`, registries, audits, reader examples, `roundtrip_32.csv`, `structural_checks.json`.
  - `features/`: npz, scalar csv, leakage, locks, M0b, `variants/`.
  - `qc/`: feature QC, alignment compare, confound, extraction compare.
- **PC folder** = a project root that lets the team rerun and inspect. One new folder per deliverable (`fmpt_<pitcher>_v<N>[...]`) holds:
  - `data/delivery/<name>/`
  - `data/runs/<run>/` (pose.npz + s1–s4 csv/logs; `clean/` omitted for size)
  - `data/split/<split>/` and `data/split_check/...`
  - raw meta only (`manifest_ids`, context rows, statsapi feed; no keypoints, since the team has the same extraction)
  - `docs/` (handoff pair + briefing)
  - full `preprocessing/` (all scripts, configs, env file)
- **Moving files to the PC (device bridge):**
  - Commit at most 50 files per call; split batches.
  - Files over ~25 MB: SendUserFile, then commit by `fileUuid`.
  - Count and compare after committing.
  - Delete superseded versions only on the user's confirmation.

## 7. Writing docs

- **Set per delivery** (written after all checks pass):
  1. `README_ko.md` in the delivery root — the analyst's entry point.
  2. `handoff_<topic>_ko.md` + `handoff_<topic>_ai_en.md` — kept in the delivery root and in `docs/`.
  3. `briefing_<topic>_team_ko.md` — a bullet list the user can paste to the team.
- **README structure:**
  - Title: `# <pitcher> FMPT v<N> — <comparison> (전처리 담당 염준호, <date>)`.
  - One line on how it relates to earlier versions ("v9 는 그대로 둠").
  - The class_id line.
  - `## 1. 한눈에`: count table (main / same-season / same-game × train/val/test), brwin counts, feature QC keep·flag, checks (leakage 0 · NaN 0 · roundtrip 32/32 · structural ok), identity with earlier comparisons.
  - `## 2. 만든 방법`: run, bank, split, fixed rules, exact runner command.
  - `## 3. ⚠️ 위험`: numbered, each with numbers and what the analyst should do (which `include_*` set to report, CI for a small test).
  - Optional `분석 전에 꼭 볼 것`: y per comparison, split details, how to read the time series, FML vs FMPT table with reasons.
- **Korean doc style:**
  - Short sentences and tables.
  - English for column names, files and terms (`include_main`, PKH, FS, BR*).
  - Use `·` to separate paired numbers and show both classes in the same order as class_id.
  - Every claim has a number and a file it came from.
  - Give caveats as an action ("… 도 같이 볼 것").
- **AI doc style:**
  - Dense English.
  - Exact paths, commands, counts and rule values.
  - Diffs vs previous version; open items.
  - No narrative.
- Doc fixes after delivery are edits, so ask first, then update every copy (delivery root, `docs/`, PC folder).
- Notion text goes in a draft file in `docs/` (e.g. `fmpt_notion_drafts_<date>_ko.md`) until the user approves the exact location and text.

## 8. Known pitfalls

- Each Darvish class came from its own extraction batch: ST on 11/23, SL on 11/26, with the same models and settings. The compare table shows no quality gap. Mention it as a limitation, not a main risk; the user was deciding whether to soften v10 risk 1.
- **Ankle-height rule removes SL much more** (Darvish SL 47% vs ST 34%). Always report `include_sens_no_height` with main; this also applies to v9 FF vs SL.
- Season confound for Darvish SL (2019–23 only), so same-season is the main set for comparisons that include SL.
- Small tests (≈26–65 per class): report CIs (game bootstrap).
- Cueto: 3,013 of 5,069 clips failed with 403. If re-extracted, rerun from stage 1. PKH misses 16%.
- Cueto's robust FS refit gave 645 ms (implausible); that is why the fixed value is used.
- `s4_events.py` L146 (BR-fail rescue) behaviour is config-gated (`fmpt_rescue_br_fail`); do not edit it without confirmation.

## 9. Open items (as of 12/7)

1. 창민 to confirm the Cueto provisional split, and to propose a Darvish SL-aware re-split (12/1) → rerun from stage 4 with recipe C.
2. Re-extraction of 403 clips (Cueto, Samardzija).
3. User decision: soften v10 ST-vs-SL risk 1 (extraction batch) to a "checked, no gap" note (3 docs + PC copy).
4. Offered: add the ankle-rule note to the v9 FF-vs-SL risk doc.
5. Old-device `쿠에토\fmpt_cueto_v1` is not reachable for deletion. v1 docs remain in `docs/` (keep unless the user says otherwise).
