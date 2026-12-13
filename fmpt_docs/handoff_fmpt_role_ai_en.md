# AI Handoff: FMPT — Preprocessing/Feature Owner Tasks (2026-11-25)

You continue the work of the team's preprocessing / feature-engineering owner (the user). Human version: `handoff_fmpt_role_ko.md`.
This supersedes `handoff_session_*.md` (2026-11-24).

## Standing rules (user's — follow strictly)

- Layout: docs `docs/`, data `data/`, code `preprocessing/`, scratch `dummy/` (keep clean).
- **Never modify or delete existing files without explicit user confirmation.** New files are fine.
- Reply in Korean, simple and concise; keep technical terms/code in English.
- Handoff docs in pairs: human (Korean) + AI (English). Role names, not real names, in docs. Figure text in English.
- Keep FML results untouched; FMPT outputs under a new path/version.
- Notion rules (`AI 협업 규칙`): before significant work, create a log entry (owner / Agent / task ID / scope / input version); update it on completion; edit only your section of `코드 구현 현황과 인수인계`. Distinguish decision / user report / file check / saved result / executed verification / proposal / unverified. Do not claim another agent read or approved anything.

## Research contract (role-split doc 11/24 + Notion design 11/24)

- FMPT: same pitcher, FF vs slider; RQ1 within/between-type variability, RQ2 stability (training games only, game-level bootstrap CI, within-game permutation, FDR), RQ3 game-held-out classification with nested ablation M0a/M0b/M1–M5/U (key contrasts M4−M3, M5−M4; BA primary; paired game bootstrap).
- Window **PKH→FS only**; FS→BR excluded; retrospective. BR* is a wrist-speed proxy.
- Task IDs: T01 identity & support → T09 extraction → T03 split (split/modeling owner) & T02 development FS/QC → T04 feature bank (C9) → T05 RQ1/RQ2, T06 validation, T07 locked test, T08 report. Due 2026-11-29.
- Notion requirements affecting us:
  - **Verified `game_pk` required; date is not an automatic substitute.**
  - C9 bank = 8 projected angles + wrist–pelvis distance; **unsmoothed event pose**; **32-point linear phase** PKH→FS trajectory; actual duration from original timestamps.
  - Reference for alignment must be training-only and label-independent; no class-specific references; no full-data DBA templates.
  - Preserve raw 17-joint x/y/conf, timestamps, frame index, masks, lineage.
  - Feature registry columns: feature_id, definition/formula, joints, unit, coordinate system, time axis, window, available_at, mask, fit scope, QC, keep/drop reason, version.
  - Thresholds/QC/split/model grid locked before any performance is seen.

## Decision made today (user, 2026-11-25)

- **Darvish: compare FF vs ST; ST is treated as the slider class.** Evidence: `pitch_type_raw` has SL = 0 and ST = 1,618 across 2016–2023 (slider family coded ST in all seasons). Keep raw label; add `pitch_class` (FF/SL). Must be recorded as D-008 because Notion D-007 says "do not merge SL/ST arbitrarily" (draft in `docs/fmpt_drafts_ko.md`). Do not generalize ST↔other pitchers' SL.

## New Darvish dataset

- Path (user PC): `C:\Users\duawn\OneDrive\바탕 화면\Darvish\mlb_pitch_dataset_v2_yu_darvish_ff_st_fc_si_20261123\` (has `catalog/`, `metadata/candidate_manifest.csv`, `raw/manifest.csv`, `raw/keypoints/`, `configs/`, `qc/`, `source_snapshots/picklebot/`; ignore `__MACOSX/`).
- 5,828 pitches; keypoints for 5,700; status needs_review 5,701 / failed 127. Built by the split/modeling owner (extraction plan `configs/darvish_extraction_plan.json`, validation "partial", `pre_release_ready` 0).
- Counts (raw manifest fps; 60 includes 59): FF 2,443 (60fps 1,470 / 30fps 908), ST 1,618 (1,081 / 487), SI 1,156 (732 / 411), FC 611 (331 / 280). ST by season: 124, 363, 73, 237, 92, 312, 205, 212 (2016→2023).
- **IDs/context missing:** in `catalog/pitches.parquet`, `game_pk`, at-bat/pitch numbers, balls/strikes, inning, teams, batter are 100% null; `pitch_physics` all null; `joins.parquet` `join_status = not_requested` (Statcast join never requested). Source `picklebot-2m`; identity `url_sha256_fallback`; `play_id` present (from Savant video URL). 183 game dates, max 68 clips/date.
  - Option 1 (recommended): ask the dataset builder to re-run metadata with Statcast join enabled (no re-extraction) → `game_pk` + context (needed for M0b).
  - Option 2: derive `game_pk` from date (one start per date) + team via MLB schedule; needs browser (workspace network allowlist blocks MLB/Savant). Context stays empty.
- No pyarrow in the workspace and pip/npm are blocked; use `preprocessing/minipq.py` (pure-Python, snappy, flat schemas): `from minipq import read; cols, n = read(path)`.

## Status of our tasks

| Task | Status |
|---|---|
| T01 identity (pitch–video–game–type) | Metadata inspected; blocked on `game_pk` |
| T01 support table (type × game × fps × season, pre/post QC, both-class games) | Raw counts only |
| T01 class-confound check (fps/season/camera by class) | TODO |
| T01 Cole/Ohtani FF/SL availability | Unknown — ask team (old datasets FF/SI only) |
| T09 | N/A for Darvish |
| Handoff to split owner (pitch list, `game_pk`, past FML test games) | Waiting on `game_pk` |
| Preprocessing run `yu_darvish_fmpt_v1` | Waiting on keypoint zip from user |
| T02 FS early-detection review (training games, FF vs ST rate, lock rule) | Waiting on split (preview possible after preprocessing) |
| T04 C9 bank + registry + leakage test | TODO (code can be written now) |
| T04 feature QC (training games only) | Waiting on split |
| Handoff docs, Notion log, D-008 | Drafts only |

## Feature plan (T04)

- C9 names in our pipeline: `throw_elbow_angle, glove_elbow_angle, throw_shoulder_angle, glove_shoulder_angle, back_hip_angle, lead_hip_angle, back_knee_angle, lead_knee_angle, throw_wrist_pelvis_dist` (all in `features_ts*.npz` `feature_names`). Unsmoothed = `features_ts_nosmooth.npz`.
- Blocks: KeyPose C9@PKH, C9@FS (M1/M2); Delta FS−PKH (M3); Shape 32-pt linear phase PKH→FS + valid/interp masks (M4); Timing PKH→FS seconds from `timestamps_sec` (M5); Summary mean/SD/min/max over the same frames (U). Keep extended 24-feature sets as optional.
- Leakage test: recompute after truncating frames > FS; outputs must be identical. Exclude `*@br`, `delta_fs_to_br_*`, full-window summaries, BR-aligned/DBA features.
- Existing pipeline TS arrays are BR-relative (`rel_br`, `phase`); crop by PKH/FS indices from `s4_events.csv` (`pkh_idx`, `fs_idx`).

## Running the pipeline on the new dataset

1. New project folder (e.g. `TimeSeriesProject_darvish_fmpt/`); copy `preprocessing/pipeline_v2/*` into its `preprocessing/` (`config.py` uses ROOT = parent of `preprocessing/`).
2. Inputs: `raw/manifest.csv` → `data/raw/`; `raw/keypoints/` → `data/raw/keypoints/`; `metadata/candidate_manifest.csv` + `configs/*.json` → `data/raw/meta_v2/`.
3. Config from `config_yu_darvish.yaml` → `config_yu_darvish_fmpt.yaml`: `name: yu_darvish_fmpt_v1`; analysis sets e.g. `main_FF_ST_60fps: "pitch_type in ['FF','ST'] and fps_native > 45"`, `aux_FF_ST_30fps: "pitch_type in ['FF','ST'] and fps_native <= 45"`; s7 `member_query` irrelevant for FMPT inputs.
4. `python preprocessing/prepare_inputs_v2.py` then `python preprocessing/run_pipeline.py config_yu_darvish_fmpt.yaml`.
   `prepare_inputs_v2.py` will set `game_id = date_*` (`group_source = date_proxy`) while `game_pk` is null — treat as provisional only; replace with verified `game_pk` before split.
5. Audit: `preprocessing/fmpt_cohort_audit.py` (edit `RUNS`, `TYPES = ["FF","ST"]`).
- Caveat: s3 normalizes only `step3_target` (= detected & `ok_pkh_br`); pitches with good PKH→FS but failed BR are dropped. Changing `s4_events.py` L146 requires user confirmation.
- Known issues (see `handoff_issues_ohtani_darvish_*`): FS early detection (flag `d_fs_br_ms > 250`; old Darvish ~20%, type-dependent at 30fps: FF 19.9% vs SI 30.2%); Onset missing (irrelevant for PKH→FS).
- Device bridge: `device_commit_files` ≤ 50 files/call; files > ~20 MB via SendUserFile then commit by `fileUuid`; large keypoint folders must be zipped by the user.

## Open decisions (ask the user)

1. Keypoint zip. 2. `game_pk` route (re-build request vs date lookup). 3. FS handling (recommended: flag + exclude for main handoff; rule fix as sensitivity). 4. Rescue BR-failed pitches (`s4_events.py` edit). 5. 60fps all seasons main / 30fps aux. 6. Who posts D-008 to Notion. 7. Cole/Ohtani slider data.

## Bundle contents

`docs/` (this pair, `fmpt_drafts_ko.md`, prior issue/result docs, 11/24 handoff for reference), `preprocessing/pipeline_v2/` (final v2 code copy), `preprocessing/fmpt_cohort_audit.py`, `preprocessing/minipq.py`, `data/cohort/` (2026-11-24 FF–SI audit; reference only).
