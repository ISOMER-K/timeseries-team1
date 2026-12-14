# FMPT preprocessing + feature code submission (v11 unified) — AI handoff

Date 2026-12-11. Owner: 염준호 (FMPT preprocessing & features).

## Scope
One code version (v11) reproduces every FMPT comparison: Darvish FF-ST, FF-SL, ST-SL; Cueto FF-SL, FF-SI, SL-SI; Cole 2016–19 FF-SI.
Earlier deliveries built with v9 (Darvish FF-ST, FF-SL) and v10 (Cueto FF-SL) were rebuilt with v11 into new folders
(`data/delivery/*_v11chk_*`) and compared with `verification/fmpt_v11_unify_compare.py`: identical values everywhere.

## Layout
- `preprocessing/` — copies of the working repo files (see `code_manifest_sha256.csv`); only change vs repo: the 3 runners' `source dummy/…` line now reads `source env/…`.
  - Shared pipeline: `run_pipeline.py`, `config.py`, `io_adapters.py`, `skeletons.py`, `ts_common.py`, `s1_select.py`…`s8_features.py` (FMPT uses stages 1 2 4 3 only; s5–s7 are imported by run_pipeline).
  - FMPT v11: `fmpt_feature_bank.py`, `fmpt_fs_rule.py`, `fmpt_delivery_package_v11.py`, `fmpt_contract_extras_v11.py`, `fmpt_plan_contract_prep.py`, `fmpt_plan_contract_v11.py`, `fmpt_alignment_compare.py`, `fmpt_feature_qc.py`, `fmpt_context_confound_v11.py`, `fmpt_v11_assemble_darvish.py`, `fmpt_v11_assemble_basic.py`, `fmpt_variants_v11.py`, `fmpt_v11_season_sets.py`, `fmpt_v11_finalize.py`.
  - Input/split helpers: `fmpt_locked_stages.py` (Darvish v9 stages 1/4 with v6-locked thresholds), `fmpt_split_check.py`, `fmpt_build_split_provisional.py` (Cueto), `fmpt_build_split_provisional_v2.py` (Cole, `FMPT_CLASSES`), `fmpt_pbp_to_pitch_feed.py` (Cueto feed), `fmpt_build_inputs_cole.py`.
  - Runners: `fmpt_v11_run_darvish.sh`, `fmpt_v11_run_comparison.sh` (Cueto), `fmpt_v11_run_cole_1619.sh`. Each `cd`s to repo root and sources `env/<pitcher>_env.sh`.
  - Configs: Darvish v6 + v9, Cueto r1 + r2, Cole 1619 r1 + r2.
- `env/` — per-pitcher settings sourced by runners (paths, class pair, pitcher id); no computation.
- `experiments/` — experiments used in the presentation or behind final method choices (run from repo root with `PYTHONPATH=preprocessing`):
  - `fmpt_pose_quality_by_class_summary.py` — Appendix A08 table from each delivery's `qc/pose_quality_joint_phase_by_class.csv` (PKH→FS phases; low_conf_raw / interp / valid means per class; largest per-joint low_conf gap). Reproduces the slide numbers exactly.
  - `fmpt_fs_review_sl_sample.py` + `fmpt_fs_review_eval.py` (+ `fs_review/fs_review_tool.html`) — human video review of automatic FS (basis for D-012, D-015).
  - `fmpt_affine_compare.py` — camera affine vs none (basis for D-017 per-pitch torso scale).
  - `fmpt_support_table.py` — class counts, confounds, FS diagnostics (T01).
  - Appendix A07 (linear vs DTW) comes from `preprocessing/fmpt_alignment_compare.py`, run by every runner.
- `verification/` — compare script + 3 result files.
- No data included.

## Run order (repo root)
- Darvish: `run_pipeline.py config_yu_darvish_fmpt_v6.yaml --only 1 2 4 3` → `fmpt_locked_stages.py config_v9 data/runs/yu_darvish_fmpt_v6 s1` → `run_pipeline.py config_v9 --only 2` → `fmpt_locked_stages.py … s4` → `run_pipeline.py config_v9 --only 3` → `fmpt_v11_run_darvish.sh <C0> <C1> <bank> <out>` for FF ST / FF SL / ST SL.
- Cueto: `fmpt_pbp_to_pitch_feed.py` → r1 `--only 1 2 4 3` → `fmpt_build_split_provisional.py` → r2 `--only 1 2 4 3` → `fmpt_v11_run_comparison.sh` for FF SL / FF SI / SL SI.
- Cole: `fmpt_build_inputs_cole.py` → 1619 r1 → `FMPT_CLASSES=FF,SI fmpt_build_split_provisional_v2.py` → 1619 r2 → `fmpt_v11_run_cole_1619.sh FF SI …`.

## Verification result
| Comparison | Old code | v11 rebuild |
|---|---|---|
| Darvish FF-ST | v9 (run v6) | 0 diff in pitch set, split, include flags, FS fields, 81 scalar cols, shape/abs-time/DTW/framewise arrays, contract matrices |
| Darvish FF-SL | v9 | 0 diff, all matrix files identical |
| Cueto FF-SL | v10 | 0 diff, all matrix files identical |

Darvish FF-ST naming-only differences: sweeper label `SL` (D-008 legacy) → `ST` in v11 (class_id identical); v11 adds `include_main_same_season`, `include_main_same_game`.

## Caveats
- Cueto and Cole splits are provisional (split owner: 창민).
- Runners copy auxiliary files from earlier deliveries (`yu_darvish_fmpt_v8_final/features/fmpt_c9_registry_extras.csv`, `fml_prior_test_games_darvish.csv`, `yu_darvish_fmpt_v9_final/ff_vs_sl/contract/reader_example.py`); a clean rerun needs them under `data/delivery/`.
- All thresholds/norms fitted on train games only; leakage check (truncate after FS, recompute) = 0 differences.
