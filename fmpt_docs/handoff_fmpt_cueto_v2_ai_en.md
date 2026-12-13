# Handoff (AI) — Johnny Cueto FMPT v2 (2026-12-07)

Delivery `data/delivery/johnny_cueto_fmpt_v2/` = three comparison folders, each in the Darvish v9 `ff_vs_sl/` format:
- `ff_vs_sl/` — byte-identical copy of `johnny_cueto_fmpt_v1/` (101/101 files; v1 top-level docs moved to `dummy/cueto_v2_pass1/ff_vs_sl_topdocs_from_v1/`). class_id FF 0, SL 1.
- `ff_vs_si/` — FF 0, SI 1. Bank `data/features_fmpt/johnny_cueto_fmpt_r2/fmpt_c9_ffsi_v1`, prep `data/qc/contract_cueto_v2_ff_vs_si`.
- `sl_vs_si/` — SL 0, SI 1. Bank `fmpt_c9_slsi_v1`, prep `data/qc/contract_cueto_v2_sl_vs_si`.
- Top level: `pitch_table_all.csv` (4,413 = FF 1,744 + SL 1,432 + SI 1,237; per-comparison include_main/both_windows/brwin columns), `counts_by_comparison.csv`, `README_ko.md`.

Runner: `preprocessing/fmpt_v11_run_comparison.sh <C0> <C1> <bank_version> <delivery_name> [build_bank]` (sources `dummy/cueto_env.sh`, overrides FMPT_CMAP and FMPT_CLASSES).
Order: feature_bank (--types C0,C1) → fs_rule (fixed 282.057, lower 60, ankle 0.10, train = provisional development_games) → delivery_package_v11 (pass1) → contract_extras_v11 → plan_contract_prep → delivery_package_v11 (pass2 with extra_exclusions) → contract_extras_v11 → copy dev/excluded/split_summary/registry_extras (v8) → alignment_compare → plan_contract_v11 → feature_qc (→ qc/) → context_confound_v11 (M0b → features/, rest → qc/) → v11_assemble_basic → variants_v11 → v11_finalize → unassigned-game rows: include_brwin False → reader_example (generic text).

v11 scripts = v10/v9 copies with env `FMPT_CLASSES="c0,c1"` (default FF,SL → identical to v10). `fmpt_delivery_package_v11.py` adds stage `no_split` (games absent from the provisional split; all include_* False) — affects only 8 SI pitches in 3 games (2016–17); no FF/SL pitch reaches it.
Regression: runner with FF SL + existing bank fmpt_c9_v1 reproduces v1 (all matrices/features identical; diffs only in label text, source path, reader text, and the 4 unassigned brwin rows which v1 fixed by hand — now automated). Repro kept in `dummy/cueto_v2_pass1/johnny_cueto_fmpt_v1_repro`.

Inputs unchanged from v1: run `johnny_cueto_fmpt_r2` (s1/s2/s4/s3 already processed all pitch types, SI included), provisional split `Johnny_Cueto_FF_SL_game_stratified_provisional_v1` (not re-made; SI spread train 236 / val 60 / test 53 events, 20 in unassigned games), statsapi feed from PBP snapshots. PC folder `johnny_cueto` = same data as 11/30 (manifest md5 0dc18f2f…).

Counts (main): FF vs SL 206/217, 128 games (77 both); FF vs SI 206/144, 121 (59); SL vs SI 217/144, 122 (67).
Split main: FF 139/36/31, SL 150/35/32, SI 91/27/26. brwin C9: 909 / 829 / 718. Feature QC keep·flag: 60·13 / 57·16 / 58·15.
Checks per comparison: leakage L1/L2 all identical, M5 main NaN 0, roundtrip 32/32, structural checks ok. Shared classes identical across comparisons (stage, split, include_main, bank, scalar values).
Label conflicts 0 (SI); coverage_fail 29 (ff_vs_si) / 25 (sl_vs_si).

Notes for analysts: test is small (26–32 per class, val 27–36) → report RQ3 differences with confidence intervals (e.g. game-level bootstrap), no conclusions from small gaps; train-bank fs_early FF 46% · SI 38% · SL 35% (fixed FS upper bound, as v1); 30 fps share in main FF 46% · SI 44% · SL 29%; SI vs RHB 67% (FF/SL 46–48%) in train main; all classes present in every season.
Open (same as v1): provisional split not confirmed by split owner; no prior FML exposure list; no FS video review; PKH failure 16%; re-run from stage 1 if the 403 failures are re-extracted.

Analysis notes (added 12/7):
- y = `class_id` in uid_order.csv, differs per comparison (ff_vs_sl FF0/SL1, ff_vs_si FF0/SI1, sl_vs_si SL0/SI1).
- Split: provisional, Darvish-v2 rule applied by preprocessing owner; SI not in the balance score (v1 split reused); 3 games without FF/SL outside split (8 SI → no_split). Built before Changmin's 12/1 proposal to re-split considering SL; a new split requires rerun from stage 4 (ranges fit on train games) via fmpt_v11_run_comparison.sh.
- Time series: 32-point linear phase over PKH→FS (order kept, progress-ratio axis, within-window tempo blurred; total duration in M5 timing). M4/M5 sequential; M1–M3 snapshots/deltas; U unordered summary. Also framewise (native timestamps), abs_time, dtw (train reference, comparison only).
- FML (Cole v2) vs FMPT and why: label is pitch type (embedded in motion) vs ball location → no test/label info in preprocessing. Stages 1/2/4/3 only (5–8 fit on all data); ranges/QC on train games; per-pitch linear phase instead of all-data DBA; C9 unsmoothed (smoothing can mix post-FS frames); window PKH→FS (post-FS arm action reveals grip; PKH→BR* only as comparison); FS-early rule fixed (FS is window end, error rate differs by class); post-FS truncation leakage test; game-level split + prior FML test exclusion; feature QC on train only; game_pk required; matrix contract (T04).
