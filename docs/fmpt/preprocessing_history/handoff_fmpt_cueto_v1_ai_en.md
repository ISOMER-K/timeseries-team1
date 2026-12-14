# Handoff (AI) — Johnny Cueto FMPT v1 (2026-11-30)

Delivery `data/delivery/johnny_cueto_fmpt_v1/` mirrors Darvish v9 `ff_vs_sl/` (same files, columns, matrices M1–M5/U, C9/A8 × PKH→FS/PKH→BR*−1). Read README_ko.md first.
Common definitions: see docs/handoff_fmpt_darvish_v9_ai_en.md.

Pipeline
1. Input: extraction `johnny_cueto/full_v1` (pose-qc-v2, same run for all pitch types). npz → data/raw_cueto/keypoints (2,036 of 5,069; 3,013 failed with video-download 403). Manifest data/raw_cueto/manifest_ids_cueto_v1.csv.
2. r1 config_johnny_cueto_fmpt_r1.yaml (interval ranges on all games) → bank fmpt_c9_r1 (--types FF,SL --class-map FF:FF,SL:SL).
3. Provisional split: preprocessing/fmpt_build_split_provisional.py (Darvish v2 rule: game unit, season quotas 15%/15%, FF/SL bank balance score, seed 20261126, 10,000 candidates) → data/split/Johnny_Cueto_FF_SL_game_stratified_provisional_v1 (train 89 / val 21 / test 21 eligible games; main uses 89/19/20). NOT confirmed by split owner.
4. r2 config_johnny_cueto_fmpt_r2.yaml (ranges on provisional train games) → bank fmpt_c9_v1.
5. FS rule: --method fixed --fixed-ms 282.057 --lower-ms 60 --max-ankle-height 0.10. Rationale: robust fit on Cueto train gives 645.4 ms (median 200 ms, robust SD 148 ms; 42% of train FS→BR* > 300 ms vs Darvish 17%), physically implausible for foot-strike→release; Darvish locked value applied label-blind, before any performance. Robust-rule flags kept in qc/fs_rule_robust_alternative/. Consequence: train fs_early FF 47% vs SL 37% (class gap 0.114 > 0.05 reporting threshold).
6. Context: preprocessing/fmpt_pbp_to_pitch_feed.py parses preserved MLB play-by-play snapshots (allPlays) into the Darvish feed schema (pre-pitch count/outs/runners/score from previous pitch / previous PA + runner movements with playIndex < pitch index). 5,069/5,069 linked, pitch type agreement 100% (17 conflicts already removed upstream).
7. Delivery chain with env file dummy/cueto_env.sh: fmpt_delivery_package_v10.py → fmpt_contract_extras_v10.py → fmpt_plan_contract_prep.py (coverage 30 fail, label conflict 0) → delivery pass2 → extras → fmpt_alignment_compare.py → fmpt_plan_contract_v10.py → fmpt_feature_qc.py (keep 60 / flag 13) → fmpt_context_confound.py → fmpt_v10_assemble_basic.py → fmpt_variants.py → fmpt_v9_finalize.py. Brwin flags forced False for 4 pitches in unassigned (no-bank) games.
   _v10 scripts = copies with pitcher/paths via env (defaults reproduce Darvish).

Counts: main FF 206 / SL 217 (128 games, 77 both); train 139/150, val 36/35, test 31/32. brwin C9 909. Leakage 0, NaN 0, roundtrip 32/32.

Differences vs Darvish / open items: provisional split; no prior-FML exposure list (nothing excluded, "not confirmed"); FS upper bound fixed (team to confirm); no FS video review; PKH detection failure 16% (no_leg_lift 310 vs Darvish 25) — Cueto's quick-pitch / varied deliveries; style proxy in main quick 191 / slow 129 / unknown 103. Re-extraction of 403 failures (Cueto 3,013; Samardzija 4,352 = all) requested; rerun from step 1 if it happens.
