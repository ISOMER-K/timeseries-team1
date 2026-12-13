# FMPT preprocessing & features — team summary (AI version)

Date 2026-12-12. Owner: 염준호. Korean human version: `docs/fmpt_team_summary_preprocessing_ko.md`.

## Deck content owned by preprocessing (deck 18G544kkt8aUsitXUkj5aueczYmeLBqyp4eIDR9Zt298)
- Slide 4 `s04_data` — Data & Preprocessing: data line, pipeline cards (video → 2D pose 17 joints 30 fps → PKH/FS → C9), cleaning rules (drop low-conf/outliers, fill short gaps; per-pitch torso scale; FS rule), leakage box.
- Slide 5 `s04b_feat` — Features: C9 definition, three views (PKH/FS values, 32-point path, duration), Cueto FF vs SL 2-panel trajectory figure (`dummy/slides/fig_trajectories_cueto_ffsl_2panel.png`).
- Slide 14 `s09_f2` — windup/set (runner status proxy) share per pair (`fig_runners_windup_set_compact.png`).
- Appendix A06–A11 (`s18_a06`…`s23_a11`): C9 definitions; linear 32 vs DTW; pose quality by class; exclusion funnel; FS human-review check + leakage; normalization vs per-game affine.

## Key numbers
- A07: between-pitch variance linear→DTW Darvish FF-ST 0.44→0.21, Cueto FF-SL 0.62→0.46; DTW band-edge pitches 22% / 49%; no AUC comparison.
- A08: low-conf share Darvish 0.16–0.21%, Cueto 0.55–0.60%; max per-joint class gap ≤ 0.6 pp.
- A09: kept share of with-pose pitches: Darvish FF 43%, ST 39%, SL 30%; Cueto FF 29%, SL 38%, SI 29%. FS rule removes most (Darvish SL 47%).
- A10: main pitches within ±2 frames FF/ST 20/21, SL 7/9; FS-rule-removed 0/14, 0/7. One reviewer.
- A11: between-game variance share PKH 0.335 → 0.328 (affine), FS 0.344 → 0.346; max feature shift 0.64 within-game SD; affine is transductive → not used.
- Code unification: v9/v10 outputs rebuilt with v11 → 0 diff (Darvish FF-ST, FF-SL; Cueto FF-SL).
- Cole 2016–19 FF vs SI prepared (main FF 1,273 · SI 249, 115 games); not in deck.

## Decisions
- FMPT vs FML: stages 1 2 4 3 only (no stages 5–8 / DBA / 261 summary features); window PKH→FS; C9 per frame; linear 32-point phase; no smoothing; all thresholds/norms fitted on train games.
- D-008 Darvish FF-ST uses ST as SL class (v11 labels it ST; values identical). D-009 game_pk via statsapi + 3-way check (183/183). D-010 30 fps everywhere. D-011 Changmin split v2. D-012 FS→BR* 60–282.057 ms. D-013 BR-rescued pitches sensitivity only. D-014 BR* range on train games, robust SD floor 3 frames. D-015 FS ankle height < 0.10 torso. D-016 exclude 15 Darvish prior FML test games. D-017 per-pitch torso scale. D-018 quarantine 5 label conflicts. D-019 coverage (gaps ≤ 2 frames, ≥ 80% valid). D-020 comparison variants (A8, PKH→BR*). D-021 Darvish FF-ST and FF-SL as separate comparisons.
- Darvish FF-SL / ST-SL main = same-season set. Cueto and Cole splits provisional. Cole: no prior-FML exclusion (different target, model trained on FMPT features); 2016–19 only.
