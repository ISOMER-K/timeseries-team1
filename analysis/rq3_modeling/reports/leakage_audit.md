# E0 leakage and data-contract audit

## Split and label checks

- Approved counts: Train 1040/43 pitches/games, Validation 249/10, Test 333/13.
- Pitch, video and game overlap counts are zero across every split pair.
- Approved source input hashes for `features_scalar.csv`, `labels_context.csv` and `s1_selection.csv` match the v2 candidate.
- Train and Validation labels were read for source mapping checks and eligible class support. Test membership/metadata was loaded without selecting target columns; Test target values parsed: 0, Test zone support table parsed: no.
- Raw-zone mapping mismatches: {'train': 0, 'validation': 0}.

## Prefix source and cutoff checks

- Every clean source file uses `resample_method=decimate_2`; source frame indices increment by exactly 2; role-joint order is identical for all 1622 pitches.
- Source PKH/FS frame and timestamp mappings match `clean.xy_raw`, `frame_indices` and `timestamps_sec` for every detected FS pitch. Source PKH always precedes FS.
- Prefix-ready counts: {'train': 1012, 'validation': 211, 'test': 321}; FS missing: {'train': 28, 'validation': 38, 'test': 12}.
- Rebuilt inputs use only `clean.xy_raw`, `clean.sc`, timestamps and source frame indices, crop at FS before confidence/QC/interpolation/normalization, and slice PKH→FS by the source event marker. Scale and origin are per-pitch; `game_median` is not used.
- All 1544 post-FS mutation checks passed. Event boundary ±1-frame sensitivity was assessed on Train and Validation only: `{'-1': {'tested_pitch_count': 1223, 'cutoff_frame_normalized_coordinate_mae_median': 0.13566210865974426, 'cutoff_frame_normalized_coordinate_mae_p95': 0.18496022075414653, 'scale_change_percent_median': 0.0, 'test_target_values_used': 0}, '1': {'tested_pitch_count': 1223, 'cutoff_frame_normalized_coordinate_mae_median': 0.11460006237030029, 'cutoff_frame_normalized_coordinate_mae_p95': 0.17741328328847886, 'scale_change_percent_median': 0.0, 'test_target_values_used': 0}}`.
- The source arrays contain irregular timestamps outside some observed windows. The PKH→FS windows were checked separately: 0 source intervals exceed 1.5 median sample periods among 35557 steps. Models must use actual recorded elapsed time for time-aware inputs and preserve timestamps; source indices must not be treated as a perfectly uniform clock.

## Explicit exclusions and unimplemented guards

- Existing `frame_keep` came from full-clip tracking-segment selection; existing `interpolated` and `xy_unsmoothed` came from full-clip spike/interpolation steps; pose `A` includes smoothed coordinates and game-level normalization fallback. These existing outputs are not used.
- The source s3 `L_source` counts were inspected as audit evidence only: `{'test:game_median': 25, 'test:stance': 308, 'train:game_median': 84, 'train:stance': 956, 'validation:game_median': 19, 'validation:stance': 230}`. All RQ3 normalization is per-pitch from the cropped prefix.
- Feature dictionary fields were reviewed directly, but recursive lineage is not verified. The `speed` and `angular_velocity` groups are marked as required exclusion/recomputation for later modeling; no model pipeline exists yet.
- `leakage.py` guards and `dtw_prefix.py` scope checks are helper-level contracts only. DTW is not implemented or fitted yet. Train-only DTW fit scope and post-prefix mutation tests are mandatory before E3.
- The standalone feature blacklist/allowlist checks are not wired to a model pipeline. No pipeline has yet enforced them.

## E0 state

E0 passed the audited source/data contract with the explicit raw-v1 byte-identity limitation above. E1 followed after independent review; its input checks are recorded below.

## E1 model-input checks

- E1 context columns were selected from the explicit pre-pitch allowlist, not from all label columns. Available fields: `balls, strikes, outs_when_up, inning, stand, p_throws, inning_topbot`. Missing allowed fields were not imputed from other sources: `on_1b, on_2b, on_3b, home_score, away_score, bat_score, fld_score`.
- B2 context, B3 duration and B2 context+duration each use Train-only preprocessing and Train-only model fit. Every E1 probability vector is checked for finite values and unit row sum; fixed label order is 0–12 for zone and 0–1 for recorded inside/outside.
- No recursive feature-lineage claim is required for E1 because no RQ2 motion feature or pose array was consumed. `speed` and `angular_velocity` remain future-stage exclusion/recomputation requirements.
- Source PKH/FS event times are used as retrospective event metadata. The duration experiment is not an online feature. Test target values parsed: 0; Test predictions: 0.
- Logistic solver non-convergence is recorded in `solver_warnings.csv`; a non-converged fit cannot receive `DONE` status or a confirmatory primary metric.
