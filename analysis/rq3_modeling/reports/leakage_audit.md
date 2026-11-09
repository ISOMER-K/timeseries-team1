# E0 leakage and data-contract audit

## Evidence checked

- Train pitch/game IDs are unique: 1040 pitches across 43 games.
- Fixed raw zone mapping is consistent for 1040/1040 Train labels; the label join agrees on pitch, video, game and zone for 1040/1040 rows.
- Train IDs join to labels, events, pose and unsmoothed framewise geometry: {'labels': 1040, 'events': 1040, 'pose': 1040, 'framewise_features': 1040}.
- PKH source frame/time mapping agrees for 1040/1040 frames and 1040/1040 times within half a source frame.
- Detected FS source frame/time mapping agrees for 1012/1012 available frames and 1012/1012 times within half a source frame. FS is absent on 28/1040 Train pitches; missing-row `fs_method` counts are {'nan': 28} and `fail` counts are {'nan': 28}.
- Train pose mask ratios: valid=0.989104, interpolated=0.002766.
- The code-level cutoff test excludes times after FS and drops boundary rows whose declared derivative requires a forward sample. These are contract-unit tests, not fitted model transforms.

## Code-level contract checks (not an end-to-end model pipeline)

- The standalone input-guard helper rejects `pitch_uid`, `video_id`, `game_pk`, zone/target fields and known post-pitch outcomes; it is not wired into a model pipeline because none was implemented.
- The standalone allowlist helper accepts only the configured pre-pitch context fields. Available source columns are `['balls', 'strikes', 'outs_when_up', 'stand', 'p_throws', 'inning', 'inning_topbot']`; unavailable fields are `['away_score', 'bat_score', 'fld_score', 'home_score', 'on_1b', 'on_2b', 'on_3b']`.
- This audit script uses no scalar full-motion summary or full-motion DBA path/template and creates no prediction or test score.
- The registry has direct `available_at`, `time_axis`, `fit_scope`, event and mask metadata. Recursive lineage was **not** verified.
- Thirteen framewise velocity/angle-velocity channels are identified by registry group (`speed`, `angular_velocity`). Any later FS-cutoff model must remove them or recompute them prefix-causally; no model pipeline has applied this rule yet.
- The DTW function currently checks only that supplied template IDs are a subset of Train IDs. No DTW template was built.

## E0 gate

E0 cannot pass until the missing fixed validation/test manifests and their approval/version record are supplied and audited. E1 and every later experiment remain blocked.
