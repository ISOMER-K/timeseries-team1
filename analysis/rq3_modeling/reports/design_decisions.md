# RQ3 design decisions and source review

## Source review order

1. `docs/project_design.md`, `docs/project_design_detailed.md`, and `docs/team_execution_checklist.md` are absent from the checked-out `cm` tree and from the received team ZIP. Their original project-level design cannot be independently reviewed in this checkout.
2. The received ZIP contains `analysis/GerritCole_RQ2_location_followup_20261109/HANDOFF.md`, `HANDOFF_AI.md`, and `README.md`. These set detected FS as the common retrospective cutoff, exclude post-FS values and FS-to-BR* duration, preserve 13-zone and recorded inside/outside as distinct targets, and require train-only DTW templates and independent game splits. The handoff says the split was fixed on 2026-11-08, but this ZIP contains only Train.
3. The ZIP contains RQ1 arrays, figures and CSV tables, including phase variation, method sensitivity and duration comparison. It has no RQ1 README or consolidated QC summary. RQ1 evidence is treated as context only; full-motion arrays and paths are not model inputs.
4. `data/README.md` in this repository identifies `GerritCole_30fps_v1` as an older preprocessed set, not the latest 1,622-pitch feature cohort. That directory was not used for this RQ3 audit.
5. The external candidate `TimeSeriesProject_v2` contains a v2 (2026-11-06) feature dictionary and an `A_uncal` stream. Its source README states non-affine handling as follows:

- `docs/results_README.md:15`: `| 카메라 보정 | 검증 후 "보정 없음" | 같음. `affine_method = none`, `A` = `A_uncal` 로 명시. v2 데이터 재검증·전후 비교도 같은 결론 (D01, `docs/affine_before_after_comparison.md`) |`
- `docs/results_README.md:62`: `| `affine_method`, `coord_stream` | | `none`, `A_uncal` |`

The archived Train manifest’s 1,040 video IDs, pitch IDs and Train labels all join to this candidate’s pose/features/events. This establishes Train ID consistency, not a signed byte-for-byte identity with the separately named `GerritCole_v2_no_affine` delivery. The source is therefore recorded as a candidate delivery, not an approved replacement.

The source table intersection contains 1622 feature-cohort pitches across 66 distinct games in the 2022–2023 FF label rows. The game count was computed from `game_pk` after intersecting label video IDs with both pose and framewise-feature IDs.

## Ruling for this run

E0 remains blocked because the validation and test manifests are missing: `validation_manifest_v1.csv, test_manifest_v1.csv`. No random or reconstructed split is allowed. No model was implemented or attempted, no validation selection was made, and no Test manifest, Test zone support, prediction or score was computed. The full label/context table was read for Train joins and cohort membership counts; non-Train target values were not tabulated or used. The 29 registry rows remain `BLOCKED_MISSING_DATA`, `NOT_IMPLEMENTED`, attempt count 0.

Direct feature-dictionary fields were inspected. The dictionary does not provide a complete recursive dependency graph, so recursive feature lineage is not verified. The existing DTW helper validates only training-ID scope; it does not implement DTW or fit a template.
