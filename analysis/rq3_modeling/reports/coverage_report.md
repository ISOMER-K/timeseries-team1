# RQ3 coverage report

## Execution status

| Stage | Status | Evidence |
|---|---|---|
| E0 | `BLOCKED_MISSING_DATA` | Train manifest and available source tables audited; fixed held-out manifests missing: validation_manifest_v1.csv, test_manifest_v1.csv. E0 gate did not pass. |
| E1 | `BLOCKED_PREDECESSOR` | No baseline implementation or fit; E0 gate failed. |
| E2 | `BLOCKED_PREDECESSOR` | No tabular model implementation or fit; E0 gate failed. |
| E3 | `BLOCKED_PREDECESSOR` | No DTW implementation/template/model fit; E0 gate failed. |
| E4 | `BLOCKED_PREDECESSOR` | No R sequence/model implementation or fit; E0 gate failed. |
| E5 | `BLOCKED_PREDECESSOR` | No K sequence/model implementation or fit; E0 gate failed. |
| E6 | `BLOCKED_PREDECESSOR` | No validation comparison, selection rule application or selection lock. |
| E7 | `BLOCKED_PREDECESSOR` | The Test manifest is missing, so no Test target analysis, prediction or score was produced. The full label/context table was read for overall cohort audit and Train joins; non-Train target values were not tabulated. |
| E8 | `PARTIAL_REPORTING_ONLY` | Source audit, status reports and E0 notebooks prepared; no RQ3 results exist. |

## Model registry (29 candidates)

| State | Count |
|---|---:|
| `DONE` | 0 |
| `FAILED` | 0 |
| `BLOCKED_MISSING_DATA` | 29 |
| `BLOCKED_DEPENDENCY` | 0 |
| `SKIPPED_BY_PREDEFINED_RULE` | 0 |

All 29 registry entries are `NOT_IMPLEMENTED`, with 0 attempts and no result rows. This records a missing prerequisite; it is not a claim that the candidate models were implemented or tested.

## Requirements before continuing

- `data/splits/Gerrit_Cole_FF_split_v1/validation_manifest_v1.csv`
- `data/splits/Gerrit_Cole_FF_split_v1/test_manifest_v1.csv`
- The fixed split approval/version artifact for `candidate_v1` / `Gerrit_Cole_FF_split_v1`.
- Confirmation or a delivery hash proving that the candidate `TimeSeriesProject_v2` payload is the intended non-affine RQ3 delivery.
- A registry or source lineage sufficient to verify frame dependencies recursively.

The repository does not contain `selection_lock.json` or `final_test_metrics.csv`; neither was generated.
