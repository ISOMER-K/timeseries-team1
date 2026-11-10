# E7 attempt 1: pre-target schema abort

**Status:** `FAILED_AFTER_TARGET_ACCESS_PAIR_ASSEMBLY`. Attempts 1–3 stopped before Test target access. The one authorized final scoring attempt (attempt 4) persisted predictions, opened the approved Test targets once, then failed while assembling a frozen comparison. The Test evaluation is consumed; rescoring is prohibited.

The loader required every field in the pre-pitch allowlist. Seven fields were absent from the CSV header and are also listed as unavailable by E1 on Train/Validation: `on_1b`, `on_2b`, `on_3b`, `home_score`, `away_score`, `bat_score`, and `fld_score`. E1's observed schema contains `balls`, `strikes`, `outs_when_up`, `inning`, `stand`, `p_throws`, and `inning_topbot`. The error was `ValueError: labels_context.csv lacks E7 pre-pitch context fields`.

## Attempt 2: pre-target fit-contract abort

The E7 preflight passed (115 tests), then the runner opened the frozen Test feature cohorts: 333 allowlisted E1 context rows and 321 detected-FS pitch prefixes for the E2 and E3/E4/E5 representations. Five candidate conditions reached targetless predictions in memory: E1/B1/NONE/zone_id, E1/B2/C/zone_id, E2/T05/C+U+T_geometry/zone_id, E3/Q04/D+/zone_id, and E4/Q08/R_time/zone_id. No Test target cells, labels, or performance scores were read. The prediction file was not written, so the target-access marker and all Test metric/refit reports remain absent.

The runner stopped at E4 refit contract validation with `ValueError: E7 E4 estimator/seed/budget differs from the frozen fit contract: settings={'learning_rate': {'actual': None, 'expected': 0.001}}, contract={}, model_parameter_count=5277`. The shared neural fit output now returns its actual fixed `learning_rate=0.001`; regression tests reject any other rate or optimizer. The correction does not rerun E1–E6, change Validation scores or selection, or read Test targets.

The immutable attempt-2 amendment is `reports/e7_pre_target_fit_abort_amendment.json`. It binds the attempt lock, the original and retry-1 reservation hashes, the existing authorization hash, the passing preflight report, the exact feature cohorts and the five targetless conditions. Both reservation files and the authorization file are preserved. One amendment-bound follow-up remains gated on independent review; the lock still has `e7_authorized=false`.

For attempt 1, the loader read the 333 Test membership rows and 13 game IDs from the approved manifest and read only the labels header; it did not open event rows or pose arrays. Later attempts opened feature cohorts as recorded below, but none parsed Test label rows or target cells.

| Evidence | Value |
|---|---|
| Reviewed source lock SHA-256 | `1544261ce4e98ef998954591af34e4aa61a5a1fe01d2b48c9f27169b2895536d` |
| Original reservation SHA-256 | `07a8a978b5fa8157817b674e0c883854f36809c9f349779b6e2d854cdcccf6d8` |
| Preflight | 116 tests passed before attempt 3; `reports/e7_preflight_tests.json` |
| Frozen candidates / targetless conditions reached in attempt 3 | 22 / 13 |
| Persisted Test predictions / paired predictions | 0 / 0 |
| Candidate metrics / paired metrics | 0 / 0 |
| Target-access marker | Not created |

The machine-readable attempt records are `reports/e7_pre_target_abort_amendment.json`, `reports/e7_pre_target_fit_abort_amendment.json`, `reports/e7_pre_target_dependency_abort_amendment.json`, and `reports/e7_post_target_failure_amendment.json`. All original/retry reservation files and authorization records are preserved. Attempt 4 accessed the 333 approved Test target rows once; no score values were written to the report or exposed. No further target access is permitted.

## E1/B2 contract correction after attempt 1

Review found that the canonical B2 contract had listed the full 14-field allowlist even though E1's audited data schema contains four numeric and three categorical features. The fixed contract now reads the locked E1 summary and rejects any mismatch with its available/missing schema. Only the two B2 `fit_config_hash` values in the 22-row frozen table are corrected; candidate identities, all other settings hashes, E1–E6 predictions/metrics and fit attempts are unchanged. The immutable correction record is `reports/e6_b2_context_contract_amendment.json`; the previous lock and candidate CSV are archived. The refreshed lock remains pending a separate independent review, and no Test data rows have been read.

## Attempt 3: pre-target dependency abort

Attempt 3 passed its full preflight (116 tests), opened the same 333-row E1 allowlisted context cohort and 321-pitch E2/E3/E4/E5 detected-FS feature cohorts, and produced targetless predictions in memory for the first 13 frozen conditions. It stopped while constructing E2/T13 for `outside` with `ModuleNotFoundError: No module named 'catboost'`. This invocation had the E3 package target on `PYTHONPATH` but omitted the existing E2 package target that contains CatBoost.

No Test target row or cell was parsed, no Test label or score was read, and no Test prediction, refit log, metric, paired metric, or target-access marker was persisted. The immutable record `reports/e7_pre_target_dependency_abort_amendment.json` binds the exact attempt-3 lock, original/retry reservations, both authorization records, preflight hash, feature cohorts, first 13 targetless conditions, and zero-output counts. All prior reservations and authorization artifacts remain unchanged.

The runner now derives its dependency import probe from the exact `frozen_conditions` in the reviewed selection lock and imports every package required by those model IDs before creating a retry reservation or loading Test features. CatBoost is in the existing E2 temporary package target; both E2 and E3 package targets were used for attempt 4.

## Attempt 4: post-target paired-report failure

Attempt 4 passed its full preflight (118 tests) and imported the dependencies named by the frozen model IDs. It refit the 22 frozen conditions on Train+Validation and persisted 7,110 Test predictions in `outputs/e7_test_predictions.csv`. The file has prediction/probability fields and no `y_true`, `zone_id`, or `outside` truth column. After validating that prediction artifact, the runner created `outputs/e7_test_access.lock` and read the 333 approved Test target rows once. It computed 22 candidate metric objects in memory but did not persist or expose their values.

The runner stopped with `ValueError: E7 frozen pair P05/zone_id is incomplete or unmatched`. The frozen P05 zone winner is Q06, but the frozen table also contains Q04/D+ before the Q06 D/D+ companion rows. The assembler selected that first D+ row and rejected the mismatched pair. No E7 metrics, per-class metrics, confusion matrices, paired comparisons, refit log, input audit, or summary were written.

`reports/e7_post_target_failure_amendment.json` records the lock, reservation, authorization, target-marker and prediction hashes; the exact row/condition counts; the pair failure; and `rescore_permitted=false`. The pre-run lock is preserved at `reports/selection_lock_pre_e7_post_target_failure.json`. The pair resolver now selects candidates by the model ID in `matched_pair_winners`, with a synthetic regression test for Q04/D+ preceding Q06/D and Q06/D+. This post-access correction did not change the frozen rows or E6 lock and was not run on Test data. One Test target evaluation has been consumed, with no persisted metric table.
