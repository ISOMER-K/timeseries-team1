# RQ3 coverage report

## Execution status

| Stage | Status | Evidence |
|---|---|---|
| E0 | `PASSED` | Approved fixed split, source hashes/ID joins, event maps, Train/Validation targets, 1,544 post-FS prefix mutation tests; independent review approved. |
| E1 | `PASSED` | B0–B3 matrix attempted on Train/Validation; 16/16 model-target-input fits completed; 32 total split metric rows (16 Train, 16 Validation); 2 paired C vs C+duration comparisons. |
| E2 | `PASSED` | 100/100 T01–T14 fits completed (78/78 required core); 200 metric rows (100 Validation), 60 paired comparisons on 1223 shared FS-prefix pitches; Test targets/predictions: 0. |
| E3 | `PASSED_WITH_AMENDMENT` | Independent review approved 40/40 replay fits; 7,596 valid probability vectors; primary metrics/classes match, 12 log-loss differences ≤1.2655276e-8 within documented 2e-8 posthoc tolerance; Test use 0. |
| E4 | `PASSED` | 24/24 merged fits; 12 Q05/Q06 conditions refit after CNN/TCN intermediate masks; Q07/Q08 packed fits unchanged. Same 59-channel D_matched/R_no_time schema; E3 comparisons revalidated within documented log-loss tolerance; Test use 0. |
| E5 | `PASSED` | 18/18 fits: Q06/Q07 R/K × time ablation plus Q11 K_time; 16 paired Validation comparisons on common pitches/games. E3 comparisons revalidated within documented log-loss tolerance; Test use 0. |
| E6 | `PASSED` | P01–P07 same-pitch comparisons; whole-game bootstrap; QC/padding baselines; posthoc three-seed neural stability diagnostics; E7 candidates frozen pending independent review. |
| E7 | `FAILED_AFTER_TARGET_ACCESS_PAIR_ASSEMBLY` | Attempts 1–3 stopped pre-target. Attempt 4 passed 118 tests and the lock-bound model-dependency probe, refit all 22 frozen conditions, and persisted 7,110 predictions with no truth column. It then read the 333 approved Test target rows once and computed 22 metric objects in memory; P05/zone_id assembly failed because the first D+ candidate was Q04 while the frozen winner is Q06. No metric/per-class/confusion/paired/refit-log/summary outputs were persisted or exposed. Post-target amendment binds all artifacts; rescoring is prohibited. |
| E8 | `PASSED_REPORTING_ONLY` | Notebook 08 and conclusions were cleanly generated from E0–E6 summaries and the failure amendment; no Test score values are presented. |

## Model registry (29 candidates)

| State | Count |
|---|---:|
| `DONE` | 29 |
| `FAILED` | 0 |
| `BLOCKED_MISSING_DATA` | 0 |
| `BLOCKED_DEPENDENCY` | 0 |
| `SKIPPED_BY_PREDEFINED_RULE` | 0 |


<!-- E2_VALIDATION_SNAPSHOT_START -->
<!-- E3_D_DPLUS_SNAPSHOT_START -->
## E3 Validation snapshot (fixed D/D+ models)

All rows use the shared 211-pitch/10-game detected-FS cohort. D+ adds only Train-standardized warped elapsed time and source duration on the identical geometry alignment path. Differences are descriptive.

| Model | Target | D Macro F1 | D+ Macro F1 | Delta | D Log loss | D+ Log loss |
|---|---|---:|---:|---:|---:|---:|
| Q01 | zone_id | 0.0801 | 0.0868 | +0.0066 | 17.55223558749653 | 18.494626782853512 |
| Q01 | outside | 0.5219 | 0.5330 | +0.0111 | 1.9824543798439507 | 2.44402038496097 |
| Q02 | zone_id | 0.0711 | 0.0732 | +0.0021 | 2.6015168581563795 | 2.6101198063485325 |
| Q02 | outside | 0.5083 | 0.5247 | +0.0164 | 0.6918816201028478 | 0.6894327000185319 |
| Q04 | zone_id | 0.0807 | 0.0971 | +0.0164 | n/a | n/a |
| Q04 | outside | 0.4934 | 0.4522 | -0.0412 | n/a | n/a |
| Q05 | zone_id | 0.0891 | 0.0634 | -0.0257 | 2.5566600600631872 | 2.5586511519922595 |
| Q05 | outside | 0.4152 | 0.4453 | +0.0301 | 0.6991526423322263 | 0.7005559605860947 |
| Q06 | zone_id | 0.1121 | 0.0667 | -0.0453 | 2.5600351918464925 | 2.560130190251886 |
| Q06 | outside | 0.4202 | 0.4404 | +0.0202 | 0.6989322408406685 | 0.7007018880681023 |
| Q07 | zone_id | 0.0808 | 0.0210 | -0.0599 | 2.5382181881267067 | 2.5856439841889416 |
| Q07 | outside | 0.4760 | 0.5066 | +0.0305 | 0.708853326190779 | 0.6991813363343137 |
| Q08 | zone_id | 0.0566 | 0.0444 | -0.0121 | 2.569348571447717 | 2.57971230361857 |
| Q08 | outside | 0.5401 | 0.5243 | -0.0159 | 0.7056299889735537 | 0.6981626045610081 |

Q04 uses fixed RidgeClassifier without internal CV; its log loss is not available because it does not provide calibrated probabilities.

<!-- E3_D_DPLUS_SNAPSHOT_END -->

## E2 Validation snapshot (core models)

Fixed Validation results on the common detected-FS cohort. Scores are descriptive; paired game differences are reported without inferential claims.

| Model | Input | Target | N | Macro F1 | Balanced accuracy | Log loss |
|---|---|---|---:|---:|---:|---:|
| T01 | C | zone_id | 211 | 0.0655 | 0.1117 | 2.2428 |
| T01 | C | outside | 211 | 0.4551 | 0.5090 | 0.6443 |
| T01 | C+S | zone_id | 211 | 0.0965 | 0.1191 | 2.2953 |
| T01 | C+S | outside | 211 | 0.5082 | 0.5343 | 0.6445 |
| T01 | C+U | zone_id | 211 | 0.0895 | 0.0977 | 2.9144 |
| T01 | C+U | outside | 211 | 0.4988 | 0.5104 | 0.6887 |
| T01 | C+U+T_geometry | zone_id | 211 | 0.0984 | 0.1089 | 3.4521 |
| T01 | C+U+T_geometry | outside | 211 | 0.4792 | 0.4864 | 0.7224 |
| T01 | C+U+duration | zone_id | 211 | 0.0874 | 0.0992 | 2.9359 |
| T01 | C+U+duration | outside | 211 | 0.5032 | 0.5129 | 0.6992 |
| T01 | C+T_full | zone_id | 211 | 0.1315 | 0.1446 | 3.5516 |
| T01 | C+T_full | outside | 211 | 0.4587 | 0.4637 | 0.7280 |
| T09 | C | zone_id | 211 | 0.0831 | 0.0989 | 3.2918 |
| T09 | C | outside | 211 | 0.5509 | 0.5537 | 0.7177 |
| T09 | C+S | zone_id | 211 | 0.1043 | 0.1147 | 2.3551 |
| T09 | C+S | outside | 211 | 0.5143 | 0.5231 | 0.6632 |
| T09 | C+U | zone_id | 211 | 0.1032 | 0.1553 | 2.2911 |
| T09 | C+U | outside | 211 | 0.4233 | 0.5026 | 0.6482 |
| T09 | C+U+T_geometry | zone_id | 211 | 0.0945 | 0.1398 | 2.3078 |
| T09 | C+U+T_geometry | outside | 211 | 0.4606 | 0.5165 | 0.6576 |
| T09 | C+U+duration | zone_id | 211 | 0.1097 | 0.1578 | 2.2899 |
| T09 | C+U+duration | outside | 211 | 0.4440 | 0.5115 | 0.6525 |
| T09 | C+T_full | zone_id | 211 | 0.0913 | 0.1260 | 2.3045 |
| T09 | C+T_full | outside | 211 | 0.4177 | 0.4824 | 0.6603 |
| T11 | C | zone_id | 211 | 0.0950 | 0.1064 | 2.8251 |
| T11 | C | outside | 211 | 0.5079 | 0.5142 | 0.7070 |
| T11 | C+S | zone_id | 211 | 0.0961 | 0.1148 | 3.0983 |
| T11 | C+S | outside | 211 | 0.5371 | 0.5408 | 0.7137 |
| T11 | C+U | zone_id | 211 | 0.0979 | 0.1385 | 3.0825 |
| T11 | C+U | outside | 211 | 0.5565 | 0.5685 | 0.6608 |
| T11 | C+U+T_geometry | zone_id | 211 | 0.0855 | 0.1237 | 3.1139 |
| T11 | C+U+T_geometry | outside | 211 | 0.5032 | 0.5129 | 0.7079 |
| T11 | C+U+duration | zone_id | 211 | 0.0880 | 0.1305 | 3.1302 |
| T11 | C+U+duration | outside | 211 | 0.5126 | 0.5318 | 0.6604 |
| T11 | C+T_full | zone_id | 211 | 0.0929 | 0.1285 | 3.0850 |
| T11 | C+T_full | outside | 211 | 0.5185 | 0.5256 | 0.7130 |

<!-- E2_VALIDATION_SNAPSHOT_END -->

## E1 Validation snapshot

The following fixed-label metrics are descriptive only. `macro_f1` averages all 13 fixed zone IDs (including unrepresented class cells); `log_loss` is available only for models that return class probabilities. Binary target metrics use recorded inside/outside, not called outcomes.

| Model | Input | Cohort | Target | N | Macro F1 | Log loss |
|---|---|---|---|---:|---:|---:|
| B0 | NONE | all_pitches | outside | 249 | 0.3897 | n/a |
| B0 | NONE | all_pitches | zone_id | 249 | 0.0287 | n/a |
| B0 | NONE | fs_eligible | outside | 211 | 0.3848 | n/a |
| B0 | NONE | fs_eligible | zone_id | 211 | 0.0299 | n/a |
| B1 | NONE | all_pitches | outside | 249 | 0.3897 | 0.6543 |
| B1 | NONE | all_pitches | zone_id | 249 | 0.0287 | 2.2634 |
| B1 | NONE | fs_eligible | outside | 211 | 0.3848 | 0.6614 |
| B1 | NONE | fs_eligible | zone_id | 211 | 0.0299 | 2.2828 |
| B2 | C | all_pitches | outside | 249 | 0.4677 | 0.6394 |
| B2 | C | all_pitches | zone_id | 249 | 0.0670 | 2.2129 |
| B2 | C | fs_eligible | outside | 211 | 0.4551 | 0.6443 |
| B2 | C | fs_eligible | zone_id | 211 | 0.0654 | 2.2425 |
| B2 | C+duration | fs_eligible | outside | 211 | 0.4606 | 0.6458 |
| B2 | C+duration | fs_eligible | zone_id | 211 | 0.0682 | 2.2653 |
| B3 | duration | fs_eligible | outside | 211 | 0.3848 | 0.6633 |
| B3 | duration | fs_eligible | zone_id | 211 | 0.0304 | 2.3013 |

No inferential claim or Test result is based on these small fixed-validation summaries. See `metrics.csv`, `per_class_metrics.csv`, `confusion_matrices.csv`, `game_uncertainty.csv`, `paired_comparisons.csv`, and `e1_summary.json`.
The fixed registry has 29 entries: 29 DONE, 0 FAILED, 0 BLOCKED_MISSING_DATA, 0 BLOCKED_DEPENDENCY, 0 SKIPPED_BY_PREDEFINED_RULE. E6 added 8 fits; total model-fit attempts: 266. E0–E6 Test target parsing: 0; E7 accessed the approved 333 Test target rows once and persisted no metric table.
