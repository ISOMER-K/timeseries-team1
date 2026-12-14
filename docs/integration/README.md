# FML/FMPT Integration Record

[English](README.md) | [한국어](README_KR.md)

Baseline: 2026-12-14, starting from remote `main` at `fd28077`. Integration used a separate branch and preserved the original contributor branches and local inputs. Reviewed team histories were connected through merge ancestry while the current tree uses the curated layout described below.

## Frozen Source Versions

| Branch | Source commit |
| --- | --- |
| `cm` | `63832a0e1fb534911d5b9cd7591e64fc15a0107b` |
| `jihye` | `9a7442dff46ec1de1c3b91d7dc3a10e3622b374a` |
| `kdh` | `8cb5259d7b1505233c5e64b93318faad5c19e8d6` |
| `yjh` | `f9f2861e084f877ae4a7308c382874e384faea93` |

[source_files.csv](source_files.csv) records original paths, Git blobs, source SHA-256 values, and current integration SHA-256 values. It covers 1411 imported source files. Newly authored guides, report helpers, and integration tests are tracked separately from that source count. Source commit IDs identify the original frozen branch snapshots; their file/blob hashes remain the provenance basis after author metadata correction.

## Organization and Preservation

- Unified FMPT preprocessing/features came from `yjh`, RQ1/RQ2 from `jihye`, and modeling from `cm`.
- Final-resplit Cueto v3 and Darvish ST–SL preprocessing snapshots remain separate because some code and settings differ from the unified code.
- `fml/` preserves available earlier preprocessing, statistics, modeling, and explanations. Missing FML versions were not reconstructed.
- Darvish FF–ST split builders were moved from the initial FML directory to `fmpt/modeling/legacy_splits/` because their target is pitch type.
- Historical plans, handoffs, and intermediate reports are separated from current guides. Their original dates, status statements, and interpretations are preserved.
- Four intermediate FML binary arrays were excluded from the current tree; [excluded_files.csv](excluded_files.csv) records their provenance.
- Earlier input snapshots were removed from the current tree. Raw video, pose arrays, checkpoints, backups, caches, and new outputs are managed externally or ignored. Historical data blobs were not purged from Git history.

## Integration Changes

- Preserved original CSV/plan bytes and recognized CRLF and intentional Markdown breaks. Removed redundant EOF blank lines from 15 code/config files.
- Clarified that current RQ1/RQ2 use C9 while primary saved RQ3 ladders default to A8.
- Adjusted report paths, preprocessing roots, and Bash runner paths for the new layout.
- Applied `FMPT_DATA_ROOT` to primary modeling and pose-diagnostic inputs; replaced personal legacy-split paths with `FMPT_SPLIT_ARCHIVE` and `FMPT_RAW_MANIFEST` settings.
- Deferred delivery-specific exclusion-list loading until model inputs are used, preserving input checks while allowing helper imports without external datasets.
- Replaced two f-string expressions with equivalent Python 3.11-compatible syntax.
- Made two extraction-test path assertions portable across Windows and POSIX without changing extraction algorithms.
- Added saved-result `python -m fmpt report`, repository/input `check`, and regression tests for final assignments and model helpers.

Registered plans, locks, and existing evaluation CSVs retain their original bytes. Integration preserved label mappings, feature formulas, splits, model selection, and evaluation values.

## Validation

- Integration regression tests: **5 passed**.
- Selected offline extraction contract/QC/catalog/reporting/selector tests: **53 passed**, with two existing pandas dtype warnings.
- Existing pipeline synthetic-input tests: **19 passed, 9 subtests passed**.
- Python syntax: **429 source files passed**.
- Final Cueto and Darvish ST–SL game assignments match between RQ1/RQ2 and modeling.
- **8** registered-plan SHA-256 values match.
- Preprocessing, feature, RQ1/RQ2, and extraction help commands, plus model-loader import without external deliveries, were checked.
- A fresh export containing only staged files passed the five integration tests and rebuilt the summary with every numeric value matching the saved CSV.
- The six saved comparisons were replayed with test supports 232, 120, 105, 62, 48, and 50.
- `check --require-data` fails as expected when external inputs are missing.

[validation.json](validation.json) records command-level status. These checks validate repository integration and saved-result usability. Final delivery ZIPs and complete pose/matrix inputs were not present, so full preprocessing, RQ1/RQ2 recomputation, retraining, and a new test evaluation were not executed. They do not constitute new validation of the original research conclusions.

## Environment

Validation used a separate Windows/Python 3.11 environment. [integration-verified-py311.txt](../../environments/integration-verified-py311.txt) records installed versions. Contributor-supplied environments remain in `environments/modeling-source.txt` and `environments/preprocessing-source.txt`.
