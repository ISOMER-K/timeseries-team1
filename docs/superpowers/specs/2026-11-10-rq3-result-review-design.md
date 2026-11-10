# RQ3 Result Review Notebook Design

## Intent

Create an independent, read-only `analysis/rq3_modeling/notebooks/09_result_review.ipynb` so teammates can audit E0–E8 and interpret saved RQ3 results without training models or reopening Test labels. Save narrative conclusions and provenance in `analysis/rq3_modeling/reports/review/review_notes.md`.

## Goals and constraints

- Keep E1–E5 Validation, E6 posthoc frozen selection, the original E7 failure, the separately authorized existing-prediction recovery, and E8 reporting clearly distinct.
- Identify each observation by stage, model ID, input code, target, cohort, pitches, games, metrics, and status.
- Show all 29 registry models, all 22 frozen conditions, every E1–E5 Validation metric row, and all persisted E7 recovery rows. Non-frozen Test cells remain missing (`—`) and are labeled not selected/not evaluated.
- Read existing CSV/JSON reports only. Do not read the Test label CSV, Test manifests, prediction CSV, or recompute Test bootstrap/model metrics. Accuracy and recall may be checked from stored confusion matrices.
- Do not edit any prior README, Notebook, report, lock, amendment, or E7 recovery artifact.
- Keep test cohorts explicit: Validation common FS-prefix (211 pitches/10 games), Test common FS-prefix (321 pitches/13 games), and four E1 baseline rows on full Test (333 pitches/13 games).
- Preserve the posthoc selection and exploratory/no-multiplicity limitations of game-bootstrap intervals.

## Approaches

1. Extend Notebook 08. Rejected because the request requires a separate review notebook and a clean boundary from the existing E0–E8 status report.
2. Generate a static report from a script. Rejected because teammates should be able to rerun and inspect all tables and plots directly in Jupyter.
3. Add a standalone report-only Notebook 09 and a written review note. Chosen because it meets the requested review workflow while leaving existing assessment records immutable.

## Outputs

- `analysis/rq3_modeling/notebooks/09_result_review.ipynb`: Korean narrative, embedded results, diagnostic tables and plots, plus assertions tying derived summaries to stored report rows.
- `analysis/rq3_modeling/reports/review/review_notes.md`: source list, key findings, limits, and conclusions that the saved results support.

The notebook may derive counts, coverage joins, and confusion-matrix-based accuracy/recall as transparent integrity checks. It must not fit, refit, predict, read Test targets, or create any new Test comparison/interval.
