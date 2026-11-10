# RQ3 Saved-Result Review Implementation Plan

> **For agentic workers:** Implement this plan from the attached prompt and design. Keep all notebook/result analysis read-only.

**Goal:** Build and execute an independent review Notebook 09 and review notes from existing RQ3 E0–E8 reports only.

**Architecture:** A single self-contained Jupyter notebook discovers the model report root from the repository root, notebook directory, or `RQ3_MODEL_DIR`; it reads saved CSV/JSON evidence, asserts cohort and identity joins, and renders tables/plots inline. A short Markdown review note records conclusions and provenance without modifying prior files.

**Tech Stack:** Python 3.12, Jupyter, pandas, NumPy, matplotlib, Python standard library.

**Spec:** `docs/superpowers/specs/2026-11-10-rq3-result-review-design.md`; complete requirements in `/Users/changmin/Downloads/RQ3_GPT분석.zip` (`Codex_RQ3_시각화_전용_구현_프롬프트.md`).

## Global Constraints

- Do not train, refit, or predict.
- Do not read Test label CSVs or manifests; use saved metrics/confusion matrices/freeze records only.
- Do not change prior selection locks, failure amendments, E7 recovery records, result files, README, or existing notebooks.
- Treat Test metrics as technical rescoring of existing predictions, not an independent reevaluation.
- Display Test conditions absent from the frozen lock as `—` and `미동결/미평가`; never encode them as zero or failed.
- Keep 321-pitch/13-game FS-prefix Test and four full-333-pitch baseline context rows separate; Validation common cohort is 211 pitches/10 games.
- State that all game-bootstrap intervals are descriptive/exploratory, post-selection, and unadjusted for multiple comparisons.
- Commit only local changes on `cm`; do not push, create a PR, or change remote state.

## Review Focus

1. E1/E2 `metrics.csv` and E3–E5 stage CSVs have distinct schemas/cohorts — test a one-to-one normalized Validation union that preserves all rows and cohort IDs.
2. Four E7 recovery baseline rows use 333 pitches while the 22 frozen conditions use 321 — test cohort counts before any direct comparison.
3. Missing Test conditions are not failures — test that unmatched validation rows stay null and are labeled not frozen/not evaluated.
4. Confusion-matrix metrics may be recomputed only as a stored-report integrity check — test fixed class order, row/column totals, accuracy, and recall against E7 metric rows.
5. Stage/sample counts and pair candidates are keyed by composite identity — test duplicate detection and the 22 exact Validation-to-Test frozen joins.

---

### Task 1: Read-only report loading and evidence contract

**Files:**
- Create: `analysis/rq3_modeling/notebooks/09_result_review.ipynb`
- Test: notebook assertions executed during Run All

**Interfaces:**
- Inputs: registry, E1/E2 `metrics.csv`, E3–E5 metrics/loss CSVs, E6 rankings/frozen/pair/seed/QC reports, E7 recovery metrics/confusions/pairs/audit, E0–E8 summary records, and `src/targets.py` class-order contract.
- Outputs: normalized Validation rows, separate E7 FS/full cohorts, model inventory, frozen coverage join, and in-memory assertions only.

- [ ] Load the attached prompt and actual report schemas; locate `analysis/rq3_modeling` from repository root or notebook directory, with `RQ3_MODEL_DIR` override.
- [ ] Read only report files; assert 29 registry entries, 22 unique frozen conditions, 26 recovery metric rows, 22 FS-prefix rows at 321 pitches/13 games, and 4 full-Test baseline rows at 333 pitches/13 games.
- [ ] Normalize E1–E2 Validation rows from `metrics.csv` and E3–E5 rows from stage files without dropping duplicates; retain cohort, support, game counts and metric availability.
- [ ] Fail visibly on duplicate composite identities, missing frozen Test rows, or source/expected-count mismatch.

### Task 2: Tables and coverage views

**Files:**
- Modify: `analysis/rq3_modeling/notebooks/09_result_review.ipynb`

**Interfaces:**
- Consumes: normalized report tables from Task 1.
- Produces: rendered registry, cohort/QC, Validation, frozen-selection, Test-coverage, matched Validation/Test, and sequence-model tables.

- [ ] Display the RQ axes `S/U/T/Q`, `D/D+`, `R/K`, and the separate 13-zone/recorded inside-outside targets; show Train/Validation/Test game and pitch counts plus FS-prefix missing/excluded counts and reasons.
- [ ] Show all 29 registry models/statuses/attempt counts and the 22 E6-frozen model/input/target conditions with roles/ranking and Validation F1/log loss.
- [ ] Show every E1–E5 Validation result with model, input, target, support/games, cohort, accuracy, macro-F1, balanced accuracy and log loss.
- [ ] Build exact composite-key E7 coverage and 22-condition Validation-to-Test join; use `—` plus not-frozen/not-evaluated state for every unselected condition.
- [ ] Display E7's 22 FS-prefix rows and four 333-pitch baseline context rows separately; preserve the original E7 pair-assembly failure and recovery status.

### Task 3: Diagnostic and comparison figures

**Files:**
- Modify: `analysis/rq3_modeling/notebooks/09_result_review.ipynb`

**Interfaces:**
- Consumes: E6/E7 and Validation/loss/QC reports; never Test labels or prediction rows.
- Produces: inline figures and explanatory captions.

- [ ] Plot target-separated score rankings with B2 baseline; Accuracy-vs-Macro-F1 and Macro-F1-vs-Log-Loss; annotate extreme log loss.
- [ ] Plot model/target Test coverage; grouped per-zone recall for B2/C, T05/C+U+T_geometry, and Q06/R_time with raw Savant zone labels; confusion matrices for B2 and T05 (plus Q06/R_time when available) and for B2/C versus T13/C+U+T_geometry.
- [ ] Verify accuracy and per-class recall from stored confusion matrices against saved E7 metrics without opening any labels.
- [ ] Plot E7 P05/P06/P07 paired effect forest plots by target; show whole-game 95% intervals and post-selection/no-multiplicity caveat. Do not calculate new bootstrap intervals.
- [ ] Plot matched 211/321 Validation/Test points with distinct-cohort note; show LSTM/GRU/TCN/Transformer Validation results (with unselected Test values missing), all persisted E3–E5 training-loss curves but no invented Validation loss, E6 seed stability, E0–E8 status, and QC/effective sample counts.
- [ ] Caption every table/figure with target, cohort, sample size/games, metric meaning, analysis status, and interpretive limit.

### Task 4: Research notes, execution, and local commit

**Files:**
- Create: `analysis/rq3_modeling/reports/review/review_notes.md`
- Verify: `analysis/rq3_modeling/notebooks/09_result_review.ipynb`

**Interfaces:**
- Consumes: embedded report findings and output of a fresh Python 3.12 Jupyter kernel.
- Produces: output-saved Notebook 09, review note, and one local `cm` commit.

- [ ] Write separate notes for facts, implications, unproven claims, limitations, and follow-up research, including the disclosed posthoc selection status and E7 technical recovery.
- [ ] Execute every notebook code cell in a fresh Python 3.12 kernel; assert no cell errors, required tables/plots exist, composite joins match expected counts, and notebook source contains no Test-target or prediction-CSV loading path.
- [ ] Run full RQ3 tests and `git diff --check`; verify immutable source reports and E7 artifacts retain their original hashes.
- [ ] Stage only the new notebook, review note, and required plan/design documentation; commit locally on `cm`. Do not push or create a PR.
