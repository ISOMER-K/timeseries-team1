"""Build Notebook 03 for the prefix-safe S/U/T tabular comparison."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/03_tabular_SUT.ipynb"


def _markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def _code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def main() -> None:
    notebook = {
        "cells": [
            _markdown("""# RQ3 E2 | Prefix-safe S/U/T controlled tabular comparison

This notebook runs E2 only after E1 passed. It rebuilds Train and Validation FS prefixes from the approved delivery's `clean.xy_raw`, `clean.sc`, original timestamps and source frame map. Test labels and arrays are not loaded by the E2 runner.

## Fixed definitions and fit scope

- **S**: 17 same-frame geometry values at detected FS.
- **U**: per-channel mean, standard deviation, minimum, maximum and 10th/50th/90th percentiles over the source PKH→FS window.
- **T_geometry**: per-observation-step net, absolute, positive and negative geometry changes. It has no explicit duration or seconds-based rate; step totals can still depend on the observed sample count.
- **U+duration**: U plus the source event's actual `t_fs - t_pkh` interval.
- **T_full**: U + T_geometry + physical per-second rates + source duration.
- The 13 core inputs compare C, pose-only and context-plus-pose conditions on the same FS-prefix cohort. T01 Logistic, T09 Random Forest and T11 LightGBM cover every core condition. T02–T08 and T10/T12–T14 run one declared supported condition each.
- Imputation medians, context scaling/categories, estimator scalers, and every model fit use Train only. Validation remains evaluation-only. No pitch-level CV/calibration/early-stopping split is used; T08 reports hard labels only, and T14 has no internal validation split.
- The model matrix uses all 1,012 Train and 211 Validation prefixes with detected FS. The 66 Train/Validation pitches with no detected FS stay out of every E2 condition.
- Game-level paired differences are descriptive; no inference or Test score is generated.

The estimator packages live in an isolated temporary target and are passed through `PYTHONPATH`. `e2_summary.json` records package versions and the requirements-lock hash; machine-specific paths are generalized.
"""),
            _code("""import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from IPython.display import display

working = Path.cwd()
repo_root = next((path for path in (working, *working.parents)
                  if (path / "analysis/rq3_modeling/reports/data_audit.json").is_file()), None)
if repo_root is None:
    raise FileNotFoundError("repository root containing the E0 audit was not found")
rq3_root = repo_root / "analysis/rq3_modeling"
reports = rq3_root / "reports"
delivery = os.environ.get("TIMESERIES_RQ3_DELIVERY")
split_directory = os.environ.get("TIMESERIES_RQ3_SPLIT_DIRECTORY")
if not delivery or not split_directory:
    raise RuntimeError("Set the approved delivery and split paths before running E2")
runner = rq3_root / "scripts/run_e2_tabular.py"
result = subprocess.run(
    [sys.executable, str(runner), "--delivery-root", delivery, "--split-directory", split_directory],
    cwd=repo_root, env=os.environ.copy(), text=True, capture_output=True, check=True,
)
print(result.stdout)
if result.stderr:
    print(result.stderr)
summary = json.loads((reports / "e2_summary.json").read_text(encoding="utf-8"))
display({
    "status": summary["status"],
    "common FS prefix cohort": summary["common_cohort_pitch_ids"],
    "Train pitches / games": [summary["train_rows"], summary["train_games"]],
    "Validation pitches / games": [summary["validation_rows"], summary["validation_games"]],
    "no FS excluded by split": summary["no_fs_excluded_by_split"],
    "completed / planned fits": [summary["completed_fits"], summary["planned_fits"]],
    "core fits": [summary["core_completed_fits"], summary["core_planned_fits"]],
    "Validation metrics / paired comparisons": [summary["validation_metric_rows"], summary["paired_comparisons"]],
    "Test targets parsed / predictions": [summary["test_target_values_parsed"], summary["test_predictions"]],
})
"""),
            _code("""with (reports / "metrics.csv").open(encoding="utf-8", newline="") as source:
    metrics = list(csv.DictReader(source))
validation = [row for row in metrics if row["stage"] == "E2" and row["split"] == "validation"]
core = [row for row in validation if row["model_id"] in ("T01", "T09", "T11")]
for target in ("zone_id", "outside"):
    print("\\n", target)
    for model_id in ("T01", "T09", "T11"):
        rows = [row for row in core if row["target"] == target and row["model_id"] == model_id]
        print(model_id, [(row["input_code"], round(float(row["macro_f1"]), 4), row["log_loss"] or "n/a") for row in rows])
print("\\nCore model status")
display([row for row in summary["models"] if row["model_id"] in ("T01", "T09", "T11")])
with (reports / "paired_comparisons.csv").open(encoding="utf-8", newline="") as source:
    paired = [row for row in csv.DictReader(source) if row["stage"] == "E2" and row["target"] == "zone_id" and row["left_model_id"] == "T01"]
print("\\nDescriptive T01 zone Validation game pairs")
display(paired)
"""),
            _code("""import matplotlib.pyplot as plt
from IPython.display import display

inputs = ["C", "C+S", "C+U", "C+U+T_geometry", "C+U+duration", "C+T_full"]
models = ("T01", "T09", "T11")
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
colors = {"T01": "#3f6d8e", "T09": "#47876f", "T11": "#ba7b39"}
for axis, target, title in zip(axes, ("zone_id", "outside"), ("13-zone target", "Recorded inside/outside")):
    for model_id in models:
        by_input = {row["input_code"]: row for row in core if row["target"] == target and row["model_id"] == model_id}
        values = [float(by_input[input_code]["macro_f1"]) for input_code in inputs]
        xs = [index + (models.index(model_id) - 1) * 0.24 for index in range(len(inputs))]
        bars = axis.bar(xs, values, width=0.22, label=model_id, color=colors[model_id])
        axis.bar_label(bars, fmt="%.3f", fontsize=7, padding=2, rotation=90)
    axis.set_xticks(range(len(inputs)), inputs, rotation=28, ha="right")
    axis.set_title(title)
    axis.set_ylabel("Validation macro-F1 (fixed labels)")
    axis.grid(axis="y", alpha=.2)
    axis.legend()
fig.suptitle("E2 fixed validation scores on a shared detected-FS cohort")
fig.tight_layout()
fig.savefig(reports / "figures/e2_core_validation_macro_f1.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
print("All plotted values are Validation metrics. No Test labels, predictions or scores were produced.")
"""),
            _code("""# Verify the exact approved pitch/game support for every core validation condition.
support = {(row["model_id"], row["input_code"], row["target"]): int(row["support"])
           for row in validation if row["model_id"] in ("T01", "T09", "T11")}
assert set(support.values()) == {summary["validation_rows"]}
assert summary["test_target_values_parsed"] == 0
assert summary["test_predictions"] == 0
assert summary["test_metrics"] == 0
display({"core validation supports": sorted(set(support.values())),
         "unique validation game count": summary["validation_games"],
         "test rows": 0})
"""),
            _markdown("""## E2 interpretation boundary

The table and figure report fixed Validation results only. Paired game summaries expose how differences vary across the ten validation games; they are descriptive and do not establish inferential significance. The E2 gate requires every T01/T09/T11 core condition to complete with common support and no non-converged fit. Even after E2 passes, E3 stays blocked until actual prefix-only DTW, Train-only template fitting and post-prefix mutation tests are implemented and verified.
"""),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", NOTEBOOK)


if __name__ == "__main__":
    main()
