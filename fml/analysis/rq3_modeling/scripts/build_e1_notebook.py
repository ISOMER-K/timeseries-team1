"""Build Notebook 02, the runnable E1 baseline experiment."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/02_baselines.ipynb"


def _markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def _code(source: str) -> dict:
    return {
        "cell_type": "code", "execution_count": None, "metadata": {},
        "outputs": [], "source": source.splitlines(keepends=True),
    }


def main() -> None:
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    notebook = {
        "cells": [
            _markdown("""# RQ3 E1 | Prior, context and duration baselines

This notebook executes the complete E1 candidate matrix on the approved Train and Validation manifests. It fits B0 majority, B1 Train frequency prior, B2 context logistic and B3 PKH→FS duration logistic for the fixed 13-zone and recorded inside/outside targets. Test labels, Test predictions, and Test metrics remain closed.

## Fixed comparison contract

- B2 context-only is fit on the full Train/Validation set and on the exact detected-FS cohort used for the timing comparison.
- B2 context+duration and B3 duration-only use that same FS-eligible cohort, derived only from source `t_pkh` and `t_fs`.
- Numeric scaling/imputation and categorical levels are fit on Train only. Validation is transform/evaluation only.
- Context columns come from the pre-pitch allowlist, selected explicitly. Missing allowlisted source fields are reported; no unrestricted label columns are used.
- FS is a retrospective detector event. Duration is a retrospective baseline, not an online prediction feature.
- The NumPy multinomial logistic solver is deterministic. Its convergence state is stored per fit; a non-converged fit is failed and cannot yield a confirmed score.

Current local execution requires `TIMESERIES_RQ3_DELIVERY` and `TIMESERIES_RQ3_SPLIT_DIRECTORY` to name the v2 delivery and approved v1 split folder.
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
    raise RuntimeError("Set TIMESERIES_RQ3_DELIVERY and TIMESERIES_RQ3_SPLIT_DIRECTORY before running E1")
runner = rq3_root / "scripts/run_e1_baselines.py"
run_environment = os.environ.copy()
result = subprocess.run(
    [sys.executable, str(runner), "--delivery-root", delivery, "--split-directory", split_directory],
    cwd=repo_root, env=run_environment, text=True, capture_output=True, check=True,
)
print(result.stdout)
if result.stderr:
    print(result.stderr)
summary = json.loads((reports / "e1_summary.json").read_text(encoding="utf-8"))
if summary["status"] != "PASSED":
    raise RuntimeError("E1 did not pass; later experiments are blocked")
display({
    "status": summary["status"],
    "completed fits": summary["completed_model_target_input_fits"],
    "Train / Validation pitches": [summary["train_rows"], summary["validation_rows"]],
    "FS-eligible Train / Validation": [summary["train_fs_eligible_rows"], summary["validation_fs_eligible_rows"]],
    "available context": summary["available_context_features"],
    "missing allowlisted context": summary["missing_context_features"],
    "Test targets parsed": summary["test_target_values_parsed"],
    "Test predictions": summary["test_predictions"],
})
"""),
            _code("""with (reports / "metrics.csv").open(encoding="utf-8", newline="") as source:
    metrics = list(csv.DictReader(source))
validation = [row for row in metrics if row["split"] == "validation" and row["cohort_id"] == "fs_eligible"]
print("Validation metrics on the shared detected-FS cohort")
for row in validation:
    print(
        row["target"], row["model_id"], row["input_code"],
        "N=", row["support"],
        "macro-F1=", f"{float(row['macro_f1']):.4f}",
        "balanced accuracy=", f"{float(row['balanced_accuracy']):.4f}",
        "log-loss=", "n/a" if not row["log_loss"] else f"{float(row['log_loss']):.4f}",
        "fit=", row["metric_status"],
    )
with (reports / "paired_comparisons.csv").open(encoding="utf-8", newline="") as source:
    paired = list(csv.DictReader(source))
display(paired)
print("Paired rows are descriptive only; validation games are few and no significance test is claimed.")
"""),
            _code("""import matplotlib.pyplot as plt
from IPython.display import display

model_order = (("B0", "NONE", "Majority"), ("B1", "NONE", "Frequency"),
               ("B2", "C", "Context"), ("B2", "C+duration", "Context + time"),
               ("B3", "duration", "Duration"))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for axis, target, title in zip(axes, ("zone_id", "outside"), ("13-zone target", "Recorded inside/outside")):
    by_key = {(row["model_id"], row["input_code"]): row for row in validation if row["target"] == target}
    selected = [(label, by_key[(model_id, input_code)]) for model_id, input_code, label in model_order]
    values = [float(row["macro_f1"]) for _, row in selected]
    bars = axis.bar([label for label, _ in selected], values,
                    color=["#7b8794", "#476c9b", "#418b78", "#d08b40", "#8b6ca8"])
    axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    axis.set_ylim(0, max(values) * 1.28 if max(values) else 1)
    axis.set_title(title)
    axis.set_ylabel("Validation macro-F1")
    axis.tick_params(axis="x", rotation=24)
    axis.grid(axis="y", alpha=.2)
fig.suptitle("E1 validation macro-F1 — shared detected-FS cohort")
fig.tight_layout()
fig.savefig(reports / "figures/e1_validation_baseline_macro_f1.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
print("The primary-zone metric uses all 13 fixed labels; binary labels are recorded inside/outside, not umpire calls.")
"""),
            _code("""import matplotlib.pyplot as plt
from IPython.display import display

fig, ax = plt.subplots(figsize=(8.8, 4.3))
probability_rows = [row for row in validation if row["target"] == "zone_id" and row["log_loss"]]
labels = [f"{row['model_id']} {row['input_code']}" for row in probability_rows]
losses = [float(row["log_loss"]) for row in probability_rows]
bars = ax.bar(labels, losses, color="#477e8c")
ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
ax.set(title="13-zone validation log loss (probability-producing models only)", ylabel="Log loss; lower is better")
ax.tick_params(axis="x", rotation=25)
ax.grid(axis="y", alpha=.2)
fig.tight_layout()
fig.savefig(reports / "figures/e1_validation_baseline_log_loss.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
"""),
            _markdown("""## E1 interpretation boundary

All displayed scores are fixed Validation summaries. The paired comparison shares the same 211 Validation pitches and 10 games for context-only versus context+duration. Differences across these ten game clusters are mixed; no inferential significance test is run at E1. The detected-FS event is retrospective, and this notebook does not assess online utility.

This notebook contains no Test target, prediction or metric. E2 is permitted only after this notebook and the E1 regression tests pass. E3 requires an implemented prefix-only DTW path and Train-only template validation before it can start.
"""),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", NOTEBOOK)


if __name__ == "__main__":
    main()
