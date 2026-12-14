"""Build the E3 Notebook 04 D versus D+ comparison."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/04_sequence_D_Dplus.ipynb"


def _markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def _code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def main() -> None:
    notebook = {
        "cells": [
            _markdown("""# RQ3 E3 | D versus D+ with prefix-only DTW

This stage compares Train-fitted DTW-aligned geometry (D) with the same geometry and the same alignment path plus original elapsed time and PKH→FS duration (D+).

## Fixed design

- The approved Train/Validation membership and raw `clean.xy_raw`/`clean.sc` source are loaded. Test labels and Test arrays are not opened by this stage runner.
- Each pitch is cropped at its retrospective detected FS before pose QC, interpolation, per-pitch normalization and geometry extraction. Only source PKH through detected FS inclusive is used for E3.
- A deterministic medoid is selected from up to 64 lexical/evenly spaced Train pitches, then a Train-only DTW barycenter is refined for two iterations. Geometry median/IQR scaling is Train-only.
- Every pitch is aligned once to the frozen Train template using a constrained DTW path chosen from geometry only. D contains geometry only. D+ adds elapsed seconds on that shared path and source duration. Its time scaling and median imputation are fit on Train only.
- Q01 computes the complete 1,012×211 Train-by-Validation pairwise distance matrices. The D+ matrix adds Train-standardized elapsed/duration costs along the same geometry-derived pairwise path.
- Q02 is Train-only FPCA + fixed Logistic Regression. Q04 is MiniRocket + fixed `RidgeClassifier(alpha=1.0)` with no pitch-level CV; probabilities and log loss are unavailable. Q05–Q10 use fixed 20-epoch CPU models with no Validation-based early stopping.
- Q03 uses 300 candidate shapelets, at most 20 retained (length ≤16), a fixed probability-capable RandomForest, a one-minute transform cap and a two-minute total time contract per fit. Q09 is an InceptionTime-inspired single small PyTorch member, not the standard ensemble. Q10 is a tiny Transformer; both use fixed 20 Train-only epochs and no internal validation split. Q11 is implemented in E5 with the validated K-input graph.
- Every required model sees the same 1,012 Train and 211 Validation detected-FS pitches. Game membership is disjoint. All Validation comparisons are descriptive; Test targets/predictions/metrics remain zero.
- Q05–Q10 record every epoch's Train loss for both representations and targets. Notebook plots show these histories; Validation does not control fitting or stopping.

The runner requires Python 3.12, pinned packages from `configs/e3_requirements.txt`, and PyTorch 2.11.0 already available in the Python runtime. The isolated target and source locations are passed through environment variables and are not recorded in artifacts.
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
reuse_existing = os.environ.get("TIMESERIES_RQ3_E3_REUSE_EXISTING") == "1"
if reuse_existing:
    if not (reports / "e3_summary.json").is_file():
        raise FileNotFoundError("E3 reuse requested but reports/e3_summary.json is missing")
    print("Reusing existing E3 outputs; no models were fit in this notebook run.")
else:
    if not delivery or not split_directory:
        raise RuntimeError("Set the approved delivery and split paths before running E3")
    runner = rq3_root / "scripts/run_e3_sequences.py"
    result = subprocess.run(
        [sys.executable, str(runner), "--delivery-root", delivery, "--split-directory", split_directory],
        cwd=repo_root, env=os.environ.copy(), text=True, capture_output=True, check=True,
    )
    print(result.stdout)
    if result.stderr:
        print(result.stderr)
summary = json.loads((reports / "e3_summary.json").read_text(encoding="utf-8"))
display({
    "stage status": summary["status"],
    "Train pitches / games": [summary["train_pitches"], summary["train_games"]],
    "Validation pitches / games": [summary["validation_pitches"], summary["validation_games"]],
    "no FS excluded": summary["no_fs_excluded"],
    "Train template shape / DBA iterations": [summary["template_shape"], summary["template_fit_scope"]["dba_iterations"]],
    "full Train × Validation distance matrix": [summary["distance_matrix_shape"], summary["distance_matrix_finite_pairs"]],
    "completed / planned fits": [summary["completed_fit_count"], summary["planned_fit_count"]],
    "Validation metrics / paired comparisons": [summary["validation_metric_rows"], summary["paired_validation_game_comparisons"]],
    "per-epoch Train loss rows / fits": [summary["metric_artifact_counts"]["training_loss_rows"], summary["metric_artifact_counts"]["training_loss_fit_count"]],
    "Test targets / predictions / metrics": [summary["test_target_values_parsed"], summary["test_predictions"], summary["test_metrics"]],
})
"""),
            _code("""with (reports / "e3_metrics.csv").open(encoding="utf-8", newline="") as source:
    metrics = list(csv.DictReader(source))
print("E3 Validation matrix")
display([{key: row[key] for key in ("model_id", "input_code", "target", "support", "macro_f1", "balanced_accuracy", "log_loss", "probabilities_available")}
         for row in metrics])
with (reports / "e3_paired_comparisons.csv").open(encoding="utf-8", newline="") as source:
    paired = list(csv.DictReader(source))
print("Descriptive D+ minus D game-level differences")
display(paired)
with (reports / "e3_fit_log.csv").open(encoding="utf-8", newline="") as source:
    fit_log = list(csv.DictReader(source))
display(fit_log)
with (reports / "e3_training_loss.csv").open(encoding="utf-8", newline="") as source:
    training_loss = list(csv.DictReader(source))
print("Train-only per-epoch loss curves for Q05-Q10")
"""),
            _code("""import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
for row_index, target in enumerate(("zone_id", "outside")):
    for column_index, representation in enumerate(("D", "D+")):
        axis = axes[row_index, column_index]
        selected = [row for row in training_loss
                    if row["target"] == target and row["input_code"] == representation]
        for model_id in ("Q05", "Q06", "Q07", "Q08", "Q09", "Q10"):
            curve = sorted((item for item in selected if item["model_id"] == model_id),
                           key=lambda item: int(item["epoch"]))
            if curve:
                axis.plot([int(item["epoch"]) for item in curve],
                          [float(item["train_loss"]) for item in curve], marker=".", label=model_id)
        axis.set_title(f"{target} · {representation}")
        axis.set_xlabel("Train epoch")
        axis.set_ylabel("Mean batch-weighted Train loss")
        axis.grid(alpha=.2)
        axis.legend(ncol=3, fontsize=8)
fig.suptitle("E3 Q05-Q10 Train-only learning curves (fixed 20 epochs)")
fig.tight_layout()
fig.savefig(reports / "figures/e3_training_loss.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
"""),
            _code("""import matplotlib.pyplot as plt

models = ("Q01", "Q02", "Q03", "Q04", "Q05", "Q06", "Q07", "Q08", "Q09", "Q10")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for axis, target, title in zip(axes, ("zone_id", "outside"), ("13-zone target", "Recorded inside/outside")):
    for offset, representation in ((-0.16, "D"), (0.16, "D+")):
        values = {row["model_id"]: float(row["macro_f1"]) for row in metrics
                  if row["target"] == target and row["input_code"] == representation}
        xs = [index + offset for index in range(len(models))]
        bars = axis.bar(xs, [values[model] for model in models], width=0.3,
                        label=representation, color="#3f6d8e" if representation == "D" else "#ba7b39")
        axis.bar_label(bars, fmt="%.3f", fontsize=7, padding=2, rotation=90)
    axis.set_xticks(range(len(models)), models)
    axis.set_title(title)
    axis.set_ylabel("Validation macro-F1 (fixed labels)")
    axis.grid(axis="y", alpha=.2)
    axis.legend()
fig.suptitle("E3 fixed D/D+ comparison on a shared detected-FS cohort")
fig.tight_layout()
fig.savefig(reports / "figures/e3_d_dplus_macro_f1.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
"""),
            _code("""assert summary.get("fit_matrix_status", summary["status"]) == "PASSED"
assert summary["completed_fit_count"] == summary["planned_fit_count"] == 40
assert summary["metric_artifact_counts"]["training_loss_rows"] == 480
assert summary["metric_artifact_counts"]["training_loss_fit_count"] == 24
assert len(training_loss) == 480
assert summary["distance_matrix_fit_scope"]["comparison_pairs"] == 1012 * 211
assert summary["distance_matrix_fit_scope"]["same_path_for_D_and_D_plus"] is True
assert summary["test_target_values_parsed"] == 0
assert summary["test_predictions"] == 0
assert summary["test_metrics"] == 0
q04 = [row for row in metrics if row["model_id"] == "Q04"]
assert len(q04) == 4 and all(row["log_loss"] == "" and row["probabilities_available"] == "False" for row in q04)
display({
    "E3 model-fit matrix": "PASSED",
    "E3 repair comparison": summary.get("repair_verification_status", "not applicable"),
    "E6/Test gate": "blocked pending independent E3 repair review" if summary["status"] != "PASSED" else "stage predecessor review required",
    "Q04 log loss": "not available; no calibrated probabilities",
    "Test used": 0,
})
"""),
            _markdown("""## E3 interpretation boundary

The display contains fixed Validation metrics and Train-only loss curves. D+ appends timing along the same geometry-derived Train-template path, so it tests incremental timing in this representation without changing the path. Model and game differences are descriptive, with only ten Validation games. This does not establish a generalizable timing effect. E3 predictions and metrics were replayed after correcting probability serialization; class predictions match, 12 log-loss values differ by at most 1.27e-8, and config_hash remains a result-sensitive run fingerprint. The deterministic fit_config_hash is used for freeze and replay checks. Independent review of the amendment is required before E6 or Test evaluation.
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
