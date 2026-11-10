"""Build Notebook 05 for the completed E4 geometry and E5 R/K comparisons."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/05_realtime_R.ipynb"


def _markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def _code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def main() -> None:
    notebook = {
        "cells": [
            _markdown("""# RQ3 E4–E5 | original-time geometry R and normalized keypoints K

## E4: D matched control vs original-time R

E4 uses the same Train/Validation FS prefixes, Q05–Q08 families, seed and fit budget across D_matched, R_no_time and R_time. D_matched and R_no_time share 59 geometry/mask channels; R_time adds elapsed and delta-t. After an independent review found intermediate padding leakage in Q05/Q06, their 12 affected fits were repeated with masks after every convolution and activation. Q07/Q08 packed-sequence fits were retained. All 24 final conditions are complete; 480 epoch-wise Train losses are recorded.

## E5: R vs K with time ablation

The fixed 16-fit comparison is Q06/TCN and Q07/GRU × R_no_time/R_time/K_no_time/K_time × zone_id/outside. Q11/ST-GCN adds two K_time fits with the verified 12-node role order and a fixed symmetric graph. R and K use the same pitch/FS prefix/time axis, source confidence, valid/interpolated/source-observed/confidence-observed/padding masks, Train-only scaling, seed and 20-epoch budget. K is reconstructed from FS-cropped `xy_raw` using the project's PKH pelvis origin and prefix torso scale; full-clip `pose.A` is not used.

K has 24 coordinate channels while R has 17 geometry channels. The input dimensions and model capacities differ, so R/K differences do not isolate a pure timing effect. Time/no-time comparisons are controlled within each representation. All metrics are descriptive Validation results on ten games; Test targets and predictions remain closed.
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
                  if (path / "analysis/rq3_modeling/reports/e0_summary.json").is_file()
                  or (path / "analysis/rq3_modeling/reports/e3_summary.json").is_file()), None)
if repo_root is None:
    raise FileNotFoundError("repository root containing completed E3 reports was not found")
rq3_root = repo_root / "analysis/rq3_modeling"
reports = rq3_root / "reports"
delivery = os.environ.get("TIMESERIES_RQ3_DELIVERY")
split_directory = os.environ.get("TIMESERIES_RQ3_SPLIT_DIRECTORY")
if not delivery or not split_directory:
    raise RuntimeError("Set the approved delivery and split paths before running E4/E5")

reuse_e4 = os.environ.get("TIMESERIES_RQ3_E4_REUSE_EXISTING") == "1"
if reuse_e4:
    e4 = json.loads((reports / "e4_summary.json").read_text(encoding="utf-8"))
    if e4.get("status") != "PASSED":
        raise RuntimeError("E4 reuse mode requires the corrected 24-condition result")
    print("Displaying corrected E4 results; no E4 fits are started.")
else:
    result = subprocess.run(
        [sys.executable, str(rq3_root / "scripts/run_e4_realtime.py"), "--delivery-root", delivery, "--split-directory", split_directory],
        cwd=repo_root, env=os.environ.copy(), text=True, capture_output=True, check=True,
    )
    print(result.stdout)
    e4 = json.loads((reports / "e4_summary.json").read_text(encoding="utf-8"))

reuse_e5 = os.environ.get("TIMESERIES_RQ3_E5_REUSE_EXISTING") == "1"
if reuse_e5:
    e5 = json.loads((reports / "e5_summary.json").read_text(encoding="utf-8"))
    if e5.get("status") != "PASSED":
        raise RuntimeError("E5 reuse mode requires all 18 fixed fits to pass")
    print("Displaying completed E5 results; no E5 fits are started.")
else:
    result = subprocess.run(
        [sys.executable, str(rq3_root / "scripts/run_e5_realtime.py"), "--delivery-root", delivery, "--split-directory", split_directory],
        cwd=repo_root, env=os.environ.copy(), text=True, capture_output=True, check=True,
    )
    print(result.stdout)
    e5 = json.loads((reports / "e5_summary.json").read_text(encoding="utf-8"))

display({
    "E4 status / fits / loss rows": [e4["status"], e4["completed_fit_count"], e4["training_loss_rows"]],
    "E5 status / fits / paired rows / loss rows": [e5["status"], e5["completed_fit_count"], e5["paired_comparison_rows"], e5["training_loss_rows"]],
    "E5 shared Train/Validation cohort": [e5["train_pitches"], e5["train_games"], e5["validation_pitches"], e5["validation_games"]],
    "E5 input channel counts": e5["channel_counts"],
    "Q11 adjacency status": [e5["q11"]["status"], e5["q11"]["adjacency_symmetric"], e5["q11"]["self_loops"]],
    "Test targets / predictions / metrics": [e5["test_target_values_parsed"], e5["test_predictions"], e5["test_metrics"]],
})
"""),
            _code("""def read_rows(filename):
    with (reports / filename).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))

e4_metrics = read_rows("e4_metrics.csv")
e4_pairs = read_rows("e4_paired_comparisons.csv")
e5_metrics = read_rows("e5_metrics.csv")
e5_pairs = read_rows("e5_paired_comparisons.csv")
e5_fits = read_rows("e5_fit_log.csv")
print("E4 Validation matrix")
display([{key: row[key] for key in ("model_id", "input_code", "target", "support", "macro_f1", "balanced_accuracy", "log_loss")}
         for row in e4_metrics])
print("E5 Validation matrix — time/no-time ablation and Q11 K_time")
display([{key: row[key] for key in ("model_id", "input_code", "target", "support", "macro_f1", "balanced_accuracy", "log_loss")}
         for row in e5_metrics])
print("E5 descriptive paired game comparisons")
display(e5_pairs)
display(e5_fits)
"""),
            _code("""import matplotlib.pyplot as plt

e4_losses = read_rows("e4_training_loss.csv")
fig, axes = plt.subplots(4, 2, figsize=(13, 14), sharex=True)
for row_index, model_id in enumerate(("Q05", "Q06", "Q07", "Q08")):
    for column, target in enumerate(("zone_id", "outside")):
        axis = axes[row_index, column]
        for input_code, color in (("D_matched", "#3f6d8e"), ("R_no_time", "#638f5f"), ("R_time", "#ba7b39")):
            rows = [item for item in e4_losses if item["model_id"] == model_id and item["target"] == target and item["input_code"] == input_code]
            rows.sort(key=lambda item: int(item["epoch"]))
            axis.plot([int(item["epoch"]) for item in rows], [float(item["train_loss"]) for item in rows], label=input_code, color=color, linewidth=1.5)
        axis.set_title(f"E4 {model_id} · {target}")
        axis.set_ylabel("Train weighted cross-entropy")
        axis.grid(alpha=.2)
        if row_index == 0:
            axis.legend(fontsize=8)
for axis in axes[-1, :]: axis.set_xlabel("fixed training epoch")
fig.tight_layout()
fig.savefig(reports / "figures/e4_training_loss.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)

e5_losses = read_rows("e5_training_loss.csv")
fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
colors = {"R_no_time": "#638f5f", "R_time": "#ba7b39", "K_no_time": "#8b6da8", "K_time": "#3f6d8e"}
for row_index, model_id in enumerate(("Q06", "Q07", "Q11")):
    for column, target in enumerate(("zone_id", "outside")):
        axis = axes[row_index, column]
        model_inputs = ("K_time",) if model_id == "Q11" else ("R_no_time", "R_time", "K_no_time", "K_time")
        for input_code in model_inputs:
            rows = [item for item in e5_losses if item["model_id"] == model_id and item["target"] == target and item["input_code"] == input_code]
            rows.sort(key=lambda item: int(item["epoch"]))
            axis.plot([int(item["epoch"]) for item in rows], [float(item["train_loss"]) for item in rows], label=input_code, color=colors[input_code], linewidth=1.5)
        axis.set_title(f"E5 {model_id} · {target}")
        axis.set_ylabel("Train weighted cross-entropy")
        axis.grid(alpha=.2)
        if row_index == 0:
            axis.legend(fontsize=8)
for axis in axes[-1, :]: axis.set_xlabel("fixed training epoch")
fig.suptitle("E5 per-epoch Train losses (Validation not used for selection)")
fig.tight_layout()
fig.savefig(reports / "figures/e5_training_loss.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
"""),
            _code("""assert e4["status"] == "PASSED"
assert e4["planned_fit_count"] == e4["completed_fit_count"] == 24
assert e4["padding_replay"]["refit_count"] == 12
assert e5["status"] == "PASSED"
assert e5["planned_fit_count"] == e5["completed_fit_count"] == 18
assert e5["failed_fit_count"] == 0
assert e5["validation_metric_rows"] == 18
assert e5["paired_comparison_rows"] == 16
assert e5["training_loss_rows"] == 18 * 20
assert e5["q11"]["status"] == "DONE"
assert e5["q11"]["adjacency_symmetric"] and e5["q11"]["self_loops"]
assert e5["shared_validation_cohort"] == 211 and e5["shared_validation_games"] == 10
assert e5["prefixes_over_predeclared_max"] == 0
assert e5["test_target_values_parsed"] == 0
assert e5["test_predictions"] == 0
assert e5["test_metrics"] == 0
display({"E4 gate": "PASSED", "E5 gate": "PASSED", "E5 fits": 18, "E5 paired comparisons": 16,
         "Q11 graph/mask checked": True, "Test used": 0,
         "interpretation": "R/K differences combine representation and input-dimension changes; time ablations are within each representation."})
"""),
            _markdown("""## E5 interpretation boundary

E5 compares geometry features with prefix-rebuilt normalized coordinates; the input representations and channel counts differ. Results are descriptive on ten Validation games, not a causal estimate of timing or generalization. The same 53-game cohort, target mappings, fixed budgets and predeclared model matrix are used for these Validation comparisons; selection and E6 have not started. Test remains frozen.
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
