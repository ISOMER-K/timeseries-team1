"""Build the E6 Validation selection, paired-comparison and lock notebook."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/06_exploratory_selection.ipynb"


def _markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def _code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(keepends=True)}


def main() -> None:
    notebook = {
        "cells": [
            _markdown("""# RQ3 E6 | Validation pairing, uncertainty and frozen candidates

E6 compares all seven predeclared comparison groups (P01–P07) on the shared 211-pitch, 10-game Validation cohort. Intervals resample complete games 10,000 times. The report also includes separate QC-only and padding-only controls and a posthoc three-seed stability diagnostic selected from already observed E5 Validation scores.

The selection policy preserves both sides of each chosen matched pair and includes the top candidate from each tabular, aligned-sequence D+, and original-time R/K track. These rules were written after E1–E5 Validation results had been seen; numeric thresholds were not specified beforehand. The frozen lock is pending independent review. This notebook reads E6 Validation outputs only; Test targets and predictions remain closed.
"""),
            _code("""import csv
import json
from pathlib import Path
from IPython.display import display

working = Path.cwd()
repo_root = next((path for path in (working, *working.parents)
                  if (path / "analysis/rq3_modeling/reports/e6_summary.json").is_file()), None)
if repo_root is None:
    raise FileNotFoundError("repository root containing E6 outputs was not found")
rq3_root = repo_root / "analysis/rq3_modeling"
reports = rq3_root / "reports"

def read_rows(filename):
    with (reports / filename).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))

summary = json.loads((reports / "e6_summary.json").read_text(encoding="utf-8"))
lock = json.loads((reports / "selection_lock.json").read_text(encoding="utf-8"))
paired = read_rows("e6_paired_comparisons.csv")
diagnostics = read_rows("e6_diagnostic_metrics.csv")
stability = read_rows("e6_seed_stability_metrics.csv")
rankings = read_rows("e6_candidate_rankings.csv")
frozen = read_rows("e6_e7_frozen_candidates.csv")
fit_log = read_rows("e6_fit_log.csv")
print("E6 execution and selection-lock status")
display({
    "status": summary["status"], "common Validation pitches/games": [summary["common_validation_pitches"], summary["common_validation_games"]],
    "P01–P07 paired rows": summary["paired_comparison_rows"], "QC/padding fits": summary["diagnostic_fit_count"],
    "additional seed fits": summary["seed_stability_refits"], "frozen conditions": len(frozen),
    "registry attempts/models": [summary["registry_coverage"]["attempt_count"], summary["registry_coverage"]["model_count"]],
    "lock": lock["lock_status"], "lock SHA-256": lock["lock_sha256"],
    "Test target values/predictions/metrics": [summary["test_target_values_parsed"], summary["test_predictions"], summary["test_metrics"]],
})
assert summary["status"] == "PASSED"
assert summary["paired_comparison_rows"] == 40
assert all(int(row["n_common_pitches"]) == 211 and int(row["n_validation_games"]) == 10 for row in paired)
assert {row["comparison_id"] for row in paired} == {f"P{i:02d}" for i in range(1, 8)}
assert lock["lock_status"] == "FROZEN_PENDING_INDEPENDENT_REVIEW" and lock["e7_authorized"] is False
assert summary["test_target_values_parsed"] == summary["test_predictions"] == summary["test_metrics"] == 0
frozen_conditions = {(row["stage"], row["model_id"], row["input_code"], row["target"]) for row in frozen}
winner_conditions = {(row["stage"], row["model_id"], row["input_code"], row["target"])
                     for row in lock["candidate_track_winners"]}
assert winner_conditions <= frozen_conditions
for pair in lock["matched_pair_winners"]:
    assert (pair["stage"], pair["model_id"], pair["left_input"], pair["target"]) in frozen_conditions
    assert (pair["stage"], pair["model_id"], pair["right_input"], pair["target"]) in frozen_conditions
assert all(row["fit_config_hash"] for row in frozen)
"""),
            _code("""print("All paired Validation estimates; game-cluster percentile intervals are descriptive")
display([
    {key: row[key] for key in ("comparison_id", "model_id", "target", "left_input", "right_input",
                                "n_common_pitches", "n_validation_games", "delta_macro_f1_right_minus_left",
                                "bootstrap_macro_f1_ci_low", "bootstrap_macro_f1_ci_high",
                                "delta_log_loss_right_minus_left", "probabilities_available_both")}
    for row in paired
])

print("Track rankings and fixed matched-pair selection")
display([row for row in rankings if row["rank"] == "1"])
print("Frozen conditions include B1/B2, every track winner, and both members of each selected matched pair")
display([{key: row[key] for key in ("target", "stage", "model_id", "input_code", "roles", "paired_set_ids", "fit_config_hash")}
         for row in frozen])
"""),
            _code("""import matplotlib.pyplot as plt

ordered = sorted(paired, key=lambda row: (row["comparison_id"], row["target"], row["model_id"]))
labels = [f"{row['comparison_id']} · {row['target']} · {row['model_id']}" for row in ordered]
estimate = [float(row["delta_macro_f1_right_minus_left"]) for row in ordered]
low = [float(row["bootstrap_macro_f1_ci_low"]) for row in ordered]
high = [float(row["bootstrap_macro_f1_ci_high"]) for row in ordered]
y = list(range(len(ordered)))
fig, axis = plt.subplots(figsize=(12, max(10, len(ordered) * 0.30)))
axis.errorbar(estimate, y, xerr=[[value - lo for value, lo in zip(estimate, low)],
                                 [hi - value for value, hi in zip(estimate, high)]],
              fmt="o", markersize=3.2, color="#345f78", ecolor="#7f9ba8", capsize=1.5, linewidth=0.9)
axis.axvline(0, color="#777777", linewidth=0.8, linestyle="--")
axis.set_yticks(y, labels, fontsize=7)
axis.invert_yaxis()
axis.set_xlabel("Macro-F1 difference (right − left); 95% game-cluster bootstrap interval")
axis.set_title("E6 Validation paired comparisons (exploratory, same-pitch cohort)")
axis.grid(axis="x", alpha=.18)
fig.tight_layout()
figure_path = reports / "figures/e6_paired_game_bootstrap.png"
figure_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(figure_path, dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
"""),
            _code("""print("E6 diagnostics and posthoc stability records")
display(diagnostics)
display(stability)
display(fit_log)
assert len(diagnostics) == 4
assert len(stability) == 6
assert len(fit_log) == 8
assert all(row["status"] == "DONE" for row in fit_log)
display({
    "diagnostic Train/Validation metric rows": len(diagnostics),
    "stability rows including existing seed 42": len(stability),
    "new fit attempts": len(fit_log),
    "numeric selection thresholds were preexisting": lock["numeric_thresholds_preexisting"],
    "selection is exploratory/posthoc": lock["selection_is_exploratory"],
    "Test remains closed": summary["test_predictions"] == summary["test_metrics"] == 0,
})
"""),
            _markdown("""## Interpretation boundary

The paired confidence intervals describe resampling variation across ten Validation games; they are exploratory and have no multiplicity adjustment. The three-seed candidates were chosen after inspecting E5 Validation scores. The top-track and matched-pair candidates are both frozen so the eventual Test report can show the selected tracks and their controlled ablations. No Test result is available at this stage.
"""),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", NOTEBOOK)


if __name__ == "__main__":
    main()
