"""Build the E8 summary notebook without reading Test labels or predictions."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/08_research_summary.ipynb"


def _cell(cell_type: str, source: str) -> dict:
    return {
        "cell_type": cell_type,
        "metadata": {},
        "source": source.splitlines(keepends=True),
        **({"outputs": [], "execution_count": None} if cell_type == "code" else {}),
    }


def build_notebook_payload() -> dict:
    cells = [
        _cell("markdown", """# RQ3 research status and limitations

This notebook reports E0–E6 Train/Validation evidence, the original E7 failure, and any separately authorized technical recovery. It reads reports only. It does not open Test labels or the prediction file.

The original one-time E7 execution and its failure amendment remain part of the record. If present, the recovery reports describe technical rescoring of the already frozen predictions under a separate scoped authorization; they do not replace the original failure or represent an independent evaluation.
"""),
        _cell("markdown", "## E0–E6 evidence\nThe counts below describe completed audits and Train/Validation work. They do not include Test score values."),
        _cell("code", """from pathlib import Path
import csv
import json
from IPython.display import HTML, display

ROOT = Path.cwd() / "analysis/rq3_modeling"
REPORTS = ROOT / "reports"

def read_json(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))

def read_csv(name):
    with (REPORTS / name).open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))

e0 = read_json("data_audit.json")
stage_specs = {
    "E1": ("e1_summary.json", "completed_model_target_input_fits"),
    "E2": ("e2_summary.json", "completed_fits"),
    "E3": ("e3_summary.json", "completed_fit_count"),
    "E4": ("e4_summary.json", "completed_fit_count"),
    "E5": ("e5_summary.json", "completed_fit_count"),
}
stage_rows = [{"stage": "E0", "status": e0["audit_status"], "evidence_count": "source/prefix contract"}]
for stage, (filename, count_key) in stage_specs.items():
    summary = read_json(filename)
    stage_rows.append({"stage": stage, "status": summary["status"], "evidence_count": summary.get(count_key, "")})
e6 = read_json("e6_summary.json")
stage_rows.append({"stage": "E6", "status": e6["status"],
                   "evidence_count": f"{e6['paired_comparison_rows']} paired Validation rows; {e6['e7_frozen_unique_conditions']} frozen conditions"})
for row in stage_rows:
    print(f"{row['stage']}: {row['status']} — {row['evidence_count']}")
"""),
        _cell("markdown", "## E7 outcome\nThis is a failure/status summary only. No Test performance values are included."),
        _cell("code", """amendment = read_json("e7_post_target_failure_amendment.json")
assert amendment["rescore_permitted"] is False
assert amendment["candidate_metric_values_persisted_or_exposed"] is False
assert amendment["persisted_outputs"]["metrics_csv"] is False

e7_summary = {
    "stage": "E7",
    "status": amendment["amendment_status"],
    "attempts": amendment["target_evaluation_attempts"],
    "test_target_rows_accessed_once": amendment["test_target_rows_accessed_once"],
    "prediction_rows_persisted": amendment["prediction_rows"],
    "prediction_artifact_has_truth_column": amendment["prediction_artifact_has_truth_column"],
    "candidate_metric_objects_computed_in_memory": amendment["candidate_metric_objects_computed_in_memory"],
    "persisted_metric_rows": 0,
    "persisted_metric_tables": 0,
    "failure": amendment["failure"]["message"],
    "rescore_permitted": amendment["rescore_permitted"],
    "amendment_sha256": __import__("hashlib").sha256(
        (REPORTS / "e7_post_target_failure_amendment.json").read_bytes()
    ).hexdigest(),
}
(REPORTS / "e8_summary.json").write_text(
    json.dumps({"stage_evidence": stage_rows, "e7": e7_summary}, ensure_ascii=False, indent=2, sort_keys=True) + "\\n",
    encoding="utf-8",
)
with (REPORTS / "e8_stage_status.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=("stage", "status", "evidence_count"), lineterminator="\\n")
    writer.writeheader()
    writer.writerows(stage_rows)
print(json.dumps(e7_summary, ensure_ascii=False, indent=2))
"""),
        _cell("markdown", "## Scoped technical recovery\nThis section reads the recovery report tables only. It preserves the original failure amendment and identifies any result as technical rescoring of existing predictions, not as an independent evaluation."),
        _cell("code", """recovery_dir = REPORTS / "e7_recovery"
recovery_audit_path = recovery_dir / "recovery_audit.json"
recovery_summary = {"status": "NOT_RUN", "metrics_rows": 0, "paired_rows": 0}
if recovery_audit_path.is_file():
    recovery_audit = json.loads(recovery_audit_path.read_text(encoding="utf-8"))
    recovery_metrics = read_csv("e7_recovery/e7_metrics.csv")
    recovery_confusion = read_csv("e7_recovery/e7_confusion_matrices.csv")
    recovery_pairs = read_csv("e7_recovery/e7_paired_comparisons.csv")
    assert recovery_audit["original_rescore_permitted"] is False
    assert recovery_audit["independent_evaluation"] is False
    assert recovery_audit["recovery_type"] == "E7_EXISTING_PREDICTION_RECOVERY"
    assert recovery_audit["original_rescore_permitted"] is False
    assert recovery_audit["original_failure"]["assembled_candidate"] == {"model_id": "Q04", "input_code": "D+"}
    assert recovery_audit["original_failure"]["frozen_pair_winner"] == {
        "model_id": "Q06", "left_input": "D", "right_input": "D+"}
    assert recovery_audit["original_failure"]["original_metric_tables_persisted"] is False
    assert len(recovery_metrics) == 26
    assert sum(row["cohort"] == "full_test_333" for row in recovery_metrics) == 4
    assert sum(row["cohort"] == "fs_prefix_321" for row in recovery_metrics) == 22
    assert len(recovery_confusion) == 195
    assert len(recovery_pairs) == 6
    assert all(int(row["n_common_pitches"]) == 321 and int(row["n_test_games"]) == 13 for row in recovery_pairs)
    recovery_summary = {
        "status": recovery_audit["recovery_status"],
        "recovery_type": recovery_audit["recovery_type"],
        "independent_evaluation": recovery_audit["independent_evaluation"],
        "target_rows_accessed": recovery_audit["target_access_rows"],
        "metrics_rows": len(recovery_metrics),
        "original_e7_metric_rows_persisted": e7_summary["persisted_metric_rows"],
        "full_test_333_rows": sum(row["cohort"] == "full_test_333" for row in recovery_metrics),
        "fs_prefix_321_rows": sum(row["cohort"] == "fs_prefix_321" for row in recovery_metrics),
        "confusion_matrix_rows": len(recovery_confusion),
        "paired_rows": len(recovery_pairs),
        "original_rescore_permitted": recovery_audit["original_rescore_permitted"],
        "original_failure_cause": recovery_audit["original_failure"]["cause"],
        "recovery_audit_sha256": __import__("hashlib").sha256(recovery_audit_path.read_bytes()).hexdigest(),
    }
    print("Original E7 persisted metric rows: 0; separate technical recovery metric rows: 26")
    print("Original failure: P05/zone_id selected Q04/D+ instead of the frozen Q06/D vs Q06/D+ pair")
    print(json.dumps(recovery_summary, ensure_ascii=False, indent=2))
    from html import escape
    def display_report_table(rows, columns):
        head = "".join(f"<th>{escape(column)}</th>" for column in columns)
        body = "".join("<tr>" + "".join(
            f"<td>{escape(str(row.get(column, '')))}</td>" for column in columns
        ) + "</tr>" for row in rows)
        display(HTML(
            "<div style='overflow-x:auto'><table style='border-collapse:collapse;font-size:12px'>"
            f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
        ))

    display_report_table(recovery_metrics, (
        "stage", "model_id", "input_code", "target", "cohort", "n_pitches", "n_games",
        "accuracy", "macro_f1", "balanced_accuracy", "log_loss",
    ))
    display_report_table(recovery_pairs, (
        "comparison_id", "model_id", "target", "left_input", "right_input",
        "n_common_pitches", "n_test_games", "delta_macro_f1_right_minus_left",
        "bootstrap_macro_f1_ci_low", "bootstrap_macro_f1_ci_high",
    ))
    display_report_table(recovery_confusion, (
        "stage", "model_id", "input_code", "target", "cohort", "true_class_id",
        "true_class_support", "predicted_0", "predicted_1", "predicted_2", "predicted_3",
        "predicted_4", "predicted_5", "predicted_6", "predicted_7", "predicted_8",
        "predicted_9", "predicted_10", "predicted_11", "predicted_12",
    ))

    import matplotlib.pyplot as plt
    fs_metrics = [row for row in recovery_metrics if row["cohort"] == "fs_prefix_321"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharex=False)
    target_titles = {"zone_id": "13-zone", "outside": "inside/outside"}
    target_colors = {"zone_id": "#3c7898", "outside": "#c17b36"}
    for axis, target in zip(axes, ("zone_id", "outside")):
        selected = sorted((row for row in fs_metrics if row["target"] == target),
                          key=lambda row: float(row["macro_f1"]))
        labels = [f"{row['stage']} / {row['model_id']} / {row['input_code']}" for row in selected]
        scores = [float(row["macro_f1"]) for row in selected]
        y = list(range(len(selected)))
        axis.barh(y, scores, color=target_colors[target], alpha=0.9)
        axis.set_yticks(y, labels, fontsize=7)
        axis.set_xlabel("Macro-F1")
        axis.set_title(f"{target_titles[target]} · shared FS-prefix cohort (321)")
        axis.grid(axis="x", alpha=0.2)
    fig.suptitle("E7 technical recovery: FS-prefix macro-F1 by frozen condition")
    fig.tight_layout()
    display(fig)
    plt.close(fig)

    confusion_specs = (
        ("zone_id", "E3", "Q06", "D+", tuple(range(13)), "P05 frozen winner · Q06/D+ · 13-zone"),
        ("outside", "E3", "Q08", "D+", (0, 1), "P05 frozen winner · Q08/D+ · inside/outside"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for axis, (target, stage, model_id, input_code, class_ids, title) in zip(axes, confusion_specs):
        selected = [row for row in recovery_confusion if row["cohort"] == "fs_prefix_321" and
                    row["target"] == target and row["stage"] == stage and
                    row["model_id"] == model_id and row["input_code"] == input_code]
        selected = sorted(selected, key=lambda row: int(row["true_class_id"]))
        matrix = [[int(row[f"predicted_{class_id}"]) for class_id in class_ids] for row in selected]
        image = axis.imshow(matrix, cmap="Blues", interpolation="nearest")
        axis.set_xticks(range(len(class_ids)), class_ids)
        axis.set_yticks(range(len(class_ids)), class_ids)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_title(title)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.suptitle("E7 technical recovery confusion matrices · 321-pitch FS cohort")
    fig.tight_layout()
    display(fig)
    plt.close(fig)

    paired = sorted(recovery_pairs,
                    key=lambda row: (row["comparison_id"], row["target"], row["model_id"]))
    estimates = [float(row["delta_macro_f1_right_minus_left"]) for row in paired]
    ci_low = [float(row["bootstrap_macro_f1_ci_low"]) for row in paired]
    ci_high = [float(row["bootstrap_macro_f1_ci_high"]) for row in paired]
    labels = [f"{row['comparison_id']} · {row['target']} · {row['model_id']}" for row in paired]
    y = list(range(len(paired)))
    errors = [[max(0.0, estimate - low) for estimate, low in zip(estimates, ci_low)],
              [max(0.0, high - estimate) for estimate, high in zip(estimates, ci_high)]]
    fig, axis = plt.subplots(figsize=(10, 5))
    axis.errorbar(estimates, y, xerr=errors, fmt="o", color="#345f78",
                  ecolor="#7f9ba8", capsize=3, linewidth=1.1)
    axis.axvline(0, color="#777777", linewidth=0.8, linestyle="--")
    axis.set_yticks(y, labels, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("Macro-F1 difference (right − left), 95% whole-game bootstrap CI")
    axis.set_title("E7 paired comparisons · shared 321 pitches / 13 games")
    axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    display(fig)
    plt.close(fig)
else:
    print("No separately authorized E7 technical recovery report is present.")

e8_summary = json.loads((REPORTS / "e8_summary.json").read_text(encoding="utf-8"))
e8_summary["e7_recovery"] = recovery_summary
(REPORTS / "e8_summary.json").write_text(
    json.dumps(e8_summary, ensure_ascii=False, indent=2, sort_keys=True) + "\\n", encoding="utf-8"
)
"""),
        _cell("markdown", """## Interpretation

E0–E6 provide the completed source audit and fixed Train/Validation evidence. The original E7 run did not persist metric tables because pair assembly failed after the one-time target access. The amendment continues to record `rescore_permitted=false`. Any separately authorized recovery is technical rescoring of the existing prediction artifact, keeps the 333-pitch E1 context cohort separate from the 321-pitch FS-prefix cohort, and is not an independent evaluation.

The archived pre-run selection lock, prediction artifact, and post-target failure amendment remain unchanged. The recovery has its own scoped authorization, access marker, audit, and report directory.
"""),
    ]
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.12"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    notebook = build_notebook_payload()
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"built {NOTEBOOK.name} with {sum(cell['cell_type']=='code' for cell in notebook['cells'])} code cells")


if __name__ == "__main__":
    main()
