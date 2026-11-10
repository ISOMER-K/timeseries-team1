"""Build the E8 research-status notebook without reading Test labels or scores."""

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


def main() -> None:
    cells = [
        _cell("markdown", """# RQ3 research status and limitations

This notebook reports E0–E6 Train/Validation evidence and the final E7 execution state. It reads only audit/summary JSON and the post-target failure amendment. It does not open the Test labels or prediction file and does not calculate or display Test scores.

The one authorized Test-target access was consumed. The runner persisted targetless predictions, opened the fixed target rows once, and computed per-candidate metric objects in memory; a frozen P05 pairing error interrupted report writing. No metric values were persisted or exposed, and the amendment prohibits rescoring.
"""),
        _cell("markdown", "## E0–E6 evidence\nThe counts below describe completed audits and Train/Validation work. They do not include Test score values."),
        _cell("code", """from pathlib import Path
import csv
import json

ROOT = Path.cwd() / "analysis/rq3_modeling"
REPORTS = ROOT / "reports"

def read_json(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))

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
    writer = csv.DictWriter(stream, fieldnames=("stage", "status", "evidence_count"))
    writer.writeheader()
    writer.writerows(stage_rows)
print(json.dumps(e7_summary, ensure_ascii=False, indent=2))
"""),
        _cell("markdown", """## Interpretation

E0–E6 provide the completed source audit and fixed Train/Validation evidence. E7 did not produce a persisted metric table because its paired-comparison assembler selected the first frozen D+ candidate instead of the model ID in the locked P05 winner. The pair lookup was corrected after the one-time Test access and verified only with synthetic fixtures. The correction does not permit another Test scoring run.

The archived pre-run selection lock remains unchanged. The post-target failure amendment binds the lock, reservations, authorization, target-access marker, prediction artifact, counts, exact pair error, and post-access code correction.
"""),
    ]
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.12"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"built {NOTEBOOK.name} with {sum(cell['cell_type']=='code' for cell in cells)} code cells")


if __name__ == "__main__":
    main()
