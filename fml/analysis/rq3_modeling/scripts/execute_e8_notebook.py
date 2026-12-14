"""Execute Notebook 08 as a status/reporting notebook without reading Test inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from execute_e0_notebooks import execute_notebook

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/08_research_summary.ipynb"
REPORTS = ROOT / "reports"
MANIFEST = REPORTS / "notebook_execution.json"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Notebook 08 requires Python 3.12")
    if not NOTEBOOK.is_file():
        raise FileNotFoundError("run build_e8_notebook.py before executing E8")
    cells_executed = execute_notebook(NOTEBOOK, timeout=args.timeout)
    notebook = _read_json(NOTEBOOK)
    errors = [output for cell in notebook["cells"] if cell.get("cell_type") == "code"
              for output in cell.get("outputs", []) if output.get("output_type") == "error"]
    if errors:
        raise RuntimeError(f"Notebook 08 contains {len(errors)} error output(s)")
    summary = _read_json(REPORTS / "e8_summary.json")
    amendment = _read_json(REPORTS / "e7_post_target_failure_amendment.json")
    if summary["e7"]["rescore_permitted"] is not False or amendment["rescore_permitted"] is not False:
        raise RuntimeError("E8 must preserve the one-time Test-access prohibition")
    if summary["e7"]["persisted_metric_tables"] != 0:
        raise RuntimeError("E8 may not claim a persisted Test metric table")
    if summary["e7"].get("persisted_metric_rows") != 0:
        raise RuntimeError("E8 must keep original E7 persisted metric rows at zero")

    recovery_audit_path = REPORTS / "e7_recovery/recovery_audit.json"
    recovery_audit = _read_json(recovery_audit_path) if recovery_audit_path.is_file() else None
    recovery_summary = summary.get("e7_recovery", {"status": "NOT_RUN", "metrics_rows": 0, "paired_rows": 0})
    if recovery_audit is not None:
        metrics_path = REPORTS / "e7_recovery/e7_metrics.csv"
        confusion_path = REPORTS / "e7_recovery/e7_confusion_matrices.csv"
        paired_path = REPORTS / "e7_recovery/e7_paired_comparisons.csv"
        with metrics_path.open("r", encoding="utf-8-sig", newline="") as source:
            metric_rows = list(csv.DictReader(source))
        with paired_path.open("r", encoding="utf-8-sig", newline="") as source:
            paired_rows = list(csv.DictReader(source))
        with confusion_path.open("r", encoding="utf-8-sig", newline="") as source:
            confusion_rows = list(csv.DictReader(source))
        if recovery_audit.get("original_rescore_permitted") is not False:
            raise RuntimeError("E8 must preserve the original E7 no-rescore amendment")
        if recovery_audit.get("independent_evaluation") is not False:
            raise RuntimeError("E8 must identify E7 recovery as technical rescoring, not an independent evaluation")
        if (len(metric_rows) != 26 or len(paired_rows) != 6 or len(confusion_rows) != 195 or
                recovery_summary.get("metrics_rows") != 26 or recovery_summary.get("paired_rows") != 6):
            raise RuntimeError("E8 recovery summary does not match the persisted recovery reports")
        if (recovery_summary.get("original_e7_metric_rows_persisted") != 0 or
                recovery_summary.get("confusion_matrix_rows") != 195):
            raise RuntimeError("E8 must distinguish original E7 metric rows from separate recovery reports")
        if recovery_summary.get("original_rescore_permitted") is not False:
            raise RuntimeError("E8 recovery summary must retain rescore_permitted=false for the original attempt")

    manifest = _read_json(MANIFEST) if MANIFEST.is_file() else {}
    by_name = {item["notebook"]: item for item in manifest.get("notebooks", [])}
    by_name[NOTEBOOK.name] = {"notebook": NOTEBOOK.name, "code_cells_executed": cells_executed, "errors": 0}
    manifest.update({
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "runner_python": platform.python_version(),
        "notebooks": list(by_name.values()),
        "e7_status": "FAILED_AFTER_TARGET_ACCESS_PAIR_ASSEMBLY",
        "e7_failure_amendment_sha256": hashlib.sha256((REPORTS / "e7_post_target_failure_amendment.json").read_bytes()).hexdigest(),
        "e7_test_predictions": amendment["prediction_rows"],
        "e7_test_target_values_parsed": amendment["test_target_rows_accessed_once"],
        "e7_preflight_test_count": amendment["preflight_test_count"],
        "e7_candidate_metric_objects_computed_in_memory": amendment["candidate_metric_objects_computed_in_memory"],
        "e7_test_metric_rows_persisted": 0,
        "e7_original_metric_rows_persisted": summary["e7"]["persisted_metric_rows"],
        "e7_test_metric_values_exposed": False,
        "e7_rescore_permitted": False,
        "e7_prediction_sha256": amendment["prediction_artifact_sha256"],
        "e7_target_access_marker_sha256": amendment["target_access_marker_sha256"],
        "e7_notebook_test_access": "Notebook 08 read the failure amendment and recovery reports only; it did not open Test labels or predictions",
        "e7_recovery_status": recovery_summary.get("status", "NOT_RUN"),
        "e7_recovery_metrics_rows": recovery_summary.get("metrics_rows", 0),
        "e7_recovery_paired_rows": recovery_summary.get("paired_rows", 0),
        "e7_recovery_confusion_matrix_rows": recovery_summary.get("confusion_matrix_rows", 0),
        "e7_recovery_is_independent_evaluation": False,
        "e8_status": "PASSED_REPORTING_ONLY",
        "e8_notebook_status": "PASSED_CLEAN_EXECUTION",
        "e8_code_cells_executed": cells_executed,
        "e8_post_access_regression_suite": amendment["code_correction_after_target_access"]["full_test_suite"],
        "test_predictions": amendment["prediction_rows"],
        "test_target_values_parsed": amendment["test_target_rows_accessed_once"],
        "test_metrics_persisted": 0,
    })
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "notebook": NOTEBOOK.name,
        "code_cells_executed": cells_executed,
        "errors": 0,
        "e7_status": manifest["e7_status"],
        "target_rows_accessed_once": manifest["e7_test_target_values_parsed"],
        "prediction_rows_persisted": manifest["e7_test_predictions"],
        "metric_rows_persisted": 0,
        "original_e7_metric_rows_persisted": manifest["e7_original_metric_rows_persisted"],
        "recovery_metric_rows_persisted": manifest["e7_recovery_metrics_rows"],
        "recovery_confusion_matrix_rows": manifest["e7_recovery_confusion_matrix_rows"],
        "recovery_paired_rows": manifest["e7_recovery_paired_rows"],
        "rescore_permitted": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
