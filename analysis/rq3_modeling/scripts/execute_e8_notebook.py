"""Execute Notebook 08 as a status/reporting notebook without reading Test inputs."""

from __future__ import annotations

import argparse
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
        "e7_test_metric_values_exposed": False,
        "e7_rescore_permitted": False,
        "e7_prediction_sha256": amendment["prediction_artifact_sha256"],
        "e7_target_access_marker_sha256": amendment["target_access_marker_sha256"],
        "e7_notebook_test_access": "Notebook 08 read the failure amendment only; no Test score values were displayed",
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
        "rescore_permitted": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
