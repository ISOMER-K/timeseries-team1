"""Execute Notebook 06 in a fresh Python 3.12 Jupyter kernel."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from execute_e0_notebooks import execute_notebook


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/06_exploratory_selection.ipynb"
MANIFEST = ROOT / "reports/notebook_execution.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--package-target", default=os.environ.get("TIMESERIES_RQ3_E6_TARGET"))
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("E6 Notebook 06 requires Python 3.12")
    if not NOTEBOOK.is_file():
        raise FileNotFoundError("run build_e6_notebook.py before executing E6")
    paths = []
    if args.package_target:
        paths.append(str(Path(args.package_target).expanduser()))
    current_path = os.environ.get("PYTHONPATH", "")
    if current_path:
        paths.append(current_path)
    os.environ["PYTHONPATH"] = ":".join(paths)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "rq3_e6_matplotlib"))

    cells_executed = execute_notebook(NOTEBOOK, timeout=args.timeout)
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    errors = [
        output for cell in notebook["cells"] if cell.get("cell_type") == "code"
        for output in cell.get("outputs", []) if output.get("output_type") == "error"
    ]
    if errors:
        raise RuntimeError(f"E6 notebook contains {len(errors)} error output(s)")
    summary = json.loads((ROOT / "reports/e6_summary.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "reports/selection_lock.json").read_text(encoding="utf-8"))
    if summary.get("status") != "PASSED" or lock.get("e7_authorized") is not False:
        raise RuntimeError("Notebook 06 requires a passed E6 report and a still-gated E7 lock")
    prior = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else {}
    by_name = {item["notebook"]: item for item in prior.get("notebooks", [])}
    by_name[NOTEBOOK.name] = {"notebook": NOTEBOOK.name, "code_cells_executed": cells_executed, "errors": 0}
    try:
        jupyter_version = importlib.metadata.version("jupyter_client")
    except importlib.metadata.PackageNotFoundError:
        jupyter_version = None
    prior.update({
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "runner_python": platform.python_version(),
        "jupyter_client": jupyter_version,
        "execution_method": "jupyter_client KernelManager; fresh Python 3.12 kernel; isolated target packages when configured",
        "notebooks": list(by_name.values()),
        "e6_notebook_status": "PASSED_CLEAN_EXECUTION",
        "e6_status": summary["status"],
        "e6_paired_rows": summary["paired_comparison_rows"],
        "e6_frozen_candidates": summary["e7_frozen_unique_conditions"],
        "e6_selection_lock_sha256": lock["lock_sha256"],
        "e6_test_predictions": 0,
        "e6_test_target_values_parsed": 0,
    })
    MANIFEST.write_text(json.dumps(prior, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "notebook": NOTEBOOK.name, "code_cells_executed": cells_executed, "errors": 0,
        "E6": summary["status"], "paired_rows": summary["paired_comparison_rows"],
        "frozen_candidates": summary["e7_frozen_unique_conditions"],
        "lock_status": lock["lock_status"], "test_targets_parsed": 0, "test_predictions": 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
