"""Execute Notebook 02 in a fresh local Jupyter kernel and preserve E0 records."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

from execute_e0_notebooks import execute_notebook


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
NOTEBOOK = ROOT / "notebooks/02_baselines.ipynb"
MANIFEST = ROOT / "reports/notebook_execution.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--delivery-root", default=os.environ.get("TIMESERIES_RQ3_DELIVERY"))
    parser.add_argument("--split-directory", default=os.environ.get("TIMESERIES_RQ3_SPLIT_DIRECTORY"))
    args = parser.parse_args()
    if not args.delivery_root or not args.split_directory:
        parser.error("set the delivery and split paths by option or TIMESERIES_RQ3_* environment variables")
    os.environ["TIMESERIES_RQ3_DELIVERY"] = args.delivery_root
    os.environ["TIMESERIES_RQ3_SPLIT_DIRECTORY"] = args.split_directory
    if not NOTEBOOK.is_file():
        parser.error("run build_e1_notebook.py before notebook execution")
    cells_executed = execute_notebook(NOTEBOOK, timeout=args.timeout)
    e1 = json.loads((ROOT / "reports/e1_summary.json").read_text(encoding="utf-8"))
    if e1["status"] != "PASSED":
        raise RuntimeError("E1 did not pass; later experiment notebooks must remain blocked")
    prior = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else {}
    notebooks_by_name = {
        item["notebook"]: item for item in prior.get("notebooks", [])
    }
    notebooks_by_name[NOTEBOOK.name] = {
        "notebook": NOTEBOOK.name,
        "code_cells_executed": cells_executed,
        "errors": 0,
    }
    manifest = {
        **prior,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "runner_python": platform.python_version(),
        "platform": platform.platform(),
        "execution_method": "jupyter_client KernelManager; notebook read and written as standard JSON",
        "notebooks": list(notebooks_by_name.values()),
        "model_fits": e1["completed_model_target_input_fits"],
        "validation_scores": e1["validation_score_rows"],
        "test_predictions": 0,
        "test_target_values_parsed": 0,
        "e1_status": e1["status"],
    }
    try:
        manifest["jupyter_client"] = importlib.metadata.version("jupyter_client")
    except importlib.metadata.PackageNotFoundError:
        manifest["jupyter_client"] = None
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "notebook": NOTEBOOK.name,
        "code_cells_executed": cells_executed,
        "E1": e1["status"],
        "Test targets parsed": 0,
        "Test predictions": 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
