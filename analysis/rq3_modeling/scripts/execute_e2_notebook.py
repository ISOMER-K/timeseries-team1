"""Execute Notebook 03 in a fresh local kernel with the isolated E2 packages."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from execute_e0_notebooks import execute_notebook


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/03_tabular_SUT.ipynb"
MANIFEST = ROOT / "reports/notebook_execution.json"


def _version(package: str):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--delivery-root", required=True)
    parser.add_argument("--split-directory", required=True)
    parser.add_argument("--package-target", default=os.environ.get("TIMESERIES_RQ3_E2_TARGET"))
    parser.add_argument("--omp-library-dir", default=os.environ.get("TIMESERIES_RQ3_OMP_LIBRARY_DIR"))
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("E2 notebook kernel requires Python 3.12; select it via PATH or TIMESERIES_RQ3_E2_PYTHON")
    if not NOTEBOOK.is_file():
        raise FileNotFoundError("run build_e2_notebook.py before executing E2")
    os.environ["TIMESERIES_RQ3_DELIVERY"] = args.delivery_root
    os.environ["TIMESERIES_RQ3_SPLIT_DIRECTORY"] = args.split_directory
    current_path = os.environ.get("PYTHONPATH", "")
    paths = ([str(Path(args.package_target).expanduser())] if args.package_target else []) + ([current_path] if current_path else [])
    os.environ["PYTHONPATH"] = ":".join(paths)
    prior_omp = os.environ.get("DYLD_LIBRARY_PATH", "")
    if args.omp_library_dir:
        omp_path = str(Path(args.omp_library_dir).expanduser())
        os.environ["DYLD_LIBRARY_PATH"] = omp_path + (":" + prior_omp if prior_omp else "")
    cells_executed = execute_notebook(NOTEBOOK, timeout=args.timeout)
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    errors = [
        output for cell in notebook["cells"] if cell.get("cell_type") == "code"
        for output in cell.get("outputs", []) if output.get("output_type") == "error"
    ]
    if errors:
        raise RuntimeError(f"E2 notebook contains {len(errors)} error output(s)")
    summary = json.loads((ROOT / "reports/e2_summary.json").read_text(encoding="utf-8"))
    prior = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else {}
    by_name = {item["notebook"]: item for item in prior.get("notebooks", [])}
    by_name[NOTEBOOK.name] = {"notebook": NOTEBOOK.name, "code_cells_executed": cells_executed, "errors": len(errors)}
    prior.update({
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "runner_python": platform.python_version(),
        "execution_method": "jupyter_client KernelManager; fresh Python 3.12 kernel; isolated target packages when configured",
        "notebooks": list(by_name.values()),
        "e2_status": summary["status"],
        "e2_model_fits": summary["completed_fits"],
        "e2_validation_metrics": summary["validation_metric_rows"],
        "e2_test_predictions": 0,
        "e2_test_target_values_parsed": 0,
        "e2_dependency_versions": {
            package: _version(package)
            for package in ("scikit-learn", "lightgbm", "xgboost", "catboost", "numpy", "scipy", "matplotlib", "jupyter_client")
        },
        "e2_nbclient_available": False,
        "e2_nbformat_available": False,
    })
    MANIFEST.write_text(json.dumps(prior, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "notebook": NOTEBOOK.name, "code_cells_executed": cells_executed,
        "errors": len(errors), "E2": summary["status"],
        "model_fits": summary["completed_fits"], "test_targets_parsed": 0,
        "test_predictions": 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
