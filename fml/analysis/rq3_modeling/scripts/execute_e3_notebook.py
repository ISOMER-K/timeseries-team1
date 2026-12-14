"""Execute Notebook 04 in a fresh Python 3.12 kernel."""

from __future__ import annotations

import argparse
import json
import importlib.metadata
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from execute_e0_notebooks import execute_notebook


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/04_sequence_D_Dplus.ipynb"
MANIFEST = ROOT / "reports/notebook_execution.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--delivery-root", required=True)
    parser.add_argument("--split-directory", required=True)
    parser.add_argument("--package-target", default=os.environ.get("TIMESERIES_RQ3_E3_TARGET"))
    parser.add_argument("--reuse-existing", action="store_true",
                        help="render and verify saved E3 outputs without fitting any models")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("E3 Notebook 04 requires Python 3.12")
    if not NOTEBOOK.is_file():
        raise FileNotFoundError("run build_e3_notebook.py before executing E3")
    os.environ["TIMESERIES_RQ3_DELIVERY"] = args.delivery_root
    os.environ["TIMESERIES_RQ3_SPLIT_DIRECTORY"] = args.split_directory
    if args.reuse_existing:
        os.environ["TIMESERIES_RQ3_E3_REUSE_EXISTING"] = "1"
    paths = []
    if args.package_target:
        paths.append(str(Path(args.package_target).expanduser()))
    current_path = os.environ.get("PYTHONPATH", "")
    if current_path:
        paths.append(current_path)
    os.environ["PYTHONPATH"] = ":".join(paths)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "rq3_e3_matplotlib"))
    cells_executed = execute_notebook(NOTEBOOK, timeout=args.timeout)
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    errors = [
        output for cell in notebook["cells"] if cell.get("cell_type") == "code"
        for output in cell.get("outputs", []) if output.get("output_type") == "error"
    ]
    if errors:
        raise RuntimeError(f"E3 notebook contains {len(errors)} error output(s)")
    summary = json.loads((ROOT / "reports/e3_summary.json").read_text(encoding="utf-8"))
    try:
        jupyter_version = importlib.metadata.version("jupyter_client")
    except importlib.metadata.PackageNotFoundError:
        jupyter_version = None
    prior = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else {}
    by_name = {item["notebook"]: item for item in prior.get("notebooks", [])}
    by_name[NOTEBOOK.name] = {"notebook": NOTEBOOK.name, "code_cells_executed": cells_executed, "errors": len(errors)}
    prior.update({
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "runner_python": platform.python_version(),
        "jupyter_client": jupyter_version,
        "execution_method": "jupyter_client KernelManager; fresh Python 3.12 kernel; isolated target packages when configured",
        "notebooks": list(by_name.values()),
        "e3_status": summary["status"],
        "e3_model_fits": summary["completed_fit_count"],
        "e3_validation_metrics": summary["validation_metric_rows"],
        "e3_test_predictions": 0,
        "e3_test_target_values_parsed": 0,
        "e3_notebook_reuse_existing": args.reuse_existing,
        "e3_training_loss_rows": summary["metric_artifact_counts"].get("training_loss_rows", 0),
        "e3_dependency_versions": summary["runtime_environment"]["versions"],
        "e3_nbclient_available": False,
        "e3_nbformat_available": False,
    })
    MANIFEST.write_text(json.dumps(prior, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "notebook": NOTEBOOK.name,
        "code_cells_executed": cells_executed,
        "errors": len(errors),
        "E3": summary["status"],
        "model_fits": summary["completed_fit_count"],
        "test_targets_parsed": 0,
        "test_predictions": 0,
        "reuse_existing": args.reuse_existing,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
