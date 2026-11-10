"""Execute the E4/E5 Notebook 05 in a fresh Python 3.12 kernel."""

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
NOTEBOOK = ROOT / "notebooks/05_realtime_R.ipynb"
MANIFEST = ROOT / "reports/notebook_execution.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--delivery-root", required=True)
    parser.add_argument("--split-directory", required=True)
    parser.add_argument("--package-target", default=os.environ.get("TIMESERIES_RQ3_E4_TARGET"))
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Notebook 05 requires Python 3.12")
    if not NOTEBOOK.is_file():
        raise FileNotFoundError("run build_e4_notebook.py before executing E4/E5")
    os.environ["TIMESERIES_RQ3_DELIVERY"] = args.delivery_root
    os.environ["TIMESERIES_RQ3_SPLIT_DIRECTORY"] = args.split_directory
    if args.reuse_existing:
        os.environ["TIMESERIES_RQ3_E4_REUSE_EXISTING"] = "1"
        os.environ["TIMESERIES_RQ3_E5_REUSE_EXISTING"] = "1"
    paths = []
    if args.package_target:
        paths.append(str(Path(args.package_target).expanduser()))
    current_path = os.environ.get("PYTHONPATH", "")
    if current_path:
        paths.append(current_path)
    os.environ["PYTHONPATH"] = ":".join(paths)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "rq3_e4_matplotlib"))
    cells_executed = execute_notebook(NOTEBOOK, timeout=args.timeout)
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    errors = [
        output for cell in notebook["cells"] if cell.get("cell_type") == "code"
        for output in cell.get("outputs", []) if output.get("output_type") == "error"
    ]
    if errors:
        raise RuntimeError(f"E4 notebook contains {len(errors)} error output(s)")
    summary = json.loads((ROOT / "reports/e4_summary.json").read_text(encoding="utf-8"))
    e5_summary = json.loads((ROOT / "reports/e5_summary.json").read_text(encoding="utf-8"))
    prior = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else {}
    by_name = {item["notebook"]: item for item in prior.get("notebooks", [])}
    by_name[NOTEBOOK.name] = {"notebook": NOTEBOOK.name, "code_cells_executed": cells_executed, "errors": len(errors)}
    try:
        jupyter_version = importlib.metadata.version("jupyter_client")
    except importlib.metadata.PackageNotFoundError:
        jupyter_version = None
    prior.update({
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "runner_python": platform.python_version(),
        "execution_method": "jupyter_client KernelManager; fresh Python 3.12 kernel; isolated target packages when configured",
        "jupyter_client": jupyter_version,
        "notebooks": list(by_name.values()),
        "e4_status": summary["status"],
        "e4_notebook_reuse_existing": args.reuse_existing,
        "e4_padding_replay_fits": summary.get("padding_replay", {}).get("refit_count", 0),
        "e4_model_fits": summary["completed_fit_count"],
        "e4_validation_metrics": summary["validation_metric_rows"],
        "e4_training_loss_rows": summary["training_loss_rows"],
        "e4_test_predictions": 0,
        "e4_test_target_values_parsed": 0,
        "e4_dependency_versions": summary["runtime_environment"]["versions"],
        "e4_nbclient_available": False,
        "e4_nbformat_available": False,
        "e5_status": e5_summary["status"],
        "e5_notebook_reuse_existing": args.reuse_existing,
        "e5_model_fits": e5_summary["completed_fit_count"],
        "e5_validation_metrics": e5_summary["validation_metric_rows"],
        "e5_paired_comparisons": e5_summary["paired_comparison_rows"],
        "e5_training_loss_rows": e5_summary["training_loss_rows"],
        "e5_test_predictions": 0,
        "e5_test_target_values_parsed": 0,
        "e5_dependency_versions": e5_summary["runtime_environment"]["versions"],
        "e5_nbclient_available": False,
        "e5_nbformat_available": False,
    })
    MANIFEST.write_text(json.dumps(prior, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "notebook": NOTEBOOK.name, "code_cells_executed": cells_executed, "errors": len(errors),
        "E4": summary["status"], "E4_model_fits": summary["completed_fit_count"],
        "E5": e5_summary["status"], "E5_model_fits": e5_summary["completed_fit_count"],
        "E5_paired_comparisons": e5_summary["paired_comparison_rows"],
        "E5_training_loss_rows": e5_summary["training_loss_rows"], "reuse_existing": args.reuse_existing,
        "test_targets_parsed": 0,
        "test_predictions": 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
