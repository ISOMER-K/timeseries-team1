"""Execute E0 notebook code cells in a fresh local Python Jupyter kernel.

This small runner uses jupyter_client directly because nbformat/nbclient are
not installed in the available environments and PyPI is unreachable here.
Notebook files are read/written as standard JSON, and each file gets a fresh
kernel with cells executed from top to bottom.
"""

from __future__ import annotations

import argparse
import base64
import json
import importlib.metadata
import importlib.util
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from jupyter_client import KernelManager


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
NOTEBOOKS = ROOT / "notebooks"
TARGETS = (
    "00_environment_and_plan.ipynb",
    "01_data_split_qc.ipynb",
)


def _json_data(data):
    result = {}
    for key, value in data.items():
        if isinstance(value, bytes):
            result[key] = base64.b64encode(value).decode("ascii")
        else:
            result[key] = value
    return result


def _execute_cell(client, source, execution_count, timeout):
    message_id = client.execute(source, store_history=False, allow_stdin=False)
    outputs = []
    failure = None
    while True:
        message = client.get_iopub_msg(timeout=timeout)
        if message.get("parent_header", {}).get("msg_id") != message_id:
            continue
        kind = message["header"]["msg_type"]
        content = message.get("content", {})
        if kind == "stream":
            outputs.append({"output_type": "stream", "name": content.get("name", "stdout"), "text": content.get("text", "")})
        elif kind == "display_data":
            outputs.append({
                "output_type": "display_data",
                "metadata": content.get("metadata", {}),
                "data": _json_data(content.get("data", {})),
            })
        elif kind == "execute_result":
            outputs.append({
                "output_type": "execute_result",
                "execution_count": execution_count,
                "metadata": content.get("metadata", {}),
                "data": _json_data(content.get("data", {})),
            })
        elif kind == "error":
            failure = content
            outputs.append({
                "output_type": "error",
                "ename": content.get("ename", "Error"),
                "evalue": content.get("evalue", ""),
                "traceback": content.get("traceback", []),
            })
        elif kind == "status" and content.get("execution_state") == "idle":
            break
    return outputs, failure


def execute_notebook(path: Path, timeout: int = 120):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    manager = KernelManager(kernel_name="python3")
    manager.start_kernel(cwd=str(REPO_ROOT))
    client = manager.blocking_client()
    client.start_channels()
    client.wait_for_ready(timeout=30)
    execution_count = 0
    try:
        for cell in notebook["cells"]:
            if cell.get("cell_type") != "code":
                continue
            execution_count += 1
            source = "".join(cell.get("source", []))
            outputs, failure = _execute_cell(client, source, execution_count, timeout)
            cell["execution_count"] = execution_count
            cell["outputs"] = outputs
            if failure:
                name = failure.get("ename", "Error")
                value = failure.get("evalue", "")
                raise RuntimeError(f"{path.name} cell {execution_count}: {name}: {value}")
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return execution_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--notebooks", nargs="*", default=list(TARGETS))
    args = parser.parse_args()
    executed = []
    for name in args.notebooks:
        path = NOTEBOOKS / name
        if not path.is_file():
            parser.error(f"notebook does not exist: {name}")
        count = execute_notebook(path, timeout=args.timeout)
        executed.append({"notebook": name, "code_cells_executed": count, "errors": 0})
        print(f"executed {name}: {count} code cells")
    try:
        client_version = importlib.metadata.version("jupyter_client")
    except importlib.metadata.PackageNotFoundError:
        client_version = None
    manifest_path = ROOT / "reports/notebook_execution.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    by_name = {item["notebook"]: item for item in previous.get("notebooks", [])}
    by_name.update({item["notebook"]: item for item in executed})
    order = {name: index for index, name in enumerate(("00_environment_and_plan.ipynb", "01_data_split_qc.ipynb", "02_baselines.ipynb"))}
    run_manifest_path = ROOT / "reports/run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8")) if run_manifest_path.is_file() else {}
    execution_manifest = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "runner_python": platform.python_version(),
        "platform": platform.platform(),
        "execution_method": "jupyter_client KernelManager; notebooks read and written as standard JSON",
        "jupyter_client": client_version,
        "nbclient_available": importlib.util.find_spec("nbclient") is not None,
        "nbformat_available": importlib.util.find_spec("nbformat") is not None,
        "notebooks": sorted(by_name.values(), key=lambda item: order.get(item["notebook"], 99)),
        "model_fits": run_manifest.get("model_fits", 0),
        "validation_scores": run_manifest.get("validation_scores", 0),
        "test_predictions": run_manifest.get("test_predictions", 0),
        "test_target_values_parsed": run_manifest.get("test_target_values_parsed", 0),
        "e1_status": run_manifest.get("experiment_status"),
    }
    manifest_path.write_text(
        json.dumps(execution_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
