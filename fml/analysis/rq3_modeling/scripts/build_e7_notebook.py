"""Build the stable, review-gated E7 single-run Test notebook."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/07_final_test.ipynb"


def main() -> None:
    cells = [
        {
            "cell_type": "markdown", "metadata": {}, "source": [
                "# E7 — Frozen selection, Test once\n",
                "\n",
                "This notebook checks the reviewed E6 lock digest and runs the frozen Train+Validation refits. "
                "It persists predictions before the target reader is called. The runner makes an atomic, fail-closed "
                "reservation before opening Test features; a failed attempt requires a documented amendment.\n",
                "\n",
                "Set `TIMESERIES_RQ3_REVIEWED_LOCK_SHA256`, `TIMESERIES_RQ3_REVIEWER_NOTE`, "
                "`TIMESERIES_RQ3_DELIVERY`, and `TIMESERIES_RQ3_SPLIT_DIRECTORY` only after independent review. "
                "Without the reviewed lock digest and note, the cell does not open Test features or labels.\n",
            ],
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [
                "import os\n",
                "import subprocess\n",
                "import sys\n",
                "from pathlib import Path\n",
                "\n",
                "project_root = Path.cwd()\n",
                "rq3_root = project_root / 'analysis' / 'rq3_modeling'\n",
                "lock_digest = os.environ.get('TIMESERIES_RQ3_REVIEWED_LOCK_SHA256', '').strip()\n",
                "reviewer_note = os.environ.get('TIMESERIES_RQ3_REVIEWER_NOTE', '').strip()\n",
                "delivery_root = os.environ.get('TIMESERIES_RQ3_DELIVERY', '').strip()\n",
                "split_directory = os.environ.get('TIMESERIES_RQ3_SPLIT_DIRECTORY', '').strip()\n",
                "if not (lock_digest and reviewer_note and delivery_root and split_directory):\n",
                "    print('E7 is gated: no Test features/labels opened; awaiting an independently reviewed lock digest and fixed input paths.')\n",
                "else:\n",
                "    command = [sys.executable, str(rq3_root / 'scripts' / 'run_e7_test.py'),\n",
                "               '--delivery-root', delivery_root, '--split-directory', split_directory,\n",
                "               '--reviewed-lock-sha256', lock_digest, '--reviewer-note', reviewer_note]\n",
                "    completed = subprocess.run(command, cwd=project_root, text=True, check=False)\n",
                "    if completed.returncode != 0:\n",
                "        raise RuntimeError(f'E7 failed closed with exit code {completed.returncode}')\n",
                "    print('E7 completed; see analysis/rq3_modeling/reports/e7_summary.json and e7_metrics.csv.')\n",
            ],
        },
        {
            "cell_type": "markdown", "metadata": {}, "source": [
                "## Reporting\n",
                "\n",
                "After a successful run, inspect the saved Test metrics, per-class support, confusion matrices, "
                "game-cluster intervals, selected-pair comparisons, fitted-configuration hashes, and the audit markers "
                "that show prediction persistence preceded target access. Do not rerun this notebook; the runner rejects a second reservation.\n",
            ],
        },
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(NOTEBOOK.name)


if __name__ == "__main__":
    main()
