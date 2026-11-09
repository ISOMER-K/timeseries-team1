import json
from pathlib import Path
import unittest


NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


class NotebookGateTests(unittest.TestCase):
    def test_environment_audit_and_baseline_gate_notebooks_are_valid_json(self):
        for name in ("00_environment_and_plan.ipynb", "01_data_split_qc.ipynb", "02_baselines.ipynb"):
            with self.subTest(name=name):
                notebook = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
                self.assertEqual(notebook["nbformat"], 4)
                self.assertEqual(notebook["cells"][0]["cell_type"], "markdown")
                self.assertTrue(any(cell["cell_type"] == "code" for cell in notebook["cells"]))

    def test_baseline_notebook_only_checks_the_e0_gate(self):
        notebook = json.loads((NOTEBOOKS / "02_baselines.ipynb").read_text(encoding="utf-8"))
        code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
        self.assertIn("e0_passed", code)
        self.assertIn("BLOCKED", code)
        self.assertNotIn("fit(", code)
        self.assertNotIn("predict(", code)
