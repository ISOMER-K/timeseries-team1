import json
from pathlib import Path
import tempfile
import unittest


NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


class NotebookGateTests(unittest.TestCase):
    def test_executed_e0_notebooks_are_valid_json(self):
        for name in ("00_environment_and_plan.ipynb", "01_data_split_qc.ipynb"):
            with self.subTest(name=name):
                notebook = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
                self.assertEqual(notebook["nbformat"], 4)
                self.assertEqual(notebook["cells"][0]["cell_type"], "markdown")
                code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
                self.assertTrue(code_cells)
                self.assertTrue(all(cell["execution_count"] is not None for cell in code_cells))
                self.assertFalse(any(output.get("output_type") == "error" for cell in code_cells for output in cell["outputs"]))

    def test_executed_e1_notebook_has_no_errors_and_keeps_test_closed(self):
        notebook = json.loads((NOTEBOOKS / "02_baselines.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertTrue(code_cells)
        self.assertTrue(all(cell["execution_count"] is not None for cell in code_cells))
        self.assertFalse(any(output.get("output_type") == "error" for cell in code_cells for output in cell["outputs"]))
        source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        self.assertIn("Test labels, Test predictions, and Test metrics remain closed", source)
        self.assertIn("test_target_values_parsed", source)

    def test_executed_e2_notebook_is_clean_and_records_gated_results(self):
        root = NOTEBOOKS.parent
        notebook_path = NOTEBOOKS / "03_tabular_SUT.ipynb"
        notebook_text = notebook_path.read_text(encoding="utf-8")
        notebook = json.loads(notebook_text)
        self.assertEqual(notebook["nbformat"], 4)
        code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertTrue(code_cells)
        self.assertTrue(all(cell["execution_count"] is not None for cell in code_cells))
        self.assertFalse(any(output.get("output_type") == "error" for cell in code_cells for output in cell["outputs"]))
        self.assertNotIn(str(Path.home()), notebook_text)
        self.assertNotIn(str(Path(tempfile.gettempdir())), notebook_text)
        self.assertNotIn("rq3_e2_packages", notebook_text)

        summary = json.loads((root / "reports/e2_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "PASSED")
        self.assertEqual((summary["completed_fits"], summary["planned_fits"]), (100, 100))
        self.assertEqual((summary["core_completed_fits"], summary["core_planned_fits"]), (78, 78))
        self.assertEqual(summary["test_target_values_parsed"], 0)
        self.assertEqual(summary["test_predictions"], 0)
        self.assertEqual(summary["test_metrics"], 0)

        manifest = json.loads((root / "reports/notebook_execution.json").read_text(encoding="utf-8"))
        e2 = next(item for item in manifest["notebooks"] if item["notebook"] == notebook_path.name)
        self.assertEqual(e2["errors"], 0)
        self.assertGreater(e2["code_cells_executed"], 0)
        self.assertEqual(manifest["e2_status"], "PASSED")
        self.assertEqual(manifest["e2_test_predictions"], 0)
