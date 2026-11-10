import unittest
import csv
from pathlib import Path

from registry import load_registry, validate_registry


class RegistryCoverageTests(unittest.TestCase):
    def test_registry_has_all_candidates_and_records_e1_through_e5_plus_e3_repair_attempts(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "configs" / "model_registry.yaml"
        registry = load_registry(path)
        result = validate_registry(registry)
        self.assertEqual(result["model_count"], 29)
        self.assertEqual(result["blocked_count"], 0)
        e6_log = root / "reports" / "e6_fit_log.csv"
        e6_attempts = {}
        if e6_log.is_file():
            with e6_log.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    e6_attempts[row["model_id"]] = e6_attempts.get(row["model_id"], 0) + int(row["attempt_count"] or 1)
        # E1-E5 includes the eight recorded E3 repair attempts. E6 adds its
        # refit attempts from the run log, so validate the cumulative registry
        # count against both sources rather than the pre-repair total of 250.
        self.assertEqual(result["attempt_count"], 258 + sum(e6_attempts.values()))
        statuses = {model["id"]: model["status"] for model in registry["models"]}
        self.assertTrue(all(statuses[name] == "DONE" for name in ("B0", "B1", "B2", "B3")))
        self.assertTrue(all(statuses[f"T{index:02d}"] in {"DONE", "FAILED"} for index in range(1, 15)))
        self.assertTrue(all(statuses[f"Q{index:02d}"] == "DONE" for index in range(1, 11)))
        self.assertEqual(statuses["Q11"], "DONE")
        states = {model["id"]: model for model in registry["models"]}
        self.assertTrue(all(states[f"T{index:02d}"]["attempt_count"] > 0 for index in range(1, 15)))
        self.assertTrue(all(states[f"Q{index:02d}"]["attempt_count"] ==
                            (32 if index == 6 else 26 if index == 7 else 20 if index == 5 else 14 if index == 8 else 8)
                            + e6_attempts.get(f"Q{index:02d}", 0) for index in range(1, 11)))
        self.assertEqual(states["Q11"]["attempt_count"], 2)
