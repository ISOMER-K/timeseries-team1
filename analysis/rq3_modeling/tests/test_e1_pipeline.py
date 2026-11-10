import csv
import json
import tempfile
import unittest
from pathlib import Path

from e1_data import E1Data
from e1_pipeline import run_e1_baselines


class E1PipelineTests(unittest.TestCase):
    def test_complete_synthetic_e1_matrix_is_explicit_and_never_scores_test(self):
        records = []
        for split, repeats in (("train", 2), ("validation", 2)):
            for zone in range(13):
                for repeat in range(repeats):
                    pitch = f"{split}-{zone}-{repeat}"
                    records.append({
                        "split": split,
                        "pitch_uid": pitch,
                        "video_id": f"video-{pitch}",
                        "game_pk": f"game-{split}-{repeat}",
                        "zone_id": zone,
                        "outside": int(zone >= 9),
                        "duration_sec": 0.1 + zone * 0.003 + repeat * 0.001,
                        "numeric_context": {"balls": zone % 4, "strikes": zone % 3, "inning": repeat + 1},
                        "categorical_context": {"stand": "R" if zone % 2 else "L"},
                    })
        data = E1Data(
            records=tuple(records),
            context_features=("balls", "strikes", "inning", "stand"),
            missing_context_features=("on_1b", "on_2b", "on_3b"),
            event_rows_found=len(records),
            duration_rows=len(records),
        )
        with tempfile.TemporaryDirectory() as tmp:
            reports = Path(tmp)
            summary = run_e1_baselines(data, reports, synthetic=True)
            metrics = list(csv.DictReader((reports / "metrics.csv").open(encoding="utf-8", newline="")))
            predictions = list(csv.DictReader((reports / "predictions_validation.csv").open(encoding="utf-8", newline="")))
            experiments = list(csv.DictReader((reports / "experiments_long.csv").open(encoding="utf-8", newline="")))
            saved = json.loads((reports / "e1_summary.json").read_text(encoding="utf-8"))

        self.assertEqual(summary["status"], "PASSED", summary["failures"])
        self.assertTrue(summary["synthetic"])
        self.assertEqual(summary["completed_model_target_input_fits"], 16)
        self.assertEqual(len(metrics), 32)
        self.assertEqual(len(experiments), 32)
        self.assertEqual(summary["test_target_values_parsed"], 0)
        self.assertEqual(summary["test_predictions"], 0)
        self.assertTrue(all(row["n_test"] == "0" for row in experiments))
        self.assertTrue(all(row["stage"] == "E1" for row in predictions))
        self.assertTrue(all("test" not in row["pitch_uid"] for row in predictions))
        majority = next(row for row in metrics if row["model_id"] == "B0" and row["target"] == "zone_id" and row["split"] == "validation")
        self.assertEqual(majority["log_loss"], "")
        self.assertEqual(saved["status"], "PASSED")
        self.assertTrue(saved["models"][0]["status_reason"].startswith("SYNTHETIC — NOT SCIENTIFIC RESULTS"))


if __name__ == "__main__":
    unittest.main()
