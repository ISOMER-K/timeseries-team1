import importlib
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np


class E3ModelSpecTests(unittest.TestCase):
    def test_probability_export_columns_use_fixed_class_ids_not_sample_row_index(self):
        pipeline = importlib.import_module("e3_pipeline")
        probabilities = np.asarray([[0.1, 0.7, 0.2], [0.5, 0.2, 0.3]], dtype=float)
        first = pipeline._probability_columns(probabilities, 0, (4, 8, 11))
        second = pipeline._probability_columns(probabilities, 1, (4, 8, 11))
        self.assertEqual(first, {"probability_4": 0.1, "probability_8": 0.7, "probability_11": 0.2})
        self.assertEqual(second, {"probability_4": 0.5, "probability_8": 0.2, "probability_11": 0.3})
        with self.assertRaisesRegex(ValueError, "finite distribution"):
            pipeline._probability_columns(np.asarray([[0.2, 0.2, 0.2]]), 0, (4, 8, 11))

    def test_probability_export_and_epoch_loss_artifacts_write_complete_rows(self):
        pipeline = importlib.import_module("e3_pipeline")
        prediction = {
            "stage": "E3", "model_id": "Q02", "input_code": "D", "target": "zone_id",
            "pitch_uid": "p1", "game_pk": "g1", "y_true": 4, "y_pred": 8,
            "probabilities_available": True,
        }
        prediction.update(pipeline._probability_columns(
            np.asarray([[0.1, 0.7, 0.2]]), 0, (4, 8, 11),
        ))
        loss = {
            "stage": "E3", "model_id": "Q05", "input_code": "D", "target": "zone_id",
            "seed": 42, "epoch": 1, "train_loss": 1.25, "config_hash": "fixed",
        }
        with tempfile.TemporaryDirectory() as directory:
            reports = Path(directory)
            pipeline._save_model_artifacts(
                reports, [], [prediction], [], [], [], [], [], [loss],
            )
            with (reports / "e3_predictions_validation.csv").open(newline="", encoding="utf-8") as source:
                prediction_rows = list(csv.DictReader(source))
            with (reports / "e3_training_loss.csv").open(newline="", encoding="utf-8") as source:
                loss_rows = list(csv.DictReader(source))
        self.assertEqual(len(prediction_rows), 1)
        self.assertEqual(prediction_rows[0]["probability_4"], "0.1")
        self.assertEqual(prediction_rows[0]["probability_8"], "0.7")
        self.assertEqual(prediction_rows[0]["probability_11"], "0.2")
        self.assertEqual(len(loss_rows), 1)
        self.assertEqual(loss_rows[0]["epoch"], "1")
        self.assertEqual(loss_rows[0]["train_loss"], "1.25")

    def test_q04_minirocket_uses_fixed_ridge_without_pitch_level_cv(self):
        try:
            pipeline = importlib.import_module("e3_pipeline")
        except ModuleNotFoundError as exc:
            if exc.name == "e3_pipeline":
                self.fail("E3 must implement the Q04 MiniRocket model specification")
            if exc.name in {"aeon", "sklearn", "numpy", "torch"}:
                self.skipTest(f"E3 optional model dependency unavailable: {exc.name}")
            raise
        try:
            from sklearn.linear_model import RidgeClassifier
        except ImportError:
            self.skipTest("scikit-learn is required to inspect Q04 estimator")
        model = pipeline.build_minirocket_classifier()
        estimator = model.get_params()["estimator"]
        self.assertIsInstance(estimator, RidgeClassifier)
        self.assertNotEqual(type(estimator).__name__, "RidgeClassifierCV")
        self.assertEqual(model.get_params()["n_kernels"], 1008)
        self.assertEqual(model.get_params()["n_jobs"], 1)

    def test_q03_shapelet_uses_fixed_probability_capable_estimator_without_cv(self):
        try:
            import e3_pipeline as pipeline
            from sklearn.ensemble import RandomForestClassifier
        except ModuleNotFoundError as exc:
            if exc.name in {"e3_pipeline", "aeon", "sklearn", "numpy"}:
                self.skipTest(f"Q03 dependency unavailable: {exc.name}")
            raise
        model = pipeline.build_shapelet_classifier()
        params = model.get_params()
        estimator = params["estimator"]
        self.assertIsInstance(estimator, RandomForestClassifier)
        self.assertTrue(hasattr(estimator, "predict_proba"))
        self.assertEqual(params["n_shapelet_samples"], 300)
        self.assertEqual(params["max_shapelets"], 20)
        self.assertEqual(params["time_limit_in_minutes"], 2)
        self.assertEqual(estimator.get_params()["n_estimators"], 100)

    def test_q09_and_q10_fixed_torch_models_accept_d_and_dplus_channels(self):
        try:
            import e3_pipeline as pipeline
            import torch
        except ModuleNotFoundError as exc:
            if exc.name in {"e3_pipeline", "torch", "numpy"}:
                self.skipTest(f"Q09/Q10 dependency unavailable: {exc.name}")
            raise
        torch.set_num_threads(1)
        values = torch.randn(4, 32, 19)
        for model_id in ("Q09", "Q10"):
            with self.subTest(model_id=model_id):
                model = pipeline._build_torch_model(model_id, input_channels=19, n_classes=13)
                logits = model(values)
                self.assertEqual(tuple(logits.shape), (4, 13))
                self.assertTrue(bool(torch.isfinite(logits).all()))
