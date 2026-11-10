import unittest

import numpy as np

from e2_pipeline import CORE_INPUTS, _build_input_matrices, _input_sources, _iteration_limit_reached, _predict_labels


def record(split, pitch, game, ball, value):
    return {
        "split": split,
        "pitch_uid": pitch,
        "game_pk": game,
        "zone_id": 0,
        "outside": 0,
        "numeric_context": {"balls": ball, "zone_id": 12},
        "categorical_context": {"stand": "R"},
        "pose_features": {
            "S": {"distance": value},
            "U": {"mean_distance": value},
            "T_geometry": {"net_change": value},
            "U_duration": {"mean_distance": value, "duration_sec": 0.5},
            "T_full": {"mean_distance": value, "duration_sec": 0.5, "signed_rate_per_sec": value},
        },
    }


class E2PipelineTests(unittest.TestCase):
    def test_input_codes_have_explicit_duration_free_geometry_change_sources(self):
        self.assertEqual(_input_sources("T_geometry"), ("T_geometry",))
        self.assertEqual(_input_sources("U+T_geometry"), ("U", "T_geometry"))
        self.assertEqual(_input_sources("U+duration"), ("U_duration",))
        self.assertEqual(len(CORE_INPUTS), len(set(CORE_INPUTS)))

    def test_context_allowlist_and_pose_imputation_are_fitted_from_train_only(self):
        rows = [
            record("train", "t1", "g1", 0, 1.0),
            record("train", "t2", "g2", 2, 3.0),
            record("validation", "v1", "gv", 3, float("nan")),
        ]
        train_x, val_x, report, n_context = _build_input_matrices(
            rows, "C+U", ("balls", "stand")
        )
        self.assertEqual(train_x.shape, (2, n_context + 1))
        self.assertEqual(val_x.shape, (1, n_context + 1))
        self.assertAlmostEqual(val_x[0, -1], 2.0)
        self.assertEqual(report["fit_scope"], "Train split only")
        self.assertNotIn("zone_id", report["pose_feature_names"])
        self.assertNotIn("zone_id", report["pose_all_missing_dropped"])
        self.assertIn("zone_id", rows[0]["numeric_context"])
        self.assertNotIn("zone_id", _build_input_matrices(rows, "C+U", ("balls", "stand"))[2]["pose_feature_names"])

    def test_prediction_labels_flatten_single_column_estimator_outputs(self):
        result = _predict_labels(np.array([[2], [1], [0]]))
        np.testing.assert_array_equal(result, np.array([2, 1, 0]))
        with self.assertRaises(ValueError):
            _predict_labels(np.ones((2, 3)))

    def test_iteration_limit_only_flags_real_positive_caps(self):
        class Estimator:
            def __init__(self, n_iter, max_iter):
                self.n_iter_ = n_iter
                self.max_iter = max_iter

        self.assertFalse(_iteration_limit_reached(Estimator(None, None)))
        self.assertFalse(_iteration_limit_reached(Estimator(np.array([100]), -1)))
        self.assertFalse(_iteration_limit_reached(Estimator(np.array([499]), 500)))
        self.assertTrue(_iteration_limit_reached(Estimator(np.array([500]), 500)))


if __name__ == "__main__":
    unittest.main()
