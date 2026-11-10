import unittest

import numpy as np

from e6_analysis import align_pair, normalize_prediction, paired_game_bootstrap


def _row(pitch, game, target, truth, prediction, probabilities):
    return {
        "stage": "E6", "model_id": "Q06", "input_code": "R_time", "target": target,
        "split": "validation", "pitch_uid": pitch, "game_pk": game,
        "y_true": truth, "y_pred": prediction, "probabilities": np.asarray(probabilities, dtype=float),
        "probabilities_available": probabilities is not None,
    }


class E6AnalysisTests(unittest.TestCase):
    def test_normalize_prediction_requires_validation_and_honors_unavailable_probability_flag(self):
        row = {
            "model_id": "Q04", "input_code": "D+", "target": "zone_id", "pitch_uid": "p1", "game_pk": "g1",
            "y_true": "0", "y_pred": "1", "probabilities_available": "False", "probability_0": "1.0",
        }
        result = normalize_prediction(row, stage="E3")
        self.assertFalse(result["probabilities_available"])
        self.assertIsNone(result["probabilities"])
        with self.assertRaisesRegex(ValueError, "Validation predictions only"):
            normalize_prediction(row, stage="E3", split="test")

    def test_align_pair_rejects_different_truth_or_game_for_same_pitch(self):
        left = [_row("p1", "g1", "outside", 0, 0, [0.8, 0.2])]
        wrong_truth = [_row("p1", "g1", "outside", 1, 1, [0.2, 0.8])]
        wrong_game = [_row("p1", "g2", "outside", 0, 0, [0.8, 0.2])]
        with self.assertRaisesRegex(ValueError, "paired labels differ"):
            align_pair(left, wrong_truth)
        with self.assertRaisesRegex(ValueError, "game_pk differs"):
            align_pair(left, wrong_game)

    def test_identical_models_have_zero_game_cluster_bootstrap_interval(self):
        left = [
            _row("p1", "g1", "outside", 0, 0, [0.9, 0.1]),
            _row("p2", "g1", "outside", 1, 1, [0.1, 0.9]),
            _row("p3", "g2", "outside", 0, 1, [0.3, 0.7]),
            _row("p4", "g2", "outside", 1, 1, [0.2, 0.8]),
        ]
        right = [dict(row) for row in left]
        result = paired_game_bootstrap(left, right, target="outside", replicates=1000, seed=77)
        self.assertEqual(result["n_common_pitches"], 4)
        self.assertEqual(result["n_validation_games"], 2)
        self.assertEqual(result["delta_macro_f1_right_minus_left"], 0.0)
        self.assertEqual(result["bootstrap_macro_f1_ci_low"], 0.0)
        self.assertEqual(result["bootstrap_macro_f1_ci_high"], 0.0)
        self.assertEqual(result["bootstrap_log_loss_ci_low"], 0.0)
        self.assertEqual(result["bootstrap_log_loss_ci_high"], 0.0)
        self.assertIn("descriptive exploratory", result["inference_claim"])

    def test_cluster_bootstrap_is_reproducible_and_uses_whole_games(self):
        left = [
            _row("p1", "g1", "outside", 0, 0, [0.9, 0.1]),
            _row("p2", "g1", "outside", 1, 1, [0.1, 0.9]),
            _row("p3", "g2", "outside", 0, 0, [0.9, 0.1]),
            _row("p4", "g2", "outside", 1, 1, [0.1, 0.9]),
        ]
        right = [
            _row("p1", "g1", "outside", 0, 1, [0.1, 0.9]),
            _row("p2", "g1", "outside", 1, 0, [0.9, 0.1]),
            _row("p3", "g2", "outside", 0, 0, [0.9, 0.1]),
            _row("p4", "g2", "outside", 1, 1, [0.1, 0.9]),
        ]
        first = paired_game_bootstrap(left, right, target="outside", replicates=500, seed=11)
        second = paired_game_bootstrap(left, right, target="outside", replicates=500, seed=11)
        self.assertEqual(first, second)
        self.assertGreater(
            first["bootstrap_macro_f1_ci_high"] - first["bootstrap_macro_f1_ci_low"], 0.0,
        )

    def test_partial_probability_availability_disables_loss_interval_for_all_games(self):
        left = [
            _row("p1", "g1", "outside", 0, 0, None),
            _row("p2", "g1", "outside", 1, 1, None),
            _row("p3", "g2", "outside", 0, 0, [0.9, 0.1]),
            _row("p4", "g2", "outside", 1, 1, [0.1, 0.9]),
        ]
        right = [
            _row("p1", "g1", "outside", 0, 0, None),
            _row("p2", "g1", "outside", 1, 1, None),
            _row("p3", "g2", "outside", 0, 0, [0.9, 0.1]),
            _row("p4", "g2", "outside", 1, 1, [0.1, 0.9]),
        ]

        result = paired_game_bootstrap(left, right, target="outside", replicates=100, seed=4)

        self.assertFalse(result["probabilities_available_both"])
        self.assertIsNone(result["bootstrap_log_loss_ci_low"])
        self.assertIsNone(result["bootstrap_log_loss_ci_high"])


if __name__ == "__main__":
    unittest.main()
