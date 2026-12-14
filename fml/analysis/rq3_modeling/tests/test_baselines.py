import unittest

import numpy as np

from baselines import (
    MixedFeatureEncoder,
    classification_metrics,
    fit_multinomial_logistic,
    frequency_prior,
    majority_class,
    multinomial_objective_gradient_hessian,
    validate_context_allowlist,
)


class BaselineTests(unittest.TestCase):
    def test_frequency_prior_has_fixed_class_order_and_sums_to_one(self):
        probabilities = frequency_prior(np.array([2, 0, 2, 1]), n_classes=4)
        np.testing.assert_allclose(probabilities, [0.25, 0.25, 0.5, 0.0])
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)

    def test_majority_prediction_is_a_single_fixed_class(self):
        self.assertEqual(majority_class(np.array([3, 1, 3, 1, 3])), 3)
        self.assertEqual(majority_class(np.array([2, 1, 2, 1])), 1)

    def test_context_inputs_must_belong_to_the_pre_pitch_allowlist(self):
        validate_context_allowlist(("balls", "stand", "p_throws"))
        for forbidden in (("pitch_type",), ("plate_x",), ("zone_id",), ("game_pk",), ("speed",)):
            with self.subTest(forbidden=forbidden):
                with self.assertRaises(ValueError):
                    validate_context_allowlist(forbidden)

    def test_mixed_encoder_fits_numeric_and_category_schema_on_train_only(self):
        encoder = MixedFeatureEncoder.fit(
            [
                {"balls": 0, "stand": "R"},
                {"balls": 2, "stand": "L"},
                {"balls": None, "stand": "R"},
            ],
            numeric_features=("balls",),
            categorical_features=("stand",),
        )
        train = encoder.transform(
            [
                {"balls": 0, "stand": "R"},
                {"balls": 2, "stand": "L"},
                {"balls": None, "stand": "R"},
            ]
        )
        validation = encoder.transform([{"balls": 20, "stand": "unknown-validation-category"}])
        self.assertEqual(train.shape, (3, encoder.n_features_out))
        self.assertEqual(validation.shape, (1, encoder.n_features_out))
        self.assertEqual(encoder.categorical_levels["stand"], ("L", "R"))
        self.assertAlmostEqual(float(encoder.numeric_means["balls"]), 1.0)
        self.assertTrue(np.isfinite(validation).all())

    def test_multinomial_logistic_returns_normalized_probabilities(self):
        x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        y = np.array([0, 0, 1, 1])
        fitted = fit_multinomial_logistic(x, y, n_classes=2, l2=0.1, max_iter=500)
        probabilities = fitted.predict_proba(x)
        self.assertEqual(probabilities.shape, (4, 2))
        self.assertTrue(np.all(probabilities >= 0))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-10)
        self.assertEqual(fitted.predict(x).tolist(), y.tolist())

    def test_multinomial_gradient_and_hessian_match_finite_differences(self):
        x = np.array([[-1.0, 0.2], [0.5, 1.2], [1.4, -0.7], [0.0, 0.3]])
        y = np.array([0, 1, 2, 1])
        weights = np.array([[0.1, -0.2], [0.3, 0.4], [-0.1, 0.2]])
        objective, gradient, hessian = multinomial_objective_gradient_hessian(
            x, y, weights, n_classes=3, l2=0.07
        )
        flat = weights.ravel()
        epsilon = 1e-5
        numeric_gradient = np.zeros_like(flat)
        numeric_hessian = np.zeros_like(hessian)
        for index in range(len(flat)):
            delta = np.zeros_like(flat)
            delta[index] = epsilon
            plus = multinomial_objective_gradient_hessian(
                x, y, (flat + delta).reshape(weights.shape), n_classes=3, l2=0.07
            )
            minus = multinomial_objective_gradient_hessian(
                x, y, (flat - delta).reshape(weights.shape), n_classes=3, l2=0.07
            )
            numeric_gradient[index] = (plus[0] - minus[0]) / (2 * epsilon)
            numeric_hessian[:, index] = (plus[1].ravel() - minus[1].ravel()) / (2 * epsilon)
        np.testing.assert_allclose(gradient.ravel(), numeric_gradient, rtol=2e-6, atol=2e-7)
        np.testing.assert_allclose(hessian, numeric_hessian, rtol=2e-5, atol=2e-6)
        self.assertTrue(np.isfinite(objective))

    def test_metrics_keep_all_fixed_labels_and_only_score_available_probabilities(self):
        result = classification_metrics(
            np.array([0, 1, 1]),
            np.array([0, 0, 1]),
            np.array([[0.8, 0.2, 0.0], [0.6, 0.4, 0.0], [0.1, 0.9, 0.0]]),
            labels=(0, 1, 2),
            probabilities_available=True,
        )
        self.assertEqual(result["macro_f1"], (2 / 3 + 2 / 3 + 0.0) / 3)
        self.assertAlmostEqual(result["log_loss"], (-np.log(0.8) - np.log(0.4) - np.log(0.9)) / 3)
        self.assertEqual([row["support"] for row in result["per_class"]], [1, 2, 0])
        no_probability = classification_metrics(
            np.array([0, 1]), np.array([0, 0]), None, labels=(0, 1), probabilities_available=False
        )
        self.assertIsNone(no_probability["log_loss"])


if __name__ == "__main__":
    unittest.main()
