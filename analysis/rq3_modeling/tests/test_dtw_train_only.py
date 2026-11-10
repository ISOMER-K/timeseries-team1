import unittest
import warnings

import numpy as np

import dtw_prefix
from dtw_prefix import validate_template_scope


class DTWTemplateScopeTests(unittest.TestCase):
    def test_template_may_only_use_training_pitch_ids(self):
        validate_template_scope(["a", "b"], train_ids=["a", "b", "c"], evaluation_ids=["d"])

    def test_validation_pitch_cannot_contribute_to_template(self):
        with self.assertRaisesRegex(ValueError, "outside training"):
            validate_template_scope(["a", "v"], train_ids=["a", "b"], evaluation_ids=["v"])

    def test_validation_game_cannot_overlap_train_template_scope(self):
        with self.assertRaisesRegex(ValueError, "games overlap"):
            validate_template_scope(
                ["a"], train_ids=["a"], evaluation_ids=["v"],
                training_game_ids=["g1"], evaluation_game_ids=["g1"],
            )


def _sequence(pitch_uid, game_pk, values, duration, split="train"):
    values = np.asarray(values, dtype=float)
    return {
        "pitch_uid": pitch_uid,
        "game_pk": game_pk,
        "split": split,
        "geometry": values,
        "elapsed_seconds": np.linspace(0.0, duration, len(values)),
        "duration_sec": duration,
    }


class TrainOnlyPrefixDTWTests(unittest.TestCase):
    def _fit(self, records, **kwargs):
        fit = getattr(dtw_prefix, "fit_train_dtw_template", None)
        self.assertTrue(callable(fit), "dtw_prefix.fit_train_dtw_template must perform real Train-only template fitting")
        return fit(records, **kwargs)

    def test_fit_uses_only_unique_train_pitches_and_games(self):
        train = [
            _sequence("a", "g1", [[0.0], [0.4], [1.0]], 0.12),
            _sequence("b", "g2", [[0.0], [0.5], [0.8], [1.0]], 0.16),
            _sequence("c", "g3", [[0.0], [0.2], [0.9], [1.0]], 0.16),
        ]
        template = self._fit(train, template_length=5, medoid_candidate_count=3, dba_iterations=1)
        self.assertEqual(set(template.training_pitch_ids), {"a", "b", "c"})
        self.assertEqual(set(template.training_game_ids), {"g1", "g2", "g3"})
        self.assertEqual(set(template.medoid_candidate_ids) - set(template.training_pitch_ids), set())
        self.assertEqual(template.template.shape, (5, 1))
        self.assertEqual(template.fit_scope["split"], "train")

    def test_non_train_pitch_is_rejected_during_template_fit(self):
        train = [_sequence("a", "g1", [[0.0], [1.0]], 0.1)]
        validation = _sequence("v", "gv", [[0.1], [0.9]], 0.1, split="validation")
        with self.assertRaisesRegex(ValueError, "Train-only"):
            self._fit(train + [validation], template_length=3)

    def test_d_and_d_plus_share_geometry_path_and_keep_source_timing(self):
        train = [
            _sequence("a", "g1", [[0.0], [0.5], [1.0]], 0.12),
            _sequence("b", "g2", [[0.0], [0.3], [0.8], [1.0]], 0.15),
        ]
        template = self._fit(train, template_length=5, medoid_candidate_count=2, dba_iterations=1)
        validation = _sequence("v", "gv", [[0.0], [0.2], [0.6], [1.0]], 0.24, split="validation")
        transform = getattr(dtw_prefix, "transform_prefix_sequence", None)
        self.assertTrue(callable(transform), "dtw_prefix.transform_prefix_sequence must expose a real alignment path")
        result = transform(template, validation)
        self.assertEqual(result["geometry"].shape, (5, 1))
        self.assertEqual(result["path"].ndim, 2)
        self.assertEqual(result["path"].shape[1], 2)
        self.assertAlmostEqual(result["duration_sec"], 0.24)
        self.assertAlmostEqual(float(result["elapsed_seconds"][0]), 0.0)
        self.assertAlmostEqual(float(result["elapsed_seconds"][-1]), 0.24)
        self.assertTrue(np.all(np.diff(result["elapsed_seconds"]) >= 0))

    def test_template_fit_is_deterministic_and_has_no_label_dependency(self):
        train = [
            _sequence("a", "g1", [[0.0], [0.5], [1.0]], 0.12),
            _sequence("b", "g2", [[0.0], [0.3], [0.8], [1.0]], 0.15),
        ]
        with_labels = [record | {"zone_id": index, "outside": index % 2} for index, record in enumerate(train)]
        first = self._fit(train, template_length=5, medoid_candidate_count=2, dba_iterations=1)
        second = self._fit(with_labels, template_length=5, medoid_candidate_count=2, dba_iterations=1)
        np.testing.assert_array_equal(first.template, second.template)
        self.assertEqual(first.medoid_pitch_id, second.medoid_pitch_id)

    def test_infinite_geometry_is_rejected_before_template_scaling(self):
        invalid = _sequence("a", "g1", [[0.0], [np.inf]], 0.1)
        with self.assertRaisesRegex(ValueError, "infinite"):
            self._fit([invalid], template_length=3)

    def test_a_channel_missing_from_one_pitch_is_kept_for_train_only_imputation(self):
        first = _sequence("a", "g1", [[0.0, np.nan], [0.5, np.nan], [1.0, np.nan]], 0.12)
        second = _sequence("b", "g2", [[0.0, 1.0], [0.5, 1.5], [1.0, 2.0]], 0.12)
        template = self._fit([first, second], template_length=5, medoid_candidate_count=2, dba_iterations=1)
        self.assertEqual(template.template.shape, (5, 2))
        self.assertTrue(np.isfinite(template.geometry_center).all())

    def test_transform_handles_missing_aligned_channels_without_runtime_warnings(self):
        train = [
            _sequence("a", "g1", [[0.0, np.nan], [0.5, np.nan], [1.0, np.nan]], 0.12),
            _sequence("b", "g2", [[0.0, 1.0], [0.5, 1.5], [1.0, 2.0]], 0.12),
        ]
        template = self._fit(train, template_length=5, medoid_candidate_count=2, dba_iterations=1)
        validation = _sequence("v", "gv", [[0.0, np.nan], [0.4, np.nan], [1.0, np.nan]], 0.12, split="validation")
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            transformed = dtw_prefix.transform_prefix_sequence(template, validation)
        self.assertEqual(len(observed), 0)
        self.assertFalse(np.isfinite(transformed["geometry"][:, 1]).any())

    def test_pairwise_distance_matrix_reuses_geometry_path_for_d_and_d_plus(self):
        train = [
            _sequence("a", "g1", [[0.0], [0.5], [1.0]], 0.12),
            _sequence("b", "g2", [[0.0], [0.3], [0.8], [1.0]], 0.15),
        ]
        validation_a = _sequence("v", "gv", [[0.0], [0.2], [0.6], [1.0]], 0.24, split="validation")
        template = self._fit(
            train, evaluation_records=[validation_a], template_length=5,
            medoid_candidate_count=2, dba_iterations=1,
        )
        train_aligned = [dtw_prefix.transform_prefix_sequence(template, record) for record in train]
        validation_aligned_a = dtw_prefix.transform_prefix_sequence(template, validation_a)
        matrix_builder = getattr(dtw_prefix, "pairwise_dtw_distance_matrices", None)
        self.assertTrue(callable(matrix_builder), "Q01 must compute the full Train x Validation DTW distance matrix")
        result_a = matrix_builder(train_aligned, [validation_aligned_a])

        validation_b = validation_a | {
            "elapsed_seconds": np.linspace(0.0, 0.48, len(validation_a["geometry"])),
            "duration_sec": 0.48,
        }
        validation_aligned_b = dtw_prefix.transform_prefix_sequence(template, validation_b)
        result_b = matrix_builder(train_aligned, [validation_aligned_b])
        self.assertEqual(result_a["D"].shape, (2, 1))
        self.assertEqual(result_a["D+"].shape, (2, 1))
        np.testing.assert_array_equal(result_a["D"], result_b["D"])
        self.assertFalse(np.allclose(result_a["D+"], result_b["D+"]))
        self.assertEqual(result_a["fit_scope"]["split"], "train")
        self.assertEqual(result_a["fit_scope"]["training_pitch_count"], 2)

    @unittest.skipIf(dtw_prefix._pairwise_dtw_kernel_numba is None, "Numba is optional in the light-weight test environment")
    def test_numba_pairwise_matches_python_reference_for_lengths_and_masks(self):
        rng = np.random.default_rng(20261110)
        for template_length in (5, 7, 11):
            with self.subTest(template_length=template_length):
                train_geometry = rng.normal(size=(3, template_length, 3))
                eval_geometry = rng.normal(size=(2, template_length, 3))
                train_geometry[:, ::2, 1] = np.nan
                eval_geometry[:, 1::2, 2] = np.nan
                train_elapsed = np.stack([np.linspace(0.0, 0.15 + 0.01 * i, template_length) for i in range(3)])
                eval_elapsed = np.stack([np.linspace(0.0, 0.18 + 0.01 * i, template_length) for i in range(2)])
                train_duration = np.asarray([0.15, 0.16, 0.17])
                eval_duration = np.asarray([0.18, 0.19])
                time_center = np.asarray([np.median(train_elapsed), np.median(train_duration)])
                time_scale = np.asarray([
                    np.quantile(train_elapsed, 0.75) - np.quantile(train_elapsed, 0.25),
                    np.quantile(train_duration, 0.75) - np.quantile(train_duration, 0.25),
                ])
                time_scale[time_scale <= 1e-8] = 1.0
                args = (
                    train_geometry, eval_geometry, train_elapsed, eval_elapsed,
                    train_duration, eval_duration, time_center, time_scale, 0.2,
                )
                expected = dtw_prefix._pairwise_dtw_kernel_python(*args)
                observed = dtw_prefix._pairwise_dtw_kernel_numba(*args)
                np.testing.assert_allclose(observed[0], expected[0], rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(observed[1], expected[1], rtol=1e-10, atol=1e-10)

    def test_d_d_plus_preprocessing_fits_only_on_train_and_imputes_with_train_medians(self):
        train = [
            _sequence("a", "g1", [[0.0, 0.1], [0.5, np.nan], [1.0, 0.3]], 0.12),
            _sequence("b", "g2", [[0.0, 0.2], [0.4, 0.4], [1.0, 0.8]], 0.18),
        ]
        validation = _sequence("v", "gv", [[0.0, 0.2], [0.3, np.nan], [1.0, 0.5]], 0.24, split="validation")
        template = self._fit(
            train, evaluation_records=[validation], template_length=5,
            medoid_candidate_count=2, dba_iterations=1,
        )
        train_aligned = [dtw_prefix.transform_prefix_sequence(template, row) for row in train]
        validation_aligned = dtw_prefix.transform_prefix_sequence(template, validation)
        fit_preprocessor = getattr(dtw_prefix, "fit_train_sequence_preprocessor", None)
        transform = getattr(dtw_prefix, "transform_sequence_preprocessor", None)
        self.assertTrue(callable(fit_preprocessor), "sequence scaling/imputation must have explicit Train-only fit")
        self.assertTrue(callable(transform), "fitted sequence preprocessing must transform held-out sequences")
        preprocessor = fit_preprocessor(train_aligned, representation="D+")
        transformed = transform(preprocessor, validation_aligned)
        self.assertEqual(preprocessor.fit_scope["split"], "train")
        self.assertEqual(preprocessor.fit_scope["training_pitch_count"], 2)
        self.assertEqual(transformed.shape, (5, 4))
        self.assertTrue(np.isfinite(transformed).all())
        with self.assertRaisesRegex(ValueError, "Train-only"):
            fit_preprocessor(train_aligned + [validation_aligned], representation="D+")

    def test_d_input_contains_no_time_while_d_plus_adds_time_after_shared_alignment(self):
        train = [
            _sequence("a", "g1", [[0.0], [0.5], [1.0]], 0.12),
            _sequence("b", "g2", [[0.0], [0.3], [0.8], [1.0]], 0.15),
        ]
        template = self._fit(train, template_length=5, medoid_candidate_count=2, dba_iterations=1)
        validation = _sequence("v", "gv", [[0.0], [0.2], [0.6], [1.0]], 0.24, split="validation")
        aligned = dtw_prefix.transform_prefix_sequence(template, validation)
        build_input = getattr(dtw_prefix, "build_d_dplus_inputs", None)
        self.assertTrue(callable(build_input), "D/D+ inputs must separate geometry from original timing")
        inputs = build_input(aligned)
        np.testing.assert_array_equal(inputs["D"]["sequence"], aligned["geometry"])
        self.assertIsNone(inputs["D"]["duration_sec"])
        np.testing.assert_array_equal(inputs["D+"]["sequence"][:, :1], aligned["geometry"])
        np.testing.assert_array_equal(inputs["D+"]["sequence"][:, 1], aligned["elapsed_seconds"])
        np.testing.assert_array_equal(inputs["D+"]["sequence"][:, 2], np.full(5, 0.24, dtype=np.float32))
        self.assertAlmostEqual(inputs["D+"]["duration_sec"], 0.24)
        np.testing.assert_array_equal(aligned["path"], dtw_prefix.transform_prefix_sequence(template, validation)["path"])
