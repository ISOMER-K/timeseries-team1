import importlib
import unittest

import numpy as np

from prefix_data import ROLE_JOINTS


def _record(pitch, game, split, length, shift=0.0):
    times = np.arange(length, dtype=np.float64) * 0.033
    joints = np.arange(12, dtype=np.float64)
    keypoints = np.zeros((length, 12, 2), dtype=np.float32)
    keypoints[:, :, 0] = joints[None, :] * 0.05 + shift + np.arange(length)[:, None] * 0.001
    keypoints[:, :, 1] = joints[None, :] * 0.03 - shift
    geometry = np.column_stack([
        np.sin(np.arange(length) + channel * 0.1 + shift)
        for channel in range(17)
    ]).astype(np.float32)
    confidence = np.tile(np.linspace(0.55, 0.99, 12), (length, 1)).astype(np.float32)
    valid = np.ones((length, 12), dtype=bool)
    interpolated = np.zeros_like(valid)
    interpolated[0, 4] = True
    observed = valid.copy()
    observed[0, 4] = False
    confidence_observed = np.ones_like(valid)
    confidence[1, 3] = np.nan
    confidence_observed[1, 3] = False
    keypoints[1, 3] = np.nan
    observed[1, 3] = False
    return {
        "pitch_uid": pitch,
        "game_pk": game,
        "split": split,
        "geometry": geometry,
        "keypoints_normalized_xy": keypoints,
        "joint_confidence": confidence,
        "joint_valid_mask": valid,
        "joint_interpolated_mask": interpolated,
        "joint_observed_mask": observed,
        "confidence_observed_mask": confidence_observed,
        "channel_names": tuple(f"g{i:02d}" for i in range(17)),
        "joint_names": ROLE_JOINTS,
        "realtime_elapsed_seconds": times.copy(),
        "timestamps_sec": 500.0 + times,
        "delta_t_seconds": np.r_[0.0, np.diff(times)],
        "duration_sec": float(times[-1]),
    }


class E5RealtimeTests(unittest.TestCase):
    def _module(self):
        return importlib.import_module("e5_realtime")

    def test_r_and_k_keep_identical_original_time_confidence_and_masks(self):
        module = self._module()
        train = [_record("a", "g1", "train", 4), _record("b", "g2", "train", 5, 0.1)]
        record = _record("v", "gv", "validation", 3, -0.1)
        transformed = {}
        for representation in ("R", "K"):
            for include_time in (False, True):
                prep = module.fit_train_e5_preprocessor(
                    train, representation=representation, include_time_features=include_time, max_length=8,
                )
                transformed[(representation, include_time)] = module.transform_e5_sequence(prep, record)
        test_record = dict(record, split="test")
        test_prep = module.fit_train_e5_preprocessor(
            train, representation="K", include_time_features=True, max_length=8,
        )
        test_transformed = module.transform_e5_sequence(test_prep, test_record)
        np.testing.assert_array_equal(test_transformed["features"], transformed[("K", True)]["features"])
        self.assertEqual(transformed[("R", True)]["features"].shape, (8, 80))
        self.assertEqual(transformed[("K", True)]["features"].shape, (8, 87))
        self.assertEqual(transformed[("R", False)]["features"].shape, (8, 78))
        self.assertEqual(transformed[("K", False)]["features"].shape, (8, 85))
        self.assertEqual(transformed[("R", True)]["length"], transformed[("K", True)]["length"])
        np.testing.assert_array_equal(
            transformed[("R", True)]["elapsed_seconds"], transformed[("K", True)]["elapsed_seconds"],
        )
        np.testing.assert_array_equal(
            transformed[("R", True)]["delta_t_seconds"], transformed[("K", True)]["delta_t_seconds"],
        )
        np.testing.assert_array_equal(
            transformed[("R", True)]["joint_valid_mask"], transformed[("K", True)]["joint_valid_mask"],
        )
        np.testing.assert_array_equal(
            transformed[("R", True)]["joint_interpolated_mask"], transformed[("K", True)]["joint_interpolated_mask"],
        )
        np.testing.assert_array_equal(
            transformed[("R", True)]["joint_observed_mask"], transformed[("K", True)]["joint_observed_mask"],
        )
        # Confidence is Train-scaled identically in both representations.
        r_names = module.fit_train_e5_preprocessor(train, representation="R", include_time_features=True).feature_names
        k_names = module.fit_train_e5_preprocessor(train, representation="K", include_time_features=True).feature_names
        r_conf = [r_names.index(f"confidence:{name}") for name in ROLE_JOINTS]
        k_conf = [k_names.index(f"confidence:{name}") for name in ROLE_JOINTS]
        np.testing.assert_allclose(
            transformed[("R", True)]["features"][:3, r_conf],
            transformed[("K", True)]["features"][:3, k_conf],
            rtol=0, atol=0,
        )
        r_no_time_names = module.fit_train_e5_preprocessor(train, representation="R", include_time_features=False).feature_names
        self.assertNotIn("elapsed_seconds", r_no_time_names)
        self.assertNotIn("delta_t_seconds", r_no_time_names)

    def test_scalers_accept_train_only_and_reject_validation_or_overlength(self):
        module = self._module()
        train = [_record("a", "g1", "train", 4), _record("b", "g2", "train", 5)]
        with self.assertRaisesRegex(ValueError, "Train-only"):
            module.fit_train_e5_preprocessor(
                train + [_record("v", "gv", "validation", 3)], representation="K", include_time_features=True,
            )
        with self.assertRaisesRegex(ValueError, "predeclared padded maximum"):
            module.fit_train_e5_preprocessor(train, representation="K", include_time_features=True, max_length=4)


class E5GraphTests(unittest.TestCase):
    def _module(self):
        return importlib.import_module("e5_graph")

    def test_role_skeleton_adjacency_is_symmetric_with_self_loops_and_verified_edges(self):
        module = self._module()
        adjacency = module.build_role_adjacency()
        self.assertEqual(adjacency.shape, (12, 12))
        np.testing.assert_array_equal(adjacency, adjacency.T)
        np.testing.assert_array_equal(np.diag(adjacency), np.ones(12, dtype=np.float32))
        index = {name: position for position, name in enumerate(ROLE_JOINTS)}
        for left, right in module.ROLE_SKELETON_EDGES:
            self.assertEqual(adjacency[index[left], index[right]], 1.0)
            self.assertEqual(adjacency[index[right], index[left]], 1.0)
        with self.assertRaisesRegex(ValueError, "verified ROLE_JOINTS"):
            module.build_role_adjacency(tuple(reversed(ROLE_JOINTS)))

    def test_stgcn_masks_invalid_joints_and_padding_across_spatial_and_temporal_layers(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("PyTorch unavailable")
        module = self._module()
        torch.set_num_threads(1)
        torch.manual_seed(44)
        model = module.build_small_stgcn(9, 4).eval()
        generator = torch.Generator().manual_seed(12)
        short = torch.randn((2, 5, 12, 9), generator=generator)
        short_frame_mask = torch.ones((2, 5), dtype=torch.bool)
        short_node_mask = torch.ones((2, 5, 12), dtype=torch.bool)
        short_node_mask[:, 2, 3] = False
        changed_missing = short.clone()
        changed_missing[:, 2, 3] = 1e5
        long = torch.full((2, 12, 12, 9), 9e4)
        long[:, :5] = short
        long_node_mask = torch.zeros((2, 12, 12), dtype=torch.bool)
        long_node_mask[:, :5] = short_node_mask
        long_frame_mask = torch.zeros((2, 12), dtype=torch.bool)
        long_frame_mask[:, :5] = True
        long_changed = long.clone()
        long_changed[:, 2, 3] = -1e6
        with torch.no_grad():
            baseline = model(short, short_node_mask, short_frame_mask)
            missing_changed = model(changed_missing, short_node_mask, short_frame_mask)
            extended = model(long, long_node_mask, long_frame_mask)
            extended_changed = model(long_changed, long_node_mask, long_frame_mask)
        torch.testing.assert_close(baseline, missing_changed, rtol=0, atol=0)
        torch.testing.assert_close(baseline, extended, rtol=0, atol=1e-6)
        torch.testing.assert_close(extended, extended_changed, rtol=0, atol=0)


class E5PipelineTests(unittest.TestCase):
    def test_synthetic_runner_completes_fixed_18_fit_matrix_and_pairs(self):
        try:
            import torch
            from e3_data import E3Data
            from e5_pipeline import run_e5
        except ModuleNotFoundError as exc:
            if exc.name in {"torch", "e3_data", "e5_pipeline"}:
                self.skipTest(f"E5 runner dependency unavailable: {exc.name}")
            raise
        import tempfile
        from pathlib import Path

        torch.set_num_threads(1)
        records = []
        for split, count, offset in (("train", 13, 0), ("validation", 3, 100)):
            for index in range(count):
                row = _record(
                    f"p{offset + index}", f"game-{split}-{index}", split, 5,
                    shift=(offset + index) * 0.004,
                )
                row["zone_id"] = index % 3
                row["outside"] = index % 2
                records.append(row)
        data = E3Data(records=tuple(records), input_hashes=(), n_no_fs_excluded=0,
                      no_fs_excluded_by_split={"train": 0, "validation": 0}, test_target_values_parsed=0)
        with tempfile.TemporaryDirectory() as temporary:
            summary = run_e5(data, Path(temporary), config={"max_sequence_length": 8})
            self.assertEqual(summary["status"], "PASSED")
            self.assertEqual(summary["planned_fit_count"], 18)
            self.assertEqual(summary["completed_fit_count"], 18)
            self.assertEqual(summary["failed_fit_count"], 0)
            self.assertEqual(summary["validation_metric_rows"], 18)
            self.assertEqual(summary["paired_comparison_rows"], 16)
            self.assertEqual(summary["training_loss_rows"], 360)
            self.assertEqual(summary["test_target_values_parsed"], 0)
            self.assertEqual(summary["channel_counts"]["R_time"] + 7, summary["channel_counts"]["K_time"])
            self.assertTrue(summary["q11"]["adjacency_symmetric"])
            self.assertTrue(summary["q11"]["self_loops"])
            self.assertEqual(sum(row["status"] == "DONE" for row in __import__("csv").DictReader((Path(temporary) / "e5_fit_log.csv").open())), 18)


if __name__ == "__main__":
    unittest.main()
