import importlib
import unittest
from pathlib import Path

import numpy as np


def _record(pitch, game, split, length, shift=0.0):
    times = np.arange(length, dtype=np.float64) * 0.033
    geometry = np.column_stack((np.arange(length) + shift, np.sin(np.arange(length) + shift))).astype(float)
    valid = np.ones((length, 12), dtype=bool)
    valid[0, 3] = False
    interpolated = np.zeros_like(valid)
    interpolated[1, 3] = True
    valid[1, 3] = True
    return {
        "pitch_uid": pitch,
        "game_pk": game,
        "split": split,
        "geometry": geometry,
        "channel_names": ("g1", "g2"),
        "joint_names": tuple(f"j{i}" for i in range(12)),
        "realtime_elapsed_seconds": times - times[0],
        "timestamps_sec": times,
        "delta_t_seconds": np.r_[0.0, np.diff(times)],
        "joint_valid_mask": valid,
        "joint_interpolated_mask": interpolated,
        "duration_sec": float(times[-1] - times[0]) if length > 1 else 0.033,
    }


class E4RealtimePreparationTests(unittest.TestCase):
    def _module(self):
        try:
            return importlib.import_module("e4_realtime")
        except ModuleNotFoundError as exc:
            if exc.name == "e4_realtime":
                self.fail("E4 must implement timestamp/mask-preserving R preparation")
            raise

    def test_r_time_and_no_time_share_geometry_and_masks_and_keep_padding_mask(self):
        module = self._module()
        train = [_record("a", "g1", "train", 3), _record("b", "g2", "train", 4, 0.2)]
        timed = module.fit_train_realtime_preprocessor(train, max_length=6, include_time_features=True)
        untimed = module.fit_train_realtime_preprocessor(train, max_length=6, include_time_features=False)
        record = _record("v", "gv", "validation", 2, 0.1)
        r_time = module.transform_realtime_sequence(timed, record)
        r_no_time = module.transform_realtime_sequence(untimed, record)
        test_record = dict(record, split="test")
        r_time_test = module.transform_realtime_sequence(timed, test_record)
        np.testing.assert_array_equal(r_time_test["features"], r_time["features"])
        np.testing.assert_array_equal(r_time_test["frame_mask"], r_time["frame_mask"])
        self.assertEqual(r_time["features"].shape[1] - r_no_time["features"].shape[1], 2)
        np.testing.assert_array_equal(r_time["features"][:, :2], r_no_time["features"][:, :2])
        # Geometry and both mask groups use the same schema in each ablation.
        np.testing.assert_array_equal(r_time["features"][:2, 4:], r_no_time["features"][:2, 2:])
        np.testing.assert_array_equal(r_time["frame_mask"], [True, True, False, False, False, False])
        np.testing.assert_array_equal(r_time["features"][2:], 0.0)
        names = untimed.feature_names
        self.assertEqual(names[-1], "padding_mask")
        self.assertIn("valid:j3", names)
        self.assertIn("interpolated:j3", names)

    def test_only_train_rows_can_fit_r_preprocessor(self):
        module = self._module()
        train = [_record("a", "g1", "train", 3), _record("b", "g2", "train", 4)]
        with self.assertRaisesRegex(ValueError, "Train-only"):
            module.fit_train_realtime_preprocessor(train + [_record("v", "gv", "validation", 2)])

    def test_sequence_over_predeclared_padding_bound_is_rejected_without_truncation(self):
        module = self._module()
        train = [_record("a", "g1", "train", 33), _record("b", "g2", "train", 4)]
        with self.assertRaisesRegex(ValueError, "exceeds the predeclared padded maximum"):
            module.fit_train_realtime_preprocessor(train, max_length=32)

    def test_r_rejects_time_that_does_not_match_source_timestamps(self):
        module = self._module()
        train = [_record("a", "g1", "train", 3), _record("b", "g2", "train", 4)]
        preprocessor = module.fit_train_realtime_preprocessor(train)
        invalid = _record("v", "gv", "validation", 3)
        invalid["delta_t_seconds"] = np.asarray([0.0, 0.2, 0.2])
        with self.assertRaisesRegex(ValueError, "original timestamp"):
            module.transform_realtime_sequence(preprocessor, invalid)

    def test_e4_fit_matrix_and_time_ablation_are_predeclared(self):
        try:
            import yaml
        except ModuleNotFoundError:
            self.skipTest("PyYAML is unavailable to read the project experiment config")
        config_path = Path(__file__).resolve().parents[1] / "configs/default.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))["e4"]
        self.assertEqual(config["planned_model_target_input_fits"], 24)
        self.assertEqual(config["model_ids"], ["Q05", "Q06", "Q07", "Q08"])
        self.assertEqual(config["inputs"], ["D_matched", "R_no_time", "R_time"])
        self.assertEqual(config["max_sequence_length"], 32)
        self.assertFalse(config["preprocessor"]["validation_used_for_fit"])
        self.assertFalse(config["preprocessor"]["test_values_parsed"])

    def test_matched_d_and_r_no_time_have_identical_channel_schema(self):
        module = self._module()
        from dtw_prefix import fit_train_sequence_preprocessor

        source_train = [_record("a", "g1", "train", 3), _record("b", "g2", "train", 4, 0.2)]
        aligned_train = []
        for row in source_train:
            aligned_train.append({
                "pitch_uid": row["pitch_uid"], "game_pk": row["game_pk"], "split": "train",
                "geometry": np.tile(row["geometry"][[0]], (5, 1)),
                "elapsed_seconds": np.linspace(0.0, row["duration_sec"], 5),
                "duration_sec": row["duration_sec"],
                "path": np.asarray([[index, min(index, len(row["geometry"]) - 1)] for index in range(5)]),
            })
        d_scaler = fit_train_sequence_preprocessor(aligned_train, representation="D")
        validation = _record("v", "gv", "validation", 3, 0.1)
        aligned_validation = {
            "pitch_uid": "v", "game_pk": "gv", "split": "validation",
            "geometry": np.tile(validation["geometry"][[0]], (5, 1)),
            "elapsed_seconds": np.linspace(0.0, validation["duration_sec"], 5),
            "duration_sec": validation["duration_sec"],
            "path": np.asarray([[index, min(index, len(validation["geometry"]) - 1)] for index in range(5)]),
        }
        d_input = module.build_matched_d_sequence(d_scaler, aligned_validation, validation)
        r_scaler = module.fit_train_realtime_preprocessor(source_train, max_length=5, include_time_features=False)
        r_input = module.transform_realtime_sequence(r_scaler, validation)
        self.assertEqual(d_input["features"].shape, r_input["features"].shape)
        self.assertEqual(tuple(d_scaler.center.shape), (2,))
        self.assertTrue(d_input["frame_mask"].all())
        self.assertTrue(np.isfinite(d_input["features"]).all())


class E4MaskedModelTests(unittest.TestCase):
    def test_d_and_r_no_time_parameter_counts_match_and_time_adds_input_weights(self):
        try:
            import torch
            import e3_pipeline
        except ModuleNotFoundError as exc:
            if exc.name in {"torch", "e3_pipeline"}:
                self.skipTest(f"E4 PyTorch dependency unavailable: {exc.name}")
            raise
        torch.set_num_threads(1)
        for model_id in ("Q05", "Q06", "Q07", "Q08"):
            with self.subTest(model_id=model_id):
                matched = e3_pipeline._build_torch_model(model_id, input_channels=59, n_classes=13)
                no_time = e3_pipeline._build_torch_model(model_id, input_channels=59, n_classes=13)
                timed = e3_pipeline._build_torch_model(model_id, input_channels=61, n_classes=13)
                count = lambda model: sum(parameter.numel() for parameter in model.parameters())
                self.assertEqual(count(matched), count(no_time))
                expected_delta = {"Q05": 96, "Q06": 96, "Q07": 96, "Q08": 128}[model_id]
                self.assertEqual(count(timed) - count(no_time), expected_delta)

    def test_padding_values_do_not_affect_masked_neural_inference(self):
        try:
            import torch
            import e3_pipeline
        except ModuleNotFoundError as exc:
            if exc.name in {"torch", "e3_pipeline"}:
                self.skipTest(f"E4 PyTorch dependency unavailable: {exc.name}")
            raise
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(3)
        values = torch.randn((3, 8, 5), generator=generator)
        mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0], [1] * 8], dtype=torch.bool)
        changed = values.clone()
        changed[~mask] = 1e5
        for model_id in ("Q05", "Q06", "Q07", "Q08"):
            with self.subTest(model_id=model_id):
                torch.manual_seed(42)
                model = e3_pipeline._build_torch_model(model_id, input_channels=5, n_classes=3).eval()
                with torch.no_grad():
                    actual = model(values, mask)
                    altered = model(changed, mask)
                torch.testing.assert_close(actual, altered, rtol=0, atol=0)

    def test_padding_length_does_not_change_cnn_or_tcn_prefix_inference(self):
        try:
            import torch
            import e3_pipeline
        except ModuleNotFoundError as exc:
            if exc.name in {"torch", "e3_pipeline"}:
                self.skipTest(f"E4 PyTorch dependency unavailable: {exc.name}")
            raise
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(17)
        prefix = torch.randn((3, 5, 7), generator=generator)
        short_mask = torch.ones((3, 5), dtype=torch.bool)
        padded = torch.full((3, 12, 7), 9e4)
        padded[:, :5] = prefix
        long_mask = torch.zeros((3, 12), dtype=torch.bool)
        long_mask[:, :5] = True
        for model_id in ("Q05", "Q06", "Q07", "Q08"):
            with self.subTest(model_id=model_id):
                torch.manual_seed(42)
                model = e3_pipeline._build_torch_model(model_id, input_channels=7, n_classes=4).eval()
                with torch.no_grad():
                    observed_short = model(prefix, short_mask)
                    observed_long = model(padded, long_mask)
                torch.testing.assert_close(observed_short, observed_long, rtol=0, atol=1e-6)

    def test_torch_fit_returns_one_train_loss_per_fixed_epoch(self):
        try:
            import torch
            import e3_pipeline
        except ModuleNotFoundError as exc:
            if exc.name in {"torch", "e3_pipeline"}:
                self.skipTest(f"E4 PyTorch dependency unavailable: {exc.name}")
            raise
        torch.set_num_threads(1)
        rng = np.random.default_rng(42)
        x_train = rng.normal(size=(12, 8, 4)).astype(np.float32)
        y_train = np.asarray([0, 1] * 6)
        x_validation = rng.normal(size=(3, 8, 4)).astype(np.float32)
        train_mask = np.asarray([[1] * (index % 5 + 2) + [0] * (8 - (index % 5 + 2)) for index in range(12)], dtype=bool)
        val_mask = np.asarray([[1] * 4 + [0] * 4] * 3, dtype=bool)
        _, probabilities, config = e3_pipeline._fit_torch_model(
            "Q05", x_train, y_train, x_validation, 2,
            train_frame_mask=train_mask, validation_frame_mask=val_mask,
        )
        self.assertEqual(len(config["epoch_train_losses"]), config["epochs"])
        self.assertTrue(np.isfinite(config["epoch_train_losses"]).all())
        self.assertEqual(config["learning_rate"], 0.001)
        self.assertEqual(probabilities.shape, (3, 2))
        self.assertFalse(config["validation_used_for_fit"])

    def test_synthetic_e4_pipeline_creates_all_metrics_losses_and_pairs(self):
        try:
            import torch
            from e3_data import E3Data
            from e4_pipeline import run_e4
        except ModuleNotFoundError as exc:
            if exc.name in {"torch", "e3_data", "e4_pipeline"}:
                self.skipTest(f"E4 pipeline dependency unavailable: {exc.name}")
            raise
        import tempfile

        torch.set_num_threads(1)
        names = tuple(f"g{i:02d}" for i in range(17))
        joints = tuple(f"j{i:02d}" for i in range(12))
        records = []
        for split, count, offset in (("train", 13, 0), ("validation", 2, 100)):
            for index in range(count):
                pitch = offset + index
                times = np.arange(4, dtype=np.float64) * 0.033
                geometry = np.stack([
                    np.linspace(-1, 1, 17) * (1.0 + pitch * 0.002) + frame * 0.05
                    for frame in range(4)
                ]).astype(np.float32)
                valid = np.ones((4, 12), dtype=bool)
                interpolated = np.zeros_like(valid)
                records.append({
                    "pitch_uid": f"p{pitch}", "video_id": f"v{pitch}",
                    "game_pk": f"game-{split}-{index}", "split": split,
                    "zone_id": index if split == "train" else index,
                    "outside": index % 2,
                    "geometry": geometry, "channel_names": names, "joint_names": joints,
                    "elapsed_seconds": times.copy(), "realtime_elapsed_seconds": times.copy(),
                    "timestamps_sec": times.copy(), "delta_t_seconds": np.r_[0.0, np.diff(times)],
                    "joint_valid_mask": valid, "joint_interpolated_mask": interpolated,
                    "duration_sec": float(times[-1]),
                })
        data = E3Data(records=tuple(records), input_hashes=(), n_no_fs_excluded=0,
                      no_fs_excluded_by_split={"train": 0, "validation": 0}, test_target_values_parsed=0)
        with tempfile.TemporaryDirectory() as temporary:
            summary = run_e4(data, Path(temporary))
            self.assertEqual(summary["status"], "PASSED")
            self.assertEqual(summary["planned_fit_count"], 24)
            self.assertEqual(summary["completed_fit_count"], 24)
            self.assertEqual(summary["validation_metric_rows"], 24)
            self.assertEqual(summary["paired_comparison_rows"], 24)
            self.assertEqual(summary["training_loss_rows"], 480)
            self.assertEqual(summary["test_target_values_parsed"], 0)
        with tempfile.TemporaryDirectory() as temporary:
            replay = run_e4(data, Path(temporary), model_ids=("Q05", "Q06"))
            self.assertEqual(replay["status"], "PASSED")
            self.assertEqual(replay["model_ids"], ["Q05", "Q06"])
            self.assertEqual(replay["planned_fit_count"], 12)
            self.assertEqual(replay["completed_fit_count"], 12)
            self.assertEqual(replay["training_loss_rows"], 240)
