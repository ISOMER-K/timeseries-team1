import importlib
import unittest

import numpy as np

from dtw_prefix import build_d_dplus_inputs, fit_train_dtw_template, transform_prefix_sequence


def _raw_clip():
    frames = 20
    base = np.asarray([
        [-1.0, 0.0], [1.0, 0.0], [-1.0, 1.0], [1.0, 1.0],
        [-1.0, 2.0], [1.0, 2.0], [-0.5, 2.0], [0.5, 2.0],
        [-0.5, 3.0], [0.5, 3.0], [-0.5, 4.0], [0.5, 4.0],
    ])
    xy = np.repeat(base[None, :, :], frames, axis=0)
    for frame in range(frames):
        xy[frame, 1, 0] += 0.01 * frame
        xy[frame, 8, 1] += 0.015 * frame
    scores = np.ones((frames, 12), dtype=float)
    times = np.arange(frames, dtype=float) / 30.0
    indices = np.arange(frames, dtype=np.int64) * 2
    return xy, scores, times, indices


class E3PrefixSequenceTests(unittest.TestCase):
    def _builder(self):
        try:
            module = importlib.import_module("e3_data")
        except ModuleNotFoundError as exc:
            if exc.name == "e3_data":
                self.fail("E3 must add e3_data.build_prefix_geometry_sequence")
            raise
        builder = getattr(module, "build_prefix_geometry_sequence", None)
        self.assertTrue(callable(builder), "E3 must crop raw keypoints at FS before making geometry sequences")
        return builder

    def test_sequence_is_the_source_pkh_through_detected_fs_window(self):
        builder = self._builder()
        xy, scores, times, frames = _raw_clip()
        result = builder(
            xy, scores, times, frames,
            metadata={"pitch_uid": "p1", "video_id": "v1", "game_pk": "g1", "split": "train"},
            event_pkh_idx=8, fs_idx=12, event_onset_idx=6,
            duration_sec=float(times[12] - times[8]), fps=30.0,
            resample_method="decimate_2",
        )
        self.assertEqual(result["geometry"].shape, (5, len(result["channel_names"])))
        self.assertEqual(result["source_pkh_idx"], 8)
        self.assertEqual(result["source_fs_idx"], 12)
        self.assertAlmostEqual(float(result["elapsed_seconds"][0]), 0.0)
        self.assertAlmostEqual(float(result["elapsed_seconds"][-1]), result["duration_sec"])
        self.assertEqual(result["timestamps_sec"].shape, (5,))
        self.assertEqual(result["delta_t_seconds"].shape, (5,))
        self.assertEqual(result["joint_valid_mask"].shape, (5, 12))
        self.assertEqual(result["joint_interpolated_mask"].shape, (5, 12))
        self.assertEqual(result["keypoints_normalized_xy"].shape, (5, 12, 2))
        self.assertEqual(result["joint_confidence"].shape, (5, 12))
        self.assertEqual(result["joint_observed_mask"].shape, (5, 12))
        self.assertEqual(result["confidence_observed_mask"].shape, (5, 12))

    def test_post_fs_raw_mutation_cannot_change_prefix_geometry_or_time(self):
        builder = self._builder()
        original = _raw_clip()
        baseline = builder(
            *original,
            metadata={"pitch_uid": "p1", "video_id": "v1", "game_pk": "g1", "split": "validation"},
            event_pkh_idx=8, fs_idx=12, event_onset_idx=6,
            duration_sec=float(original[2][12] - original[2][8]), fps=30.0,
            resample_method="decimate_2",
        )
        changed = tuple(array.copy() for array in original)
        changed[0][13:] = 1e6
        changed[1][13:] = 0.0
        changed[2][13:] += 1000.0
        changed[3][13:] += 999999
        mutated = builder(
            *changed,
            metadata={"pitch_uid": "p1", "video_id": "v1", "game_pk": "g1", "split": "validation"},
            event_pkh_idx=8, fs_idx=12, event_onset_idx=6,
            duration_sec=float(original[2][12] - original[2][8]), fps=30.0,
            resample_method="decimate_2",
        )
        np.testing.assert_array_equal(baseline["geometry"], mutated["geometry"])
        np.testing.assert_array_equal(baseline["elapsed_seconds"], mutated["elapsed_seconds"])
        np.testing.assert_array_equal(baseline["timestamps_sec"], mutated["timestamps_sec"])
        np.testing.assert_array_equal(baseline["delta_t_seconds"], mutated["delta_t_seconds"])
        np.testing.assert_array_equal(baseline["joint_valid_mask"], mutated["joint_valid_mask"])
        np.testing.assert_array_equal(baseline["joint_interpolated_mask"], mutated["joint_interpolated_mask"])
        np.testing.assert_array_equal(baseline["keypoints_normalized_xy"], mutated["keypoints_normalized_xy"])
        np.testing.assert_array_equal(baseline["joint_confidence"], mutated["joint_confidence"])
        np.testing.assert_array_equal(baseline["joint_observed_mask"], mutated["joint_observed_mask"])
        np.testing.assert_array_equal(baseline["confidence_observed_mask"], mutated["confidence_observed_mask"])
        self.assertEqual(baseline["duration_sec"], mutated["duration_sec"])

    def test_post_fs_validation_mutation_cannot_change_d_or_d_plus_alignment(self):
        builder = self._builder()
        train_records = []
        for pitch_uid, game_pk, elbow_shift in (("a", "g1", 0.0), ("b", "g2", 0.03), ("c", "g3", -0.02)):
            xy, scores, times, frames = _raw_clip()
            xy[:, 1, 0] += elbow_shift
            train_records.append(builder(
                xy, scores, times, frames,
                metadata={"pitch_uid": pitch_uid, "video_id": f"v-{pitch_uid}", "game_pk": game_pk, "split": "train"},
                event_pkh_idx=8, fs_idx=12, event_onset_idx=6,
                duration_sec=float(times[12] - times[8]), fps=30.0,
                resample_method="decimate_2",
            ))
        source = _raw_clip()
        validation = builder(
            *source,
            metadata={"pitch_uid": "v", "video_id": "v-v", "game_pk": "g-validation", "split": "validation"},
            event_pkh_idx=8, fs_idx=12, event_onset_idx=6,
            duration_sec=float(source[2][12] - source[2][8]), fps=30.0,
            resample_method="decimate_2",
        )
        template = fit_train_dtw_template(
            train_records, evaluation_records=[validation],
            template_length=7, medoid_candidate_count=3, dba_iterations=1,
        )
        aligned_before = transform_prefix_sequence(template, validation)
        d_inputs_before = build_d_dplus_inputs(aligned_before)

        changed = tuple(array.copy() for array in source)
        changed[0][13:] = -1e8
        changed[1][13:] = 0.0
        changed[2][13:] += 777.0
        changed[3][13:] += 888888
        validation_after = builder(
            *changed,
            metadata={"pitch_uid": "v", "video_id": "v-v", "game_pk": "g-validation", "split": "validation"},
            event_pkh_idx=8, fs_idx=12, event_onset_idx=6,
            duration_sec=float(source[2][12] - source[2][8]), fps=30.0,
            resample_method="decimate_2",
        )
        aligned_after = transform_prefix_sequence(template, validation_after)
        d_inputs_after = build_d_dplus_inputs(aligned_after)

        np.testing.assert_array_equal(aligned_before["geometry"], aligned_after["geometry"])
        np.testing.assert_array_equal(aligned_before["path"], aligned_after["path"])
        for representation in ("D", "D+"):
            np.testing.assert_array_equal(
                d_inputs_before[representation]["sequence"],
                d_inputs_after[representation]["sequence"],
            )
            self.assertEqual(
                d_inputs_before[representation]["duration_sec"],
                d_inputs_after[representation]["duration_sec"],
            )
