import unittest
from types import SimpleNamespace

import numpy as np

from e2_features import geometry_channels, extract_sut_features
from prefix_data import ROLE_JOINTS, prepare_fs_prefix


def simple_geometry(frames=3):
    base = np.array([
        [0, 0], [1, 0], [0, 1], [1, 1], [0, 2], [1, 2],
        [0, 3], [1, 3], [0, 4], [1, 4], [0, 5], [1, 5],
    ], dtype=float)
    values = np.broadcast_to(base, (frames, *base.shape)).copy()
    values[:, 1, 0] = np.array([1.0, 2.0, 4.0])[:frames]
    valid = np.ones((frames, 12), dtype=bool)
    return values, valid


def sample_clip(n=24):
    times = np.arange(n, dtype=np.float64) / 30.0
    frames = (900 + 2 * np.arange(n)).astype(np.int64)
    xy = np.zeros((n, 12, 2), dtype=np.float32)
    xy[:, :, 0] = 100.0 + np.arange(12)[None, :] * 2.0
    xy[:, :, 1] = 200.0
    xy[:, 0:2, 1] = 100.0
    xy[:, 6:8, 1] = 200.0
    lift = np.array([0, 0, 0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 0.8, 0.5, 0.2] + [0.1] * (n - 12))
    xy[:, 8, 1] = 200.0 - 50.0 * lift
    scores = np.full((n, 12), 0.99, dtype=np.float32)
    return xy, scores, times, frames


def prepare(xy, scores, times, frames, fs_idx=18):
    return prepare_fs_prefix(
        xy, scores, times, frames, fs_idx,
        event_pkh_idx=8, event_onset_idx=3,
        resample_method="decimate_2", joint_names=ROLE_JOINTS, throws="R",
        expected_fs_frame=int(frames[fs_idx]), expected_fs_time_sec=float(times[fs_idx]),
    )


class E2FeatureTests(unittest.TestCase):
    def test_geometry_channels_have_expected_fixed_names_and_distances(self):
        xy, valid = simple_geometry(1)
        values, names = geometry_channels(xy, valid)
        self.assertEqual(values.shape, (1, len(names)))
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual(values[0, names.index("distance_shoulder_width")], 1.0)
        self.assertEqual(values[0, names.index("distance_torso")], 3.0)
        self.assertAlmostEqual(values[0, names.index("angle_throw_elbow")], np.pi)

    def test_s_is_fs_geometry_u_is_unordered_and_t_uses_elapsed_seconds(self):
        xy, valid = simple_geometry(3)
        prefix = SimpleNamespace(
            normalized_xy=xy,
            valid=valid,
            timestamps_sec=np.array([0.0, 0.1, 0.4]),
            pkh_idx=1,
            fs_idx=2,
        )
        features = extract_sut_features(prefix, duration_sec=0.3)
        self.assertEqual(features["S"]["distance_shoulder_width"], 4.0)
        self.assertAlmostEqual(features["U"]["mean_distance_shoulder_width"], 3.0)
        self.assertAlmostEqual(features["T_geometry"]["net_change_distance_shoulder_width"], 2.0)
        self.assertAlmostEqual(features["T_geometry"]["mean_step_change_distance_shoulder_width"], 2.0)
        self.assertNotIn("duration_sec", features["T_geometry"])
        self.assertNotIn("signed_rate_per_sec_distance_shoulder_width", features["T_geometry"])
        self.assertIn("signed_rate_per_sec_distance_shoulder_width", features["T_full"])
        self.assertEqual(features["U_duration"]["duration_sec"], 0.3)
        self.assertEqual(features["T_full"]["duration_sec"], 0.3)

    def test_t_geometry_does_not_change_when_recorded_time_scale_changes(self):
        xy, valid = simple_geometry(3)
        prefix = SimpleNamespace(
            normalized_xy=xy,
            valid=valid,
            timestamps_sec=np.array([0.0, 0.1, 0.4]),
            pkh_idx=0,
            fs_idx=2,
        )
        original = extract_sut_features(prefix, duration_sec=0.4)
        stretched = SimpleNamespace(**vars(prefix))
        stretched.timestamps_sec = np.array([0.0, 1.0, 4.0])
        changed = extract_sut_features(stretched, duration_sec=4.0)
        self.assertEqual(original["T_geometry"], changed["T_geometry"])
        self.assertNotEqual(
            original["T_full"]["signed_rate_per_sec_distance_shoulder_width"],
            changed["T_full"]["signed_rate_per_sec_distance_shoulder_width"],
        )

    def test_post_fs_mutation_cannot_change_extracted_sut_features(self):
        xy, scores, times, frames = sample_clip()
        before = extract_sut_features(prepare(xy, scores, times, frames), duration_sec=10 / 30)
        changed_xy = xy.copy()
        changed_xy[19:] = -99_999
        changed_scores = scores.copy()
        changed_scores[19:] = 0
        changed_times = times.copy()
        changed_times[19:] += 1000
        changed_frames = frames.copy()
        changed_frames[19:] += 5000
        after = extract_sut_features(
            prepare(changed_xy, changed_scores, changed_times, changed_frames), duration_sec=10 / 30
        )
        for input_code in ("S", "U", "T_geometry", "U_duration", "T_full"):
            self.assertEqual(before[input_code].keys(), after[input_code].keys())
            np.testing.assert_allclose(
                [before[input_code][name] for name in before[input_code]],
                [after[input_code][name] for name in before[input_code]],
                equal_nan=True,
            )


if __name__ == "__main__":
    unittest.main()
