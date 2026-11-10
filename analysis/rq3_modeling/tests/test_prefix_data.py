import unittest

import numpy as np

from prefix_data import ROLE_JOINTS, assert_cutoff_mapping, prepare_fs_prefix


def sample_clip(n=24):
    times = np.arange(n, dtype=np.float64) / 30.0
    frames = (900 + 2 * np.arange(n)).astype(np.int64)
    xy = np.zeros((n, 12, 2), dtype=np.float32)
    xy[:, :, 0] = 100.0 + np.arange(12)[None, :] * 2.0
    xy[:, :, 1] = 200.0
    xy[:, 0:2, 1] = 100.0
    xy[:, 6:8, 1] = 200.0
    # A prefix-local lead-knee lift with a clear maximum before FS.
    lift = np.array([0, 0, 0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 0.8, 0.5, 0.2] + [0.1] * (n - 12))
    xy[:, 8, 1] = 200.0 - 50.0 * lift
    scores = np.full((n, 12), 0.99, dtype=np.float32)
    return xy, scores, times, frames


def prepare(xy, scores, times, frames, fs_idx=18):
    return prepare_fs_prefix(
        xy,
        scores,
        times,
        frames,
        fs_idx,
        event_pkh_idx=8,
        event_onset_idx=3,
        resample_method="decimate_2",
        joint_names=ROLE_JOINTS,
        throws="R",
        expected_fs_frame=int(frames[fs_idx]),
        expected_fs_time_sec=float(times[fs_idx]),
    )


class PrefixDataTests(unittest.TestCase):
    def test_post_fs_perturbation_does_not_change_rebuilt_prefix(self):
        xy, scores, times, frames = sample_clip()
        before = prepare(xy, scores, times, frames)
        changed = xy.copy()
        changed[19:] += 100_000
        scores_changed = scores.copy()
        scores_changed[19:] = 0
        times_changed = times.copy()
        times_changed[19:] += 500
        frames_changed = frames.copy()
        frames_changed[19:] += 5000
        after = prepare(changed, scores_changed, times_changed, frames_changed)
        np.testing.assert_array_equal(before.normalized_xy, after.normalized_xy)
        np.testing.assert_array_equal(before.valid, after.valid)
        np.testing.assert_array_equal(before.interpolated, after.interpolated)
        np.testing.assert_array_equal(before.frame_indices, after.frame_indices)
        self.assertEqual(before.pkh_idx, after.pkh_idx)
        self.assertEqual(before.pkh_prefix_idx, after.pkh_prefix_idx)
        self.assertEqual(before.scale_source, after.scale_source)
        self.assertEqual(before.scale_px, after.scale_px)

    def test_gap_reaching_fs_is_not_interpolated_from_post_fs_frame(self):
        xy, scores, times, frames = sample_clip()
        fs_idx = 18
        xy[fs_idx - 1:fs_idx + 1, 5] = np.nan
        rebuilt = prepare(xy, scores, times, frames, fs_idx=fs_idx)
        self.assertFalse(rebuilt.interpolated[fs_idx - 1, 5])
        self.assertFalse(rebuilt.valid[fs_idx - 1, 5])
        self.assertFalse(rebuilt.valid[fs_idx, 5])
        self.assertEqual(len(rebuilt.timestamps_sec), fs_idx + 1)

    def test_rejects_interpolated_resampling_and_wrong_joint_order(self):
        xy, scores, times, frames = sample_clip()
        arguments = dict(
            xy_raw=xy,
            scores=scores,
            timestamps_sec=times,
            frame_indices=frames,
            fs_idx=18,
            event_pkh_idx=8,
            event_onset_idx=3,
            resample_method="interpolate",
            joint_names=ROLE_JOINTS,
        )
        with self.assertRaisesRegex(ValueError, "resampling provenance"):
            prepare_fs_prefix(**arguments)
        arguments["resample_method"] = "decimate_2"
        arguments["joint_names"] = tuple(reversed(ROLE_JOINTS))
        with self.assertRaisesRegex(ValueError, "role-joint order"):
            prepare_fs_prefix(**arguments)

    def test_cutoff_mapping_checks_frame_and_time(self):
        _, _, times, frames = sample_clip()
        assert_cutoff_mapping(times, frames, 18, expected_frame=frames[18], expected_time_sec=times[18])
        with self.assertRaisesRegex(ValueError, "frame does not match"):
            assert_cutoff_mapping(times, frames, 18, expected_frame=frames[18] + 1)
        with self.assertRaisesRegex(ValueError, "time does not match"):
            assert_cutoff_mapping(times, frames, 18, expected_time_sec=times[18] + 0.1)


if __name__ == "__main__":
    unittest.main()
