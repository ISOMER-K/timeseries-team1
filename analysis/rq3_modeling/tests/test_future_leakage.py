import unittest

import numpy as np

from cutoff import prefix_stop
from leakage import validate_feature_columns


class FutureLeakageTests(unittest.TestCase):
    def test_prefix_crop_never_includes_samples_after_fs(self):
        timestamps = np.array([0.0, 0.1, 0.2, 0.3])
        stop = prefix_stop(timestamps, fs_time=0.2)
        self.assertEqual(stop, 3)
        self.assertLessEqual(timestamps[:stop].max(), 0.2)

    def test_forward_difference_sample_at_fs_is_excluded(self):
        timestamps = np.array([0.0, 0.1, 0.2, 0.3])
        self.assertEqual(prefix_stop(timestamps, fs_time=0.2, requires_next_frame=True), 2)

    def test_post_outcome_and_identity_columns_are_rejected_as_inputs(self):
        with self.assertRaisesRegex(ValueError, "zone_id"):
            validate_feature_columns(["balls", "throw_elbow_angle", "zone_id"])
