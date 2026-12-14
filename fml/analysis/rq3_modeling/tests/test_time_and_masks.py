import unittest

import numpy as np

from sequences import make_sequence_prefix


class TimeAndMaskTests(unittest.TestCase):
    def test_real_elapsed_time_and_masks_survive_prefix_crop(self):
        result = make_sequence_prefix(
            values=np.arange(8, dtype=float).reshape(4, 2),
            timestamps=np.array([1.0, 1.03, 1.10, 1.13]),
            fs_index=2,
            valid=np.array([True, True, False, True]),
            interpolated=np.array([False, True, False, False]),
        )
        self.assertEqual(result["values"].shape, (3, 2))
        np.testing.assert_allclose(result["elapsed_seconds"], [0.0, 0.03, 0.10])
        np.testing.assert_allclose(result["delta_t"], [0.0, 0.03, 0.07])
        self.assertEqual(result["valid"].tolist(), [True, True, False])
        self.assertEqual(result["interpolated"].tolist(), [False, True, False])
        self.assertEqual(result["padding"].tolist(), [False, False, False])

    def test_empty_or_non_monotonic_time_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "monotonic"):
            make_sequence_prefix(
                values=np.ones((2, 1)), timestamps=np.array([1.0, 0.9]), fs_index=1,
                valid=np.ones(2, dtype=bool), interpolated=np.zeros(2, dtype=bool),
            )
