import unittest

from evaluation import paired_ids


class PairedEvaluationTests(unittest.TestCase):
    def test_paired_ids_use_intersection_in_stable_left_order(self):
        self.assertEqual(paired_ids(["p3", "p1", "p2"], ["p2", "p3"]), ["p3", "p2"])

    def test_comparison_without_shared_pitch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no shared pitch IDs"):
            paired_ids(["a"], ["b"])
