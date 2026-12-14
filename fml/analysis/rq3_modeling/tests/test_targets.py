import unittest

from targets import encode_zone, encode_inside_outside


class TargetTests(unittest.TestCase):
    def test_savant_zones_have_fixed_thirteen_class_mapping(self):
        self.assertEqual([encode_zone(z) for z in [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]], list(range(13)))

    def test_inside_outside_uses_recorded_zone_only(self):
        self.assertEqual([encode_inside_outside(z) for z in (1, 9, 11, 14)], [0, 0, 1, 1])

    def test_unknown_savant_zone_is_rejected(self):
        with self.assertRaises(ValueError):
            encode_zone(10)

    def test_non_integer_and_boolean_zone_values_are_rejected(self):
        for raw in (1.9, float("nan"), True):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    encode_zone(raw)
                with self.assertRaises(ValueError):
                    encode_inside_outside(raw)
