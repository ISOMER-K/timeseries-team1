import unittest

from dtw_prefix import validate_template_scope


class DTWTemplateScopeTests(unittest.TestCase):
    def test_template_may_only_use_training_pitch_ids(self):
        validate_template_scope(["a", "b"], train_ids=["a", "b", "c"], evaluation_ids=["d"])

    def test_validation_pitch_cannot_contribute_to_template(self):
        with self.assertRaisesRegex(ValueError, "outside training"):
            validate_template_scope(["a", "v"], train_ids=["a", "b"], evaluation_ids=["v"])
