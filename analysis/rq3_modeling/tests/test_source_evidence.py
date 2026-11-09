import unittest

from audit_delivery import extract_affine_evidence


class SourceEvidenceTests(unittest.TestCase):
    def test_affine_claim_requires_matching_source_text(self):
        evidence = extract_affine_evidence("No camera correction is documented here.")
        self.assertFalse(evidence["contains_affine_method_none"])
        self.assertFalse(evidence["contains_A_equals_A_uncal"])

    def test_affine_claim_is_derived_from_matching_source_lines(self):
        text = "| method | `affine_method = none`, `A` = `A_uncal` |" + chr(10)
        evidence = extract_affine_evidence(text)
        self.assertTrue(evidence["contains_affine_method_none"])
        self.assertTrue(evidence["contains_A_equals_A_uncal"])
        self.assertEqual(evidence["line_numbers"], [1])
