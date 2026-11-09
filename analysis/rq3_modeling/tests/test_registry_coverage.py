import unittest
from pathlib import Path

from registry import load_registry, validate_registry


class RegistryCoverageTests(unittest.TestCase):
    def test_registry_has_all_twenty_nine_candidates_with_block_reasons(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "model_registry.yaml"
        registry = load_registry(path)
        result = validate_registry(registry)
        self.assertEqual(result["model_count"], 29)
        self.assertEqual(result["blocked_count"], 29)
        self.assertEqual(result["attempt_count"], 0)
