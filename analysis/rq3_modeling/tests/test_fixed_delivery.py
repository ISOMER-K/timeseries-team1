import tempfile
import unittest
from pathlib import Path

from fixed_delivery import _read_train_validation_targets


class FixedDeliveryTests(unittest.TestCase):
    def test_test_target_cells_are_not_parsed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "train_manifest_v1.csv").write_text(
                "pitch_uid,video_id,zone_source_raw,zone_id\ntrain_p,train_v,1,0\n",
                encoding="utf-8",
            )
            (root / "validation_manifest_v1.csv").write_text(
                "pitch_uid,video_id,zone_source_raw,zone_id\nval_p,val_v,14,12\n",
                encoding="utf-8",
            )
            labels = root / "labels.csv"
            labels.write_text(
                "pitch_uid,zone_source_raw,zone_id,field_status\n"
                "train_p,1,0,observed\n"
                "val_p,14,12,observed\n"
                "test_p,TEST_TARGET_MUST_NOT_PARSE,TEST_TARGET_MUST_NOT_PARSE,observed\n",
                encoding="utf-8",
            )
            support, mismatch, support_json = _read_train_validation_targets(
                labels,
                root,
                {"train": {"train_p"}, "validation": {"val_p"}, "test": {"test_p"}},
            )
        self.assertEqual(mismatch, {"train": 0, "validation": 0})
        self.assertEqual(support_json, {"train": {"0": 1}, "validation": {"12": 1}})
        self.assertEqual(support["train"]["0"], 1)
        self.assertEqual(support["validation"]["12"], 1)


if __name__ == "__main__":
    unittest.main()
