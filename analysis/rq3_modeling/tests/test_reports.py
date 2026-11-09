import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from audit_delivery import write_audit_bundle


class AuditReportTests(unittest.TestCase):
    def test_split_support_keeps_integer_zone_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            write_audit_bundle(
                {}, [], pd.DataFrame({
                    "pitch_uid": ["a", "b"], "game_pk": [1, 1],
                    "zone_source_raw": [1, 2], "zone_id": [0, 1],
                }),
                pd.Series([0, 1]), pd.Series([0, 1]), output_dir,
            )
            with (output_dir / "split_support.csv").open(encoding="utf-8", newline="") as source:
                rows = list(csv.DictReader(source))
            raw_csv = (output_dir / "split_support.csv").read_bytes()
        zone_rows = [row for row in rows if row["target"] == "13_zone"]
        self.assertEqual([row["zone_id"] for row in zone_rows], ["0", "1"])
        self.assertNotIn(b"\r\n", raw_csv)
