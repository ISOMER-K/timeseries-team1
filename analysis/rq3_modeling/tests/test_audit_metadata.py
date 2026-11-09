import tempfile
import unittest
from pathlib import Path

import numpy as np

from audit_delivery import feature_cohort_game_count, npz_member_metadata


class AuditMetadataTests(unittest.TestCase):
    def test_feature_cohort_game_count_uses_only_ids_in_the_feature_intersection(self):
        import pandas as pd

        labels = pd.DataFrame({
            "video_id": ["v1", "v2", "v3", "v4"],
            "game_pk": [10, 10, 20, 30],
        })
        self.assertEqual(feature_cohort_game_count(labels, {"v1", "v3"}), 2)

    def test_npz_header_audit_reads_shapes_without_using_file_paths_as_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tiny.npz"
            np.savez_compressed(path, values=np.ones((3, 2), dtype=np.float32), ids=np.array(["a", "b"]))
            info = npz_member_metadata(path)
        self.assertEqual(info["values"]["shape"], [3, 2])
        self.assertEqual(info["values"]["dtype"], "float32")
        self.assertEqual(info["values"]["nbytes"], 24)
