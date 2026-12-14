"""새 preprocess/ 구조와 과거 입력 경로를 구분합니다."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analysis_input import preprocessing_directory


class PreprocessDirectoryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def test_dataset_root_and_preprocess_path(self):
        pre=self.root/'preprocess';pre.mkdir();(pre/'pose_30fps.npz').write_bytes(b'path-test')
        self.assertEqual(preprocessing_directory(self.root),pre)
        self.assertEqual(preprocessing_directory(pre),pre)

    def test_nested_pitcher_mapping(self):
        pre=self.root/'preprocess';pre.mkdir();(pre/'pitcher_runs.json').write_text('[]',encoding='utf-8')
        self.assertEqual(preprocessing_directory(self.root),pre)

    def test_legacy_path_preserved(self):
        (self.root/'pose_30fps.npz').write_bytes(b'legacy')
        self.assertEqual(preprocessing_directory(self.root),self.root)

    def test_duplicate_roots_rejected(self):
        (self.root/'pose_30fps.npz').write_bytes(b'legacy')
        pre=self.root/'preprocess';pre.mkdir();(pre/'pose_30fps.npz').write_bytes(b'new')
        with self.assertRaises(ValueError):preprocessing_directory(self.root)


if __name__=='__main__':unittest.main(verbosity=2)
