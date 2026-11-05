"""data/extracted와 data/preprocessed를 분석 입력에서 구분하는지 확인합니다."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analysis_input import preprocessing_directory


class DataLayoutTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def dataset(self,name):
        path=self.root/'data/preprocessed'/name
        path.mkdir(parents=True);(path/'pose_30fps.npz').write_bytes(b'path-check')
        return path

    def test_project_data_collection_and_direct_dataset(self):
        data=self.dataset('Cole_v1')
        for path in [self.root,self.root/'data',self.root/'data/preprocessed',data]:
            self.assertEqual(preprocessing_directory(path),data)

    def test_multiple_datasets_need_explicit_selection(self):
        a=self.dataset('Cole_v1');self.dataset('Nola_v1')
        with self.assertRaisesRegex(ValueError,'여러 개'):preprocessing_directory(self.root)
        self.assertEqual(preprocessing_directory(a),a)

    def test_extracted_is_never_selected_as_preprocessed(self):
        raw=self.root/'data/extracted/batch1';raw.mkdir(parents=True)
        (raw/'pitch.npz').write_bytes(b'raw')
        self.assertEqual(preprocessing_directory(self.root),self.root)
        self.assertNotEqual(preprocessing_directory(self.root),raw)


if __name__=='__main__':unittest.main(verbosity=2)
