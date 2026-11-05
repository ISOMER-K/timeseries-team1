"""전처리 표를 tables/로 모으고 다음 단계에 연결하는지 확인합니다."""
from pathlib import Path
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_pipeline as pipeline
from input_data import preprocessing_table,InputDataError


class PreprocessingTablesTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def test_collect_before_next_step(self):
        plan=[pipeline.Step('선별',('fake','first')),pipeline.Step('정제',('fake','second'))]
        def fake(command,**kwargs):
            if command[-1]=='first':(self.root/'s1_selection.csv').write_text('video_id\na\n',encoding='utf-8')
            else:
                self.assertTrue((self.root/'tables/s1_selection.csv').is_file())
                (self.root/'s2_summary.csv').write_text('video_id\na\n',encoding='utf-8')
        with patch.object(pipeline.subprocess,'run',side_effect=fake),contextlib.redirect_stdout(io.StringIO()):
            pipeline.execute_plan(plan,self.root)
        self.assertTrue((self.root/'tables/s2_summary.csv').is_file())
        self.assertFalse((self.root/'s1_selection.csv').exists())
        self.assertTrue((self.root/'figures').is_dir())

    def test_failure_still_preserves_generated_tables(self):
        def fake(*args,**kwargs):
            (self.root/'s4_validation.csv').write_text('key\n',encoding='utf-8')
            raise subprocess.CalledProcessError(4,'fake')
        with patch.object(pipeline.subprocess,'run',side_effect=fake),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):pipeline.execute_plan([pipeline.Step('평가',('fake',))],self.root)
        self.assertTrue((self.root/'tables/s4_validation.csv').is_file())

    def test_event_and_normalization_tables_follow_stage_numbers(self):
        names = ['s3_events.csv', 's3_interval_ranges.csv', 's4_summary.csv',
                 's4_validation.csv', 's4_game_calibration.csv', 's4_method_choice.json']
        for name in names:
            (self.root / name).write_bytes(('payload:' + name).encode())
        pipeline.collect_preprocessing_tables(self.root)
        for name in names:
            self.assertFalse((self.root / name).exists())
            self.assertEqual((self.root / 'tables' / name).read_bytes(), ('payload:' + name).encode())

    def test_collect_never_overwrites(self):
        (self.root/'tables').mkdir();(self.root/'tables/s1_selection.csv').write_text('original',encoding='utf-8')
        (self.root/'s1_selection.csv').write_text('new',encoding='utf-8')
        with self.assertRaises(ValueError):pipeline.collect_preprocessing_tables(self.root)
        self.assertEqual((self.root/'tables/s1_selection.csv').read_text(encoding='utf-8'),'original')
        self.assertEqual((self.root/'s1_selection.csv').read_text(encoding='utf-8'),'new')

    def test_new_and_legacy_tables_resolve_without_ambiguity(self):
        original=self.root/'s3_events.csv';original.write_text('legacy',encoding='utf-8')
        self.assertEqual(preprocessing_table(self.root,'s3_events.csv'),original)
        (self.root/'tables').mkdir();moved=self.root/'tables/s3_events.csv';original.rename(moved)
        self.assertEqual(preprocessing_table(self.root,'s3_events.csv'),moved)
        original.write_text('ambiguous',encoding='utf-8')
        with self.assertRaises(InputDataError):preprocessing_table(self.root,'s3_events.csv')


if __name__=='__main__':unittest.main(verbosity=2)
