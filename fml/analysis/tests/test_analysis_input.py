"""입력 경로·투수 선택만 검사합니다. 좌표 계산·그림 생성은 하지 않습니다."""
from pathlib import Path
import csv
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import analysis_input as source


class AnalysisInputTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.reader=self.root/'공통 코드'/'pose_io.py'
        self.reader.parent.mkdir();self.reader.write_text('# 읽기 경로만 확인',encoding='utf-8')
        self.patch=patch.object(source,'READER_PATH',self.reader);self.patch.start();self.addCleanup(self.patch.stop)

    def csv(self,path,rows):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

    def result(self,path,pitcher='Cole(R)',tables=False):
        path.mkdir(parents=True,exist_ok=True)
        (path/'pose_30fps.npz').write_bytes(b'path-only-test')
        table=path/'tables' if tables else path
        self.csv(table/'s3_events.csv',[dict(video_id='v1')])
        self.csv(table/'s1_selection.csv',[dict(video_id='v1',pitcher=pitcher)])
        return path

    def test_legacy_tables_layout(self):
        root=self.result(self.root/'기존 자료',tables=True)
        found=source.resolve_analysis_input(root)
        self.assertEqual(found.events,root/'tables/s3_events.csv')
        self.assertEqual(found.selection,root/'tables/s1_selection.csv')
        self.assertEqual(found.reader,self.reader)
        self.assertEqual(found.pitcher,'Cole(R)')

    def test_new_layout_with_reader_outside_data(self):
        root=self.result(self.root/'새 결과')
        found=source.resolve_analysis_input(root)
        self.assertEqual(found.events,root/'s3_events.csv')
        self.assertFalse((root/'code').exists())
        self.assertEqual(found.reader,self.reader)

    def test_multiple_pitchers_require_explicit_choice(self):
        root=self.root/'전체 결과';root.mkdir()
        self.result(root/'by_pitcher/a','Alpha(R)')
        self.result(root/'by_pitcher/b','Beta(R)')
        (root/'pitcher_runs.json').write_text(json.dumps([
            dict(pitcher='Alpha(R)',output='by_pitcher/a'),dict(pitcher='Beta(R)',output='by_pitcher/b')]),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'--pitcher'):source.resolve_analysis_input(root)
        with self.assertRaisesRegex(ValueError,'이름'):source.resolve_analysis_input(root,'Unknown')
        found=source.resolve_analysis_input(root,'Beta(R)')
        self.assertEqual(found.data_dir,root/'by_pitcher/b')
        self.assertEqual(found.pitcher,'Beta(R)')

    def test_mixed_pitcher_result_rejected(self):
        root=self.result(self.root/'혼합')
        self.csv(root/'s3_events.csv',[dict(video_id='v1'),dict(video_id='v2')])
        self.csv(root/'s1_selection.csv',[dict(video_id='v1',pitcher='A(R)'),dict(video_id='v2',pitcher='B(R)')])
        with self.assertRaisesRegex(ValueError,'섞여'):source.resolve_analysis_input(root)

    def test_requested_pitcher_must_match_metadata(self):
        root=self.result(self.root/'단독')
        with self.assertRaisesRegex(ValueError,'요청한 투수'):source.resolve_analysis_input(root,'Beta(R)')

    def test_old_selection_uses_manifest_identity(self):
        root=self.result(self.root/'과거',tables=True)
        self.csv(root/'tables/s1_selection.csv',[dict(video_id='v1')])
        self.csv(root/'tables/manifest.csv',[dict(video_id='v1',pitcher='Cole(R)'),dict(video_id='unrelated',pitcher='Other(R)')])
        self.assertEqual(source.resolve_analysis_input(root,'Cole(R)').pitcher,'Cole(R)')

    def test_ambiguous_tables_and_incomplete_results_rejected(self):
        root=self.result(self.root/'모호함',tables=True)
        self.csv(root/'s3_events.csv',[dict(video_id='v1')])
        with self.assertRaisesRegex(ValueError,'두 위치'):source.resolve_analysis_input(root)
        empty=self.root/'중단된 결과';empty.mkdir()
        with self.assertRaisesRegex(ValueError,'전처리 완료 좌표'):source.resolve_analysis_input(empty)

    def test_dtw_required_only_for_comparison(self):
        root=self.result(self.root/'결과')
        source.resolve_analysis_input(root)
        with self.assertRaisesRegex(ValueError,'DTW 비교'):source.resolve_analysis_input(root,require_dtw=True)
        (root/'dtw').mkdir()
        (root/'dtw/s5_dtw_path.npz').write_bytes(b'path-only')
        self.csv(root/'dtw/s5_dtw_summary.csv',[dict(video_id='v1')])
        self.assertEqual(source.resolve_analysis_input(root,require_dtw=True).dtw_path,root/'dtw/s5_dtw_path.npz')

    def test_mapping_cannot_escape_selected_root(self):
        root=self.root/'목록';root.mkdir()
        self.result(self.root/'outside','Other(R)')
        (root/'pitcher_runs.json').write_text(json.dumps([dict(pitcher='Other(R)',output='../outside')]),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'하위 경로'):source.resolve_analysis_input(root,'Other(R)')

    def test_resolver_does_not_write_files(self):
        root=self.result(self.root/'읽기 전용')
        before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
        source.resolve_analysis_input(root)
        self.assertEqual(before,{str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()})


if __name__=='__main__':unittest.main(verbosity=2)
