"""개수와 중단 안내만 테스트합니다. 투구 동작 분석은 실행하지 않습니다."""
from pathlib import Path
import contextlib
import importlib.util
import io
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import input_data
import selection
import run_pipeline as pipeline
import pose_io

CODE=Path(input_data.__file__).parent


class SampleNoticeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def test_sufficient_counts_do_nothing(self):
        with contextlib.redirect_stderr(io.StringIO()) as log:
            input_data.require_sample_counts('검토표',[('그룹',20,20,'개'),('그룹2',30,20,'개')])
        self.assertEqual(log.getvalue(),'')

    def test_all_shortages_reported_and_exit_code_four(self):
        with contextlib.redirect_stderr(io.StringIO()) as log:
            with self.assertRaises(SystemExit) as caught:
                input_data.require_sample_counts('수작업 검토표 구성',[('표시 있음',3,20,'개'),('표시 없음',19,20,'개')])
        self.assertEqual(caught.exception.code,4)
        self.assertIn('수작업 검토표 구성',log.getvalue())
        self.assertIn('현재 3개',log.getvalue());self.assertIn('현재 19개',log.getvalue())
        self.assertIn('필요 수량 20개',log.getvalue())

    def selection_input(self,n,flagged,exclude=False):
        ids=[f'v{i}' for i in range(n)]
        meta=pd.DataFrame(dict(video_id=ids,play_id=ids,date=['2023-01-01']*n,season=[2023]*n,
            pitch=['FF']*n,fps=[60]*n,status=['success']*n,pose_quality_status=['unknown']*n,
            error=['']*n,segment_start_frame=[0]*n,competitor_segment_quality_score=[0.]*n,
            keypoint_file=[f'{i}.npz' for i in range(n)],video_link=['']*n))
        work=meta[['video_id','date','season','pitch','fps','status']].copy()
        for col,value in dict(triage='reference(success)',both_ankles_low=0.,box_bottom_cut=0.,
                              box_h=50. if exclude else 400.,n_game=40,box_cy_dev=0.,logh_dev=0.,total_ms=1000.).items():
            work[col]=value
        work['suspect_flags']=['scene_cut_inside']*flagged+['']*(n-flagged)
        events=pd.DataFrame(dict(video_id=ids,fail_reason=['']*n))
        return meta,work,events

    def test_review_shortage_stops_before_csv_or_sampling(self):
        meta,work,events=self.selection_input(25,5)
        with patch.object(selection,'read_manifest',return_value=meta), \
             patch.object(selection.pd,'read_csv',side_effect=[work,events]), \
             patch.object(pd.DataFrame,'sample') as sample, \
             patch.object(pd.DataFrame,'to_csv') as save,contextlib.redirect_stderr(io.StringIO()) as log:
            with self.assertRaises(SystemExit) as caught:
                selection.select_samples('raw','work','events',self.root)
        self.assertEqual(caught.exception.code,4)
        sample.assert_not_called();save.assert_not_called()
        self.assertIn('현재 5개',log.getvalue())
        self.assertIn('수작업 검토표 구성',log.getvalue())

    def test_zero_kept_stops_with_correct_stage(self):
        meta,work,events=self.selection_input(2,0,exclude=True)
        with patch.object(selection,'read_manifest',return_value=meta), \
             patch.object(selection.pd,'read_csv',side_effect=[work,events]), \
             patch.object(pd.DataFrame,'to_csv') as save,contextlib.redirect_stderr(io.StringIO()) as log:
            with self.assertRaises(SystemExit):selection.select_samples('raw','work','events',self.root)
        save.assert_not_called()
        self.assertIn('단계: 표본 선별',log.getvalue());self.assertIn('현재 0개',log.getvalue())

    def test_no_normalization_targets_stops_before_coordinate_load(self):
        (self.root/'tables').mkdir()
        for name in ['s3_events.csv','s1_selection.csv']:(self.root/'tables'/name).write_text('video_id\n',encoding='utf-8')
        ev=pd.DataFrame(dict(video_id=['v'],step3_target=[False]))
        sel=pd.DataFrame(dict(video_id=['v'],date=['2023-01-01'],box_cx=[300],box_h=[400]))
        with patch.object(sys,'argv',['s4_normalize.py',str(self.root)]), \
             patch('pandas.read_csv',side_effect=[ev,sel]),patch('numpy.load') as load, \
             contextlib.redirect_stderr(io.StringIO()) as log:
            with self.assertRaises(SystemExit) as caught:runpy.run_path(str(CODE/'s4_normalize.py'),run_name='__main__')
        self.assertEqual(caught.exception.code,4);load.assert_not_called()
        self.assertIn('좌표 정규화',log.getvalue());self.assertIn('현재 0개',log.getvalue())

    def test_no_dtw_candidate_stops_before_alignment(self):
        ev=pd.DataFrame(dict(video_id=['v'],step3_target=[True],use_phase_norm=[False],ok_fs=[False],fs_idx=[0.]))
        with patch.object(sys,'argv',['s5_dtw.py','pose','events',str(self.root/'dtw')]), \
             patch('pandas.read_csv',return_value=ev),patch.object(pose_io,'load_pose',return_value={}), \
             patch('concurrent.futures.ProcessPoolExecutor') as pool,contextlib.redirect_stderr(io.StringIO()) as log:
            with self.assertRaises(SystemExit) as caught:runpy.run_path(str(CODE/'s5_dtw.py'),run_name='__main__')
        self.assertEqual(caught.exception.code,4);pool.assert_not_called()
        self.assertIn('DTW 기준 투구 선택',log.getvalue());self.assertIn('현재 0개',log.getvalue())

    def test_empty_evaluation_guard_exists_before_method_selection(self):
        # 실제 정규화 계산 없이, 통계 수량 검사 문장만 빈 결과에 적용합니다.
        import ast
        tree=ast.parse((CODE/'s4_normalize.py').read_text(encoding='utf-8'))
        guards=[n for n in tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
                and isinstance(n.value.func,ast.Name) and n.value.func.id=='require_sample_counts'
                and n.value.args[0].value=='정규화 평가']
        self.assertEqual(len(guards),1)
        statement=ast.fix_missing_locations(ast.Module(body=guards,type_ignores=[]))
        with contextlib.redirect_stderr(io.StringIO()) as log:
            with self.assertRaises(SystemExit):exec(compile(statement,'guard','exec'),{'require_sample_counts':input_data.require_sample_counts,'rows':[]})
        self.assertIn('정규화 평가',log.getvalue());self.assertIn('현재 0행',log.getvalue())

    def test_runner_reports_pitcher_and_stops_without_next_pitcher(self):
        import subprocess
        runs=[pipeline.PitcherRun('Alpha(R)',self.root/'a.csv',self.root/'a'),
              pipeline.PitcherRun('Beta(R)',self.root/'b.csv',self.root/'b')]
        with patch.object(pipeline,'validate_paths',return_value=(self.root/'raw',self.root/'out')), \
             patch.object(pipeline,'build_pitcher_runs',return_value=runs), \
             patch.object(pipeline,'check_dependencies'),patch('input_data.read_manifest'), \
             patch.object(pipeline,'prepare_pitcher_inputs'), \
             patch.object(pipeline,'execute_plan',side_effect=subprocess.CalledProcessError(4,'stage')) as execute, \
             contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()) as log:
            self.assertEqual(pipeline.main(['raw','out']),4)
        self.assertEqual(execute.call_count,1)
        self.assertIn('Alpha(R)',log.getvalue());self.assertIn('표본 부족',log.getvalue())


if __name__=='__main__':unittest.main(verbosity=2)
