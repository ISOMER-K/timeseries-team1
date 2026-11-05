"""실제 전처리 대신 호출 계획·실패 중단·원본 보호를 점검합니다."""
from pathlib import Path
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_pipeline as pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / '원시 자료 공백'
        self.raw.mkdir()
        (self.raw/'clip_manifest.csv').write_text('video_id\n', encoding='utf-8')
        self.output = self.root/'새 결과 공백'
        self.code = self.root/'code'
        self.code.mkdir()
        for name in ['selection.py','preliminary_events.py','s2_clean.py','s3_events.py',
                     's4_normalize.py','pose_io.py','s5_dtw.py']:
            (self.code/name).write_text('# 실행하지 않는 테스트용 파일\n',encoding='utf-8')
        self.plan = pipeline.build_plan(self.raw,self.output,self.code)

    def test_original_order_and_arguments(self):
        work = self.output/'tables/work'
        expected = [
            ['selection.py','triage',self.raw,work/'triage.csv'],
            ['preliminary_events.py',self.raw,work/'triage.csv',work/'events_v0.csv'],
            ['selection.py','metrics',self.raw,work/'s1_metrics.csv'],
            ['selection.py','build',work/'s1_metrics.csv',work/'triage.csv',work/'events_v0.csv',work/'s1_work.csv'],
            ['selection.py','select',self.raw,work/'s1_work.csv',work/'events_v0.csv',self.output],
            ['s2_clean.py',self.raw,self.output/'tables/s1_selection.csv',self.output,'30'],
            ['s3_events.py',self.output/'clean',self.output/'tables/s2_summary.csv',self.output],
            ['s4_normalize.py',self.output],
            ['pose_io.py','pack',self.output,self.output/'pose_30fps.npz'],
            ['s5_dtw.py',self.output/'pose_30fps.npz',self.output/'tables/s3_events.csv',self.output/'dtw'],
        ]
        self.assertEqual(len(self.plan),10)
        for step, args in zip(self.plan,expected):
            self.assertEqual(step.command[:2],(sys.executable,'-B'))
            self.assertEqual(step.command[2:],tuple(map(str,[self.code/args[0],*args[1:]])))
        self.assertFalse(self.output.exists())

    def test_paths_allow_explicit_csv_and_empty_output(self):
        raw,out = pipeline.validate_paths(self.raw/'clip_manifest.csv',self.output,self.code)
        self.assertEqual(raw,self.raw/'clip_manifest.csv')
        self.assertEqual(out,self.output)
        self.output.mkdir()
        pipeline.validate_paths(self.raw,self.output,self.code)

    def test_input_and_existing_results_are_protected(self):
        for out in [self.raw,self.root,self.code]:
            with self.assertRaises(ValueError): pipeline.validate_paths(self.raw,out,self.code)
        self.output.mkdir()
        result = self.output/'keep.txt'
        result.write_text('그대로 보존',encoding='utf-8')
        with self.assertRaises(ValueError): pipeline.validate_paths(self.raw,self.output,self.code)
        self.assertEqual(result.read_text(encoding='utf-8'),'그대로 보존')

    def test_missing_ambiguous_inputs_and_missing_scripts_rejected(self):
        with self.assertRaises(ValueError): pipeline.validate_paths(self.root/'없음',self.output,self.code)
        (self.raw/'manifest.csv').write_text('',encoding='utf-8')
        with self.assertRaises(ValueError): pipeline.validate_paths(self.raw,self.output,self.code)
        (self.code/'s3_events.py').unlink()
        with self.assertRaises(ValueError): pipeline.validate_paths(self.raw/'manifest.csv',self.output,self.code)

    def test_dry_run_never_calls_processing_or_creates_directories(self):
        with patch.object(pipeline,'validate_paths',return_value=(self.raw,self.output)), \
             patch.object(pipeline,'build_pitcher_runs',return_value=[pipeline.PitcherRun('테스트(R)',self.raw,self.output)]), \
             patch.object(pipeline,'build_plan',return_value=self.plan), \
             patch.object(pipeline,'check_dependencies') as deps, \
             patch.object(pipeline,'execute_plan') as execute, contextlib.redirect_stdout(io.StringIO()):
            result = pipeline.main([str(self.raw),str(self.output),'--dry-run'])
        self.assertEqual(result,0)
        deps.assert_not_called(); execute.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_execute_preserves_argument_boundaries_and_order(self):
        with patch.object(pipeline.subprocess,'run') as run, contextlib.redirect_stdout(io.StringIO()):
            pipeline.execute_plan(self.plan,self.output)
        self.assertEqual(run.call_count,10)
        for call,step in zip(run.call_args_list,self.plan):
            self.assertEqual(call.args,(step.command,))
            self.assertEqual(call.kwargs,{'check':True,'shell':False})
        self.assertTrue((self.output/'tables/work').is_dir())

    def test_failure_stops_later_steps(self):
        with patch.object(pipeline.subprocess,'run',side_effect=[None,subprocess.CalledProcessError(3,'test')]) as run, \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError): pipeline.execute_plan(self.plan,self.output)
        self.assertEqual(run.call_count,2)

    def test_main_reports_failure_exit_code(self):
        with patch.object(pipeline,'validate_paths',return_value=(self.raw,self.output)), \
             patch.object(pipeline,'build_pitcher_runs',return_value=[pipeline.PitcherRun('테스트(R)',self.raw,self.output)]), \
             patch.object(pipeline,'build_plan',return_value=self.plan), \
             patch.object(pipeline,'check_dependencies'), \
             patch('input_data.read_manifest'), \
             patch.object(pipeline,'execute_plan',side_effect=subprocess.CalledProcessError(7,'test')), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(pipeline.main([str(self.raw),str(self.output)]),7)


if __name__ == '__main__':
    unittest.main(verbosity=2)
