"""여러 투수의 실행 입력·작업 폴더·DTW 기준 입력을 분리하는지 확인합니다."""
from pathlib import Path
import contextlib
import io
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_pipeline as pipeline
from input_data import read_manifest,pose_path


class PitcherRunTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.raw=self.root/'원시 자료';self.raw.mkdir()
        self.output=self.root/'새 결과'
        self.metadata=pd.DataFrame(dict(video_id=['a1','b1','a2','b2'],
            pitcher=['Alpha(R)','Beta(R)','Alpha(R)','Beta(R)'],
            date=['2023-05-01']*4,pitch=['FF']*4,fps=[60]*4,status=['success']*4,
            keypoint_file=['keypoints/a1.npz','keypoints/b1.npz','keypoints/a2.npz',None],
            extra_quality=[0.91,0.82,0.93,0.84]))
        self.metadata.to_csv(self.raw/'clip_manifest.csv',index=False)

    def test_single_pitcher_keeps_original_paths_and_plan(self):
        one=self.metadata[self.metadata.pitcher.eq('Alpha(R)')].copy()
        runs=pipeline.build_pitcher_runs(self.raw,self.output,metadata=one)
        self.assertEqual(len(runs),1)
        self.assertEqual((runs[0].raw,runs[0].output),(self.raw,self.output))
        self.assertIsNone(runs[0].manifest)
        self.assertEqual(pipeline.build_plan(runs[0].raw,runs[0].output),pipeline.build_plan(self.raw,self.output))
        pipeline.prepare_pitcher_inputs(runs,self.output)
        self.assertFalse(self.output.exists())

    def test_same_date_season_and_set_still_have_disjoint_inputs(self):
        runs=pipeline.build_pitcher_runs(self.raw,self.output)
        self.assertEqual([r.pitcher for r in runs],['Alpha(R)','Beta(R)'])
        self.assertNotEqual(runs[0].output,runs[1].output)
        for run in runs:
            self.assertEqual(run.manifest.pitcher.unique().tolist(),[run.pitcher])
            self.assertEqual(len(run.manifest),2)
            self.assertTrue((run.manifest.season==2023).all())
        self.assertFalse(self.output.exists())

    def test_absolute_pose_paths_extra_fields_and_missing_npz_preserved(self):
        before=self.metadata.copy(deep=True)
        runs=pipeline.build_pitcher_runs(self.raw,self.output,metadata=self.metadata)
        pd.testing.assert_frame_equal(before,self.metadata)
        for run in runs:
            expected=self.metadata[self.metadata.pitcher.eq(run.pitcher)]
            self.assertEqual(run.manifest.extra_quality.tolist(),expected.extra_quality.tolist())
            for old,new in zip(expected.keypoint_file,run.manifest.keypoint_file):
                if pd.isna(old):self.assertTrue(pd.isna(new))
                else:self.assertEqual(new,str(pose_path(self.raw,old)))

    def test_write_and_reread_each_manifest_links_original_files(self):
        runs=pipeline.build_pitcher_runs(self.raw/'clip_manifest.csv',self.output)
        original=(self.raw/'clip_manifest.csv').read_bytes()
        pipeline.prepare_pitcher_inputs(runs,self.output)
        mapping=json.loads((self.output/'pitcher_runs.json').read_text(encoding='utf-8'))
        self.assertEqual(len(mapping),2)
        for run in runs:
            restored=read_manifest(run.raw,check_files=False)
            self.assertEqual(restored.pitcher.unique().tolist(),[run.pitcher])
            self.assertEqual(restored.video_id.tolist(),run.manifest.video_id.tolist())
            self.assertEqual(restored.extra_quality.tolist(),run.manifest.extra_quality.tolist())
            for path in restored.keypoint_file.dropna():self.assertTrue(Path(path).is_absolute())
        self.assertEqual(original,(self.raw/'clip_manifest.csv').read_bytes())

    def test_all_stages_including_normalization_and_dtw_use_own_directory(self):
        runs=pipeline.build_pitcher_runs(self.raw,self.output)
        for run in runs:
            plan=pipeline.build_plan(run.raw,run.output,config_path=run.output/'analysis_config_used.json')
            self.assertEqual(plan[0].command[4],str(run.raw))
            self.assertEqual(plan[5].command[3],str(run.raw))
            self.assertEqual(plan[7].command[3],str(run.output))
            self.assertEqual(plan[9].command[3],str(run.output/'pose_30fps.npz'))
            self.assertEqual(plan[9].command[-1],str(run.output/'dtw'))
            other=next(r for r in runs if r is not run)
            for step in plan:
                self.assertFalse(any(str(other.output) in arg for arg in step.command))

    def test_other_pitcher_data_never_changes_first_pitcher_input(self):
        before=pipeline.build_pitcher_runs(self.raw,self.output,metadata=self.metadata)
        modified=self.metadata.copy()
        modified.loc[modified.pitcher.eq('Beta(R)'),'extra_quality']=999.
        after=pipeline.build_pitcher_runs(self.raw,self.output,metadata=modified)
        pd.testing.assert_frame_equal(before[0].manifest,after[0].manifest)
        self.assertEqual(before[0].output,after[0].output)

    def test_dry_run_reads_metadata_but_creates_nothing(self):
        with patch.object(pipeline,'validate_paths',return_value=(self.raw,self.output)), \
             patch.object(pipeline,'execute_plan') as execute, \
             patch.object(pipeline,'prepare_pitcher_inputs') as prepare,contextlib.redirect_stdout(io.StringIO()) as text:
            self.assertEqual(pipeline.main([str(self.raw),str(self.output),'--dry-run']),0)
        execute.assert_not_called();prepare.assert_not_called()
        self.assertIn('투수 2명',text.getvalue())
        self.assertFalse(self.output.exists())

    def test_empty_or_unidentified_metadata_rejected(self):
        for frame in [self.metadata.iloc[:0],self.metadata.drop(columns='pitcher'),self.metadata.assign(pitcher='')]:
            with self.assertRaises(ValueError):pipeline.build_pitcher_runs(self.raw,self.output,metadata=frame)

    def test_main_executes_each_pitcher_with_own_manifest_and_settings(self):
        real_read=read_manifest
        checked=[]
        def read(source,**kwargs):
            if kwargs.get('profile')=='triage':return self.metadata.copy()
            return real_read(source,**kwargs)
        def execute(plan,output,analysis_config=None):
            manifest=pd.read_csv(plan[0].command[4])
            checked.append(manifest.pitcher.unique().tolist())
            self.assertEqual(len(manifest.pitcher.unique()),1)
            self.assertEqual(plan[9].command[3],str(output/'pose_30fps.npz'))
            self.assertIsNotNone(analysis_config)
        with patch.object(pipeline,'validate_paths',return_value=(self.raw,self.output)), \
             patch.object(pipeline,'check_dependencies'),patch('input_data.read_manifest',side_effect=read), \
             patch.object(pipeline,'execute_plan',side_effect=execute),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pipeline.main([str(self.raw),str(self.output)]),0)
        self.assertEqual(checked,[['Alpha(R)'],['Beta(R)']])


if __name__=='__main__':unittest.main(verbosity=2)
