"""분석 세트 설정의 기본 호환성·조건 변경·설정 기록을 검증합니다."""
from pathlib import Path
import contextlib
import copy
import io
import itertools
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_pipeline as pipeline
import selection


class AnalysisConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = pipeline.load_analysis_config()

    def save(self, config):
        path = self.root/'분석 설정.json'
        path.write_text(json.dumps(config,ensure_ascii=False),encoding='utf-8')
        return path

    def test_default_matches_original_including_fps_boundary(self):
        rows = list(itertools.product([True,False],['FF','SI','SL'],[2016,2017,2022,2023,2024],[30.,45.,45.01,60.,np.nan]))
        s = pd.DataFrame(rows,columns=['keep','pitch','season','fps'])
        high = s.fps > 45
        old = np.select([s.keep & s.pitch.eq('FF') & s.season.isin([2022,2023]) & high,
                         s.keep & s.season.isin([2016,2017]) & ~high,s.keep & high,s.keep],
                        ['main_FF_2022_23','compare_2016_17_30fps','extension_60fps','other'],'excluded')
        np.testing.assert_array_equal(selection.assign_analysis_sets(s,self.config).to_numpy(),old)

    def test_custom_pitch_season_priority_and_quality_status(self):
        config = copy.deepcopy(self.config)
        config['analysis_sets'] = [
            dict(name='SI_2024',pitch_types=['SI'],seasons=[2024],fps_group='any'),
            dict(name='all_2024',pitch_types=None,seasons=[2024],fps_group='any')]
        config = pipeline.load_analysis_config(self.save(config))
        s = pd.DataFrame(dict(keep=[True,True,False,True],pitch=['SI','FF','SI','SI'],season=[2024,2024,2024,2023],fps=[30,60,60,60]))
        before = s.copy(deep=True)
        self.assertEqual(selection.assign_analysis_sets(s,config).tolist(),['SI_2024','all_2024','excluded','other'])
        pd.testing.assert_frame_equal(s,before)

    def test_multiple_pitch_types_seasons_and_low_fps(self):
        config = copy.deepcopy(self.config)
        config['analysis_sets'] = [dict(name='multiple',pitch_types=['FF','SI'],seasons=[2023,2024],fps_group='low')]
        config = pipeline.load_analysis_config(self.save(config))
        s = pd.DataFrame(dict(keep=[True]*4,pitch=['FF','SI','SL','FF'],season=[2023,2024,2024,2024],fps=[30,45,30,60]))
        self.assertEqual(selection.assign_analysis_sets(s,config).tolist(),['multiple','multiple','other','other'])

    def test_invalid_settings_rejected(self):
        invalid = []
        for key,value in [('name','other'),('name',' main '),('pitch_types',[]),('pitch_types',['ff']),
                          ('pitch_types',['FF','FF']),('seasons',[]),('seasons',['2024']),
                          ('seasons',[True]),('seasons',[2024,2024]),('fps_group','60')]:
            cfg = copy.deepcopy(self.config); cfg['analysis_sets'][0][key] = value; invalid.append(cfg)
        for value in [[],{},True,None]:
            cfg=copy.deepcopy(self.config);cfg['analysis_sets']=value;invalid.append(cfg)
        cfg=copy.deepcopy(self.config);cfg['analysis_sets'][1]['name']=cfg['analysis_sets'][0]['name'];invalid.append(cfg)
        cfg=copy.deepcopy(self.config);cfg['analysis_sets'][0]['season']=[2024];invalid.append(cfg)
        cfg=copy.deepcopy(self.config);cfg['version']=True;invalid.append(cfg)
        for cfg in invalid:
            with self.subTest(config=cfg):
                with self.assertRaises(ValueError):pipeline.load_analysis_config(self.save(cfg))
        path=self.root/'bad.json';path.write_text('{',encoding='utf-8')
        with self.assertRaises(ValueError):pipeline.load_analysis_config(path)
        with self.assertRaises(ValueError):pipeline.load_analysis_config(self.root/'missing.json')

    def test_plan_passes_config_only_to_selection(self):
        path = self.root/'설정 기록.json'
        plan = pipeline.build_plan(self.root/'raw',self.root/'out',config_path=path)
        self.assertEqual(plan[4].command[-2:],('--config',str(path)))
        self.assertEqual(sum('--config' in s.command for s in plan),1)

    def test_execution_records_settings_before_processing(self):
        output = self.root/'out'
        with patch.object(pipeline.subprocess,'run') as run,contextlib.redirect_stdout(io.StringIO()):
            pipeline.execute_plan(pipeline.build_plan('raw',output,config_path=output/'tables/analysis_config_used.json'),output,analysis_config=self.config)
        self.assertEqual(run.call_count,10)
        self.assertEqual(json.loads((output/'tables/analysis_config_used.json').read_text(encoding='utf-8')),self.config)

    def test_dry_run_validates_custom_config_without_snapshot(self):
        config = copy.deepcopy(self.config)
        config['analysis_sets'][0] = dict(name='SI_2024',pitch_types=['SI'],seasons=[2024],fps_group='any')
        path = self.save(config); output = self.root/'out'
        with patch.object(pipeline,'validate_paths',return_value=(self.root/'raw',output)), \
             patch.object(pipeline,'build_pitcher_runs',return_value=[pipeline.PitcherRun('테스트(R)',self.root/'raw',output)]), \
             patch.object(pipeline,'execute_plan') as execute,contextlib.redirect_stdout(io.StringIO()) as text:
            self.assertEqual(pipeline.main(['raw',str(output),'--config',str(path),'--dry-run']),0)
        execute.assert_not_called()
        self.assertIn('SI_2024',text.getvalue())
        self.assertFalse(output.exists())


if __name__=='__main__':unittest.main(verbosity=2)
