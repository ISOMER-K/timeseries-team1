"""분석 조건·표본 선택·표시 문구를 검사합니다. 전처리나 그림 생성은 하지 않습니다."""
from pathlib import Path
import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import analysis_input as source


class AnalysisSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.config=source.load_analysis_settings()

    def save(self,settings):
        path=self.root/'분석 설정.json'
        path.write_text(json.dumps(settings,ensure_ascii=False),encoding='utf-8')
        return path

    def row(self,identifier,season=2024,pitch='SI',valid=True):
        return dict(video_id=identifier,season=str(season),pitch=pitch,analysis_set='SI_2024',
            fail='' if valid else 'no_leg_lift',step3_target='true',ok_onset_pkh='true',
            ok_pkh_fs='true',ok_fs_br='true',onset_idx='0',pkh_idx='1',fs_idx='2',br_idx='3',dtw_ok='true')

    def custom(self):
        settings=copy.deepcopy(self.config)
        settings.update(analysis_set='SI_2024',pitch_types=['SI'],seasons=[2024],single_pitch_id=None)
        settings['examples']['per_season']=1;settings['dtw']['per_season']=2
        return source.load_analysis_settings(self.save(settings))

    def test_default_reproduces_existing_parameters(self):
        self.assertEqual(self.config['analysis_set'],'main_FF_2022_23')
        self.assertEqual(self.config['seasons'],[2022,2023])
        self.assertEqual(self.config['examples']['per_season'],2)
        self.assertEqual(self.config['dtw']['per_season'],15)
        self.assertEqual(self.config['seed'],20261017)

    def test_set_pitch_season_conditions_intersect(self):
        settings=self.custom()
        rows=[self.row('yes'),self.row('wrong-season',2023),self.row('wrong-pitch',pitch='FF'),dict(self.row('wrong-set'),analysis_set='other')]
        self.assertEqual([r['video_id'] for r in source.filter_analysis_rows(rows,settings)],['yes'])

    def test_null_season_and_pitch_use_actual_rows(self):
        settings=self.custom();settings.update(seasons=None,pitch_types=None)
        rows=[self.row('b',2024),self.row('a',2023,pitch='FF')]
        self.assertEqual(source.configured_seasons(source.filter_analysis_rows(rows,settings),settings),['2023','2024'])

    def test_explicit_single_id_cannot_silently_change(self):
        settings=self.custom();settings['single_pitch_id']='not-present'
        with self.assertRaisesRegex(ValueError,'single_pitch_id'):source.select_single_pitch([self.row('a')],{'a'},settings)

    def test_null_single_id_uses_first_valid_id_without_angle_inspection(self):
        settings=self.custom()
        rows=[self.row('z'),self.row('a',valid=False),self.row('b')]
        self.assertEqual(source.select_single_pitch(rows,{'a','b','z'},settings)['video_id'],'b')

    def test_examples_exclude_auto_single_and_date(self):
        settings=self.custom()
        rows=[self.row('a'),self.row('b'),self.row('c')]
        meta={'a':{'date':'2024-01-01'},'b':{'date':'2024-01-01'},'c':{'date':'2024-01-02'}}
        self.assertEqual([r['video_id'] for r in source.select_example_pitches(rows,meta,set(meta),settings)],['c'])

    def test_date_condition_is_configurable(self):
        settings=self.custom();settings['examples'].update(exclude_single_pitch=False,distinct_dates=False,per_season=2)
        rows=[self.row('a'),self.row('b')];meta={v:{'date':'same-day'} for v in ['a','b']}
        self.assertEqual(len(source.select_example_pitches(rows,meta,set(meta),settings)),2)
        settings['examples']['distinct_dates']=True
        with contextlib.redirect_stderr(io.StringIO()) as log:
            with self.assertRaises(SystemExit) as caught:source.select_example_pitches(rows,meta,set(meta),settings)
        self.assertEqual(caught.exception.code,4);self.assertIn('현재 1개',log.getvalue())

    def test_requested_season_shortage_stops(self):
        settings=self.custom();settings['seasons']=[2024,2025]
        with contextlib.redirect_stderr(io.StringIO()) as log:
            with self.assertRaises(SystemExit):source.select_dtw_pitches([self.row('a'),self.row('b')],settings)
        self.assertIn('2025',log.getvalue())

    def test_seeded_dtw_selection_repeatable_and_quality_preserved(self):
        settings=self.custom()
        rows=[self.row(str(i)) for i in range(10)]+[dict(self.row('bad'),dtw_ok='false')]
        a,selected=source.select_dtw_pitches(rows,settings)
        self.assertEqual(len(a),10);self.assertEqual(len(selected),2)
        self.assertEqual(selected,source.select_dtw_pitches(rows,settings)[1])
        self.assertNotIn('bad',[r['video_id'] for r in selected])

    def test_dtw_shortage_is_not_replaced_with_smaller_sample(self):
        settings=self.custom()
        with contextlib.redirect_stderr(io.StringIO()) as log:
            with self.assertRaises(SystemExit):source.select_dtw_pitches([self.row('a')],settings)
        self.assertIn('현재 1개',log.getvalue());self.assertIn('2개',log.getvalue())

    def test_labels_come_from_rows_and_selected_pitcher(self):
        label=source.cohort_label(SimpleNamespace(pitcher='Other, Pitcher(R)'),[self.row('a')])
        self.assertEqual(label,'Other, Pitcher(R) | 2024 | SI')
        self.assertNotIn('Cole',label)

    def test_invalid_settings_rejected(self):
        invalid=[]
        for key,value in [('seasons',[]),('seasons',['2024']),('seasons',[True]),('seasons',[2024,2024]),
                          ('pitch_types',['si']),('pitch_types',[]),('pitch_types',['SI','SI']),
                          ('seed',True),('seed',-1),('single_pitch_id',''),('pitcher',' '),('analysis_set','excluded')]:
            cfg=copy.deepcopy(self.config);cfg[key]=value;invalid.append(cfg)
        for group,key,value in [('examples','per_season',0),('examples','distinct_dates','true'),('dtw','per_season',1.5)]:
            cfg=copy.deepcopy(self.config);cfg[group][key]=value;invalid.append(cfg)
        for cfg in invalid:
            with self.subTest(settings=cfg):
                with self.assertRaises(ValueError):source.load_analysis_settings(self.save(cfg))
        cfg=copy.deepcopy(self.config);cfg['unknown']=1
        with self.assertRaises(ValueError):source.load_analysis_settings(self.save(cfg))

    def test_cli_pitcher_overrides_config_pitcher(self):
        settings=self.custom();settings['pitcher']='Configured(R)'
        path=self.save(settings)
        with patch.object(sys,'argv',['analysis','--config',str(path),'--pitcher','Selected(R)','--output-dir',str(self.root/'out')]), \
             patch.object(source,'resolve_analysis_input',return_value='resolved') as resolve:
            args,inputs=source.parse_analysis_inputs('테스트')
        self.assertEqual(inputs,'resolved');self.assertEqual(args.settings['pitcher'],'Configured(R)')
        self.assertEqual(resolve.call_args.args[1],'Selected(R)')

    def test_duplicate_ids_and_missing_columns_rejected(self):
        settings=self.custom();row=self.row('a')
        for rows in [[row,row],[{'video_id':'missing'}]]:
            with self.assertRaises(ValueError):source.filter_analysis_rows(rows,settings)


if __name__=='__main__':unittest.main(verbosity=2)
