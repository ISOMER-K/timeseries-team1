"""저장된 DTW 축 길이·결과 보호·실행 계획을 검사합니다."""
from pathlib import Path
from types import SimpleNamespace
import contextlib
import io
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import analysis_input as source
import run_analysis as runner


class AnalysisExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.args=SimpleNamespace(output_dir=self.root/'out',settings={'seed':1})
        self.inputs=SimpleNamespace(data_dir=self.root/'data',pitcher='Test(R)')

    def dtw(self,nref=11,**updates):
        values=dict(video_id=np.array(['a','b']),path=np.tile(np.arange(nref),(2,1)),
                    ref_id=np.array('a'),event_names=np.array(['onset','pkh','fs','br']),
                    ref_events=np.array([0,2,nref-3,nref-1]))
        values.update(updates);path=self.root/'path.npz';np.savez(path,**values)
        return path

    def test_reference_lengths_are_not_fixed_to_77(self):
        for length in [11,23,77,103]:
            paths,ref,events,nref=source.load_saved_dtw(self.dtw(length))
            self.assertEqual(nref,length);self.assertEqual(ref,'a')
            self.assertEqual(len(paths['b']),length);self.assertEqual(events['br'],length-1)

    def test_invalid_path_and_events_rejected(self):
        for updates in [dict(video_id=np.array(['a','a'])),dict(path=np.tile(np.arange(11)[::-1],(2,1))),
                        dict(path=np.full((2,11),-1)),dict(path=np.zeros((2,11),float)),
                        dict(ref_events=np.array([0,2,3,20])),dict(ref_id=np.array('absent'))]:
            with self.subTest(updates=updates):
                with self.assertRaises(ValueError):source.load_saved_dtw(self.dtw(**updates))

    def test_output_requires_dedicated_directory(self):
        self.args.output_dir.mkdir();(self.args.output_dir/'original.txt').write_text('보존',encoding='utf-8')
        with patch.object(source,'output_identity',return_value={'settings':1}):
            with self.assertRaises(ValueError):source.prepare_analysis_output(self.args,self.inputs,['single'])
        self.assertEqual((self.args.output_dir/'original.txt').read_text(encoding='utf-8'),'보존')

    def test_same_conditions_can_add_different_analysis(self):
        with patch.object(source,'output_identity',return_value={'settings':1}):
            output=source.prepare_analysis_output(self.args,self.inputs,['single'])
            source.prepare_analysis_output(self.args,self.inputs,['quality'])
        self.assertTrue((output/'figures').is_dir());self.assertTrue((output/'tables').is_dir())

    def test_existing_results_are_not_overwritten(self):
        with patch.object(source,'output_identity',return_value={'settings':1}):
            output=source.prepare_analysis_output(self.args,self.inputs,['single'])
        target=output/'figures/single_pitch_2d_angles.png';target.write_bytes(b'original')
        with self.assertRaises(ValueError):source.check_output_paths(output,['single'])
        self.assertEqual(target.read_bytes(),b'original')

    def test_different_conditions_rejected_in_existing_folder(self):
        with patch.object(source,'output_identity',return_value={'settings':1}):
            source.prepare_analysis_output(self.args,self.inputs,['single'])
        with patch.object(source,'output_identity',return_value={'settings':2}):
            with self.assertRaises(ValueError):source.prepare_analysis_output(self.args,self.inputs,['quality'])

    def test_input_directory_is_protected(self):
        self.args.output_dir=self.inputs.data_dir
        with self.assertRaises(ValueError):source.prepare_analysis_output(self.args,self.inputs,['single'])

    def test_only_new_png_can_be_saved(self):
        figure=SimpleNamespace(savefig=lambda *a,**k:None)
        with self.assertRaises(ValueError):source.save_png(figure,self.root/'file.svg')
        target=self.root/'file.png';target.write_bytes(b'original')
        with self.assertRaises(FileExistsError):source.save_png(figure,target)

    def test_csv_export_never_overwrites(self):
        (self.root/'tables').mkdir()
        source.write_analysis_csv(self.root,'check.csv',[{'id':'a'}])
        with self.assertRaises(FileExistsError):source.write_analysis_csv(self.root,'check.csv',[{'id':'b'}])

    def test_runner_dry_run_creates_nothing(self):
        args=SimpleNamespace(analysis='all',output_dir=self.root/'new',settings={'analysis_set':'test'},dry_run=True)
        with patch.object(runner,'parse_analysis_inputs',return_value=(args,self.inputs)), \
             patch.object(runner,'prepare_analysis_output') as prepare,contextlib.redirect_stdout(io.StringIO()):
            runner.main()
        prepare.assert_not_called();self.assertFalse(args.output_dir.exists())


if __name__=='__main__':unittest.main(verbosity=2)
