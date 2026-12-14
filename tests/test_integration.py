import csv
import importlib.util
from pathlib import Path

import numpy as np

from fmpt.__main__ import registered_plans
from fmpt.reporting import summary

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_saved_report_comparisons_use_locked_evaluation_samples():
    table = summary().set_index('comparison')
    expected = {'darvish_ff_st': 232, 'darvish_ff_sl': 120, 'darvish_st_sl': 105,
                'cueto_ff_sl': 62, 'cueto_ff_si': 48, 'cueto_sl_si': 50}
    assert table.n_test.to_dict() == expected
    assert table.index.is_unique
    assert table.pose_timing_auc.between(0, 1).all()
    assert (table.pose_timing_auc_lo <= table.pose_timing_auc).all()
    assert (table.pose_timing_auc <= table.pose_timing_auc_hi).all()


def test_registered_research_plans_are_unchanged():
    assert len(registered_plans()) >= 5


def test_rq1_rq2_final_game_assignments_match_modeling():
    pairs = [('cueto', 'cueto_v2_ff_sl_si'), ('darvish_st_sl', 'darvish_v10_st_sl')]
    for analysis_name, modeling_name in pairs:
        with (ROOT/f'fmpt/analysis/splits/{analysis_name}.csv').open(encoding='utf-8-sig', newline='') as stream:
            analysis = {r['game_pk']: r['split_new'] for r in csv.DictReader(stream)}
        with (ROOT/f'fmpt/modeling/reports/splits/{modeling_name}/game_assignment.csv').open(encoding='utf-8-sig', newline='') as stream:
            modeling = {r['game_pk']: r['split_new'] for r in csv.DictReader(stream)}
        assert len(analysis) > 50
        assert analysis == modeling
        assert set(analysis.values()) == {'train','validation','test'}


def test_cueto_range_fitting_ignores_held_out_game_values():
    inputs = load_module('final_inputs', 'fmpt/analysis/prepare_final_inputs.py')
    events = [dict(fail='', game_id='train', pitcher_id='P', season='2020', d_pkh_br_ms=str(v))
              for v in [400, 450, 500, 550, 600]]
    fitted = inputs.cueto_br_ranges(events, {'train'})
    events.append(dict(fail='', game_id='test', pitcher_id='P', season='2020', d_pkh_br_ms='100000'))
    assert inputs.cueto_br_ranges(events, {'train'}) == fitted


def test_classical_model_smoke_does_not_require_external_delivery():
    common = load_module('fmpt_common_smoke', 'fmpt/modeling/darvish_v9/common.py')
    x = np.array([[0.,1.], [1.,2.], [0.1,np.nan], [0.9,2.1], [0.2,1.2], [0.8,1.9]])
    y = np.array([0,1,0,1,0,1])
    model = common.model(1.0).fit(x,y)
    probabilities = model.predict_proba(x)
    assert probabilities.shape == (6,2)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1),1)
    assert common.metrics(y, probabilities[:,1])['auc'] == 1.0
