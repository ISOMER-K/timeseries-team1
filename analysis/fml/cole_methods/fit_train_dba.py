"""전달받은 DTW/DBA 함수를 재사용하여 train 전용 기준축과 경로를 계산한다."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def flag(s):
    return s.astype(str).str.lower().eq('true')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--delivery-dir', required=True, type=Path)
    p.add_argument('--split-dir', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--reference-strategy', choices=['shortest','typical'], default='shortest')
    p.add_argument('--fixed-members-file', type=Path, help='이전 templates.npz의 member를 고정하는 통제 비교')
    a = p.parse_args()
    root, split, out = a.delivery_dir.resolve(), a.split_dir.resolve(), a.output_dir.resolve()
    code = root/'preprocessing'; run = root/'data/runs/gerrit_cole_v2'
    if out.exists() or out == root or root in out.parents:
        raise ValueError('새 출력 폴더를 전달본 밖에 지정하세요.')
    os.environ['TS_WORKERS'] = str(a.workers)
    sys.path.insert(0, str(code))
    import config
    import ts_common as tc
    import s5_ref_align as s5
    import s7_dba_align as s7
    cfg = copy.deepcopy(config.DEFAULTS)
    cfg['stage7']['member_query'] = "analysis_set == 'main_FF_2022_23'"
    m = pd.read_csv(split/'split_manifest_v1.csv', dtype=str)
    assert not m.video_id.duplicated().any() and not m.pitch_uid.duplicated().any()
    assert (m.groupby('game_pk').split.nunique() == 1).all()
    train = m.loc[m.split.eq('train')].sort_values('video_id').copy()
    if train.empty:
        raise ValueError('train 표본 없음')
    ids = train.video_id.tolist()
    ev = pd.read_csv(run/'s4_events.csv', dtype={'game_id':str}).set_index('video_id')
    assert ev.index.is_unique
    ev = ev.loc[ids].copy()
    assert np.array_equal(ev.game_id.to_numpy(), train.game_pk.to_numpy())
    assert np.array_equal(ev.pitch_uid.to_numpy(), train.pitch_uid.to_numpy())
    assert ev.pitcher_id.nunique() == 1
    # 전달된 reader의 배열 형식을 유지하면서 train만 함수에 전달한다.
    all_pose = tc.load_pose(run/'pose.npz')
    pose = {v:all_pose[v] for v in ids}
    del all_pose
    safe, reasons = [], {}
    for v in ids:
        r = pose[v]; keep = np.flatnonzero(r['frame_keep'])
        why = []
        if len(keep) < 2:
            why.append('insufficient_kept_frames')
        elif not np.isfinite(tc.fill_nan_time(r['A'][keep[0]:keep[-1]+1].reshape(len(r['A'][keep[0]:keep[-1]+1]), -1))).all():
            why.append('alignment_coordinate_channel_unavailable')
        ts = r['timestamps_sec']
        if not (np.isfinite(ts).all() and (np.diff(ts)>0).all()):
            why.append('invalid_timestamps')
        reasons[v] = ';'.join(why)
        if not why:
            safe.append(v)
    candidates = [v for v in safe if flag(ev.loc[[v], 'use_phase_norm']).iloc[0]
                  and flag(ev.loc[[v], 'ok_fs']).iloc[0]
                  and all(np.isfinite(ev.loc[v, e+'_idx']) for e in tc.EVENTS)]
    if not candidates:
        raise ValueError('train 초기 기준 후보 없음')
    fixed_members = None
    if a.fixed_members_file:
        with np.load(a.fixed_members_file,allow_pickle=False) as f:
            fixed_members = set(f['members_0'].astype(str).tolist())
        if not fixed_members <= set(safe):
            raise ValueError('고정 member에 train 밖 또는 사용 불가 투구가 있습니다.')
    candidate_table=[]
    for v in candidates:
        r=pose[v]; kk=np.flatnonzero(r['frame_keep']); ss=slice(kk[0],kk[-1]+1)
        idx=np.array([ev.loc[v,e+'_idx'] for e in tc.EVENTS],float)
        ordered=bool(np.isfinite(idx).all() and (np.diff(idx)>0).all() and idx[0]>=kk[0] and idx[-1]<=kk[-1])
        candidate_table.append({'video_id':v,'kept_frames':int(r['frame_keep'].sum()),
                                'valid_ratio':float((r['valid'][ss]&np.isfinite(r['A'][ss]).all(axis=2)).mean()),
                                'interpolated_ratio':float(r['interpolated'][ss].mean()),
                                'ordered_events_within_kept_span':ordered,
                                'in_fixed_members':fixed_members is None or v in fixed_members,
                                **{f'duration_{e}_{f}':float(ev.loc[v,'t_'+f]-ev.loc[v,'t_'+e])
                                   for e,f in zip(tc.EVENTS[:-1],tc.EVENTS[1:])}})
    candidate_df=pd.DataFrame(candidate_table)
    if a.reference_strategy=='shortest':
        ref_id = min(candidates, key=lambda v:(int(pose[v]['frame_keep'].sum()), v))
    else:
        quality=candidate_df.loc[(candidate_df.valid_ratio>=.99)&(candidate_df.interpolated_ratio<=.01)
                                 &candidate_df.ordered_events_within_kept_span&candidate_df.in_fixed_members].copy()
        if quality.empty:
            raise ValueError('typical reference 품질 후보 없음. 기준을 완화하지 않습니다.')
        typical_length=float(quality.kept_frames.median())
        duration_cols=[c for c in quality if c.startswith('duration_')]
        med=quality[duration_cols].median(); scale=(quality[duration_cols]-med).abs().median().clip(lower=1/30)
        quality['length_deviation_from_median']=(quality.kept_frames-typical_length).abs()
        quality['duration_deviation_score']=((quality[duration_cols]-med).abs()/scale).sum(axis=1)
        quality=quality.sort_values(['length_deviation_from_median','duration_deviation_score','interpolated_ratio','video_id'])
        ref_id=str(quality.iloc[0].video_id)
        candidate_df=candidate_df.merge(quality[['video_id','length_deviation_from_median','duration_deviation_score']],on='video_id',how='left')
    rr = pose[ref_id]; rk = np.flatnonzero(rr['frame_keep']); lo, hi = int(rk[0]), int(rk[-1])
    R = tc.fill_nan_time(rr['A'][lo:hi+1].reshape(hi-lo+1,-1))
    ref_ev = {e:int(ev.loc[ref_id,e+'_idx']-lo) for e in tc.EVENTS}
    out.mkdir(parents=True); (out/'tables').mkdir()
    candidate_df.to_csv(out/'tables/reference_candidates.csv',index=False,encoding='utf-8-sig')
    log = []
    def say(message):
        print(message, flush=True); log.append(message)
        (out/'execution.log').write_text('\n'.join(log)+'\n', encoding='utf-8')
    say(f'train={len(ids)}, games={train.game_pk.nunique()}, alignable={len(safe)}, reference={ref_id}, length={len(R)}')
    pid = str(ev.iloc[0].pitcher_id)
    res = tc.pmap(s5.align_one, [(v,pid,pose[v]['A'],pose[v]['frame_keep'],ev.loc[v]) for v in safe],
                  initializer=s5._init, initargs=({pid:(R,ref_ev)},cfg['stage5']['maxstep']))
    ref = pd.DataFrame([r[0] for r in res]).set_index('video_id')
    paths = {v:r[1] for v,r in zip(safe,res)}
    tol = pd.Series({v:config.frames(cfg['stage5']['ok_tol_sec'],pose[v]['fps']) for v in safe})
    ref_cut = float(ref.dtw_cost.quantile(cfg['stage5']['ok_cost_quantile']))
    ref['ref_dtw_ok'] = ref.pkh_ref_err.abs().le(tol) & ref.br_ref_err.abs().le(tol) & ref.dtw_cost.le(ref_cut)
    eligible = set(ev.query(cfg['stage7']['member_query']).index)
    members = [v for v in safe if v in eligible and bool(ref.loc[v,'ref_dtw_ok'])]
    if fixed_members is not None:
        if not fixed_members <= eligible:
            raise ValueError('고정 member가 세트 조건에 맞지 않습니다.')
        members=[v for v in safe if v in fixed_members]
    selection = train[['video_id','pitch_uid','game_pk']].copy()
    selection['alignment_input_ok'] = selection.video_id.isin(safe)
    selection['template_member'] = selection.video_id.isin(members)
    selection['reference_qc_pass']=selection.video_id.map(ref.ref_dtw_ok).fillna(False)
    def reason(v):
        if fixed_members is not None:
            return '' if v in fixed_members else 'not_in_fixed_member_cohort'
        why = [reasons[v]] if reasons[v] else []
        if v not in eligible: why.append('outside_member_query')
        if v in ref.index:
            if abs(ref.loc[v,'pkh_ref_err']) > tol[v] or not np.isfinite(ref.loc[v,'pkh_ref_err']): why.append('pkh_reference_error')
            if abs(ref.loc[v,'br_ref_err']) > tol[v] or not np.isfinite(ref.loc[v,'br_ref_err']): why.append('br_reference_error')
            if ref.loc[v,'dtw_cost'] > ref_cut: why.append('reference_cost_above_train_q99')
        return ';'.join(why)
    selection['template_nonmembership_reason'] = selection.video_id.map(reason)
    selection.to_csv(out/'tables/template_selection.csv',index=False,encoding='utf-8-sig')
    ref.to_csv(out/'tables/reference_alignment.csv',encoding='utf-8-sig')
    say(f'template members={len(members)}, nonmembers={len(ids)-len(members)}, train reference cost q99={ref_cut:.8f}')
    if len(members)<cfg['stage7']['min_members']:
        raise ValueError('template 표본 부족. heldout/다른 세트로 확대하지 않고 중단합니다.')
    template, tev, hist, chosen = s7.make_template(pose,members,ev,paths,cfg,say)
    np.savez_compressed(out/'template_checkpoint.npz',template=template,events=np.array([tev[e] for e in tc.EVENTS]),
                        members=np.array(members),history=np.array(hist),chosen_iteration=np.array(chosen))
    aligned = s7.align_clips(template,pose,safe,cfg)
    rows, newpaths, timemaps, aligned_ids = [], [], [], []
    for v,(path,cost) in zip(safe,aligned):
        if not np.isfinite(cost):
            rows.append({'video_id':v,'pitch_uid':ev.loc[v,'pitch_uid'],'game_id':ev.loc[v,'game_id'],
                         'dtw_cost':np.nan,'tol_frames':tol[v],'alignment_failure_reason':'no_finite_DTW_path_under_current_length_and_step_constraints'})
            say(f'정렬 불가 기록: {v}; 길이/전진 제약에서 유한한 경로 없음')
            continue
        ts = pose[v]['timestamps_sec']; tm = ts[path]
        assert len(path)==len(template) and np.isfinite(cost)
        assert (path>=0).all() and (path<len(ts)).all() and (np.diff(path)>=0).all()
        assert np.isfinite(tm).all() and (np.diff(tm)>=0).all()
        assert np.diff(path).max() <= cfg['stage5']['maxstep']
        row = {'video_id':v,'pitch_uid':ev.loc[v,'pitch_uid'],'game_id':ev.loc[v,'game_id'],
               'dtw_cost':cost,'tol_frames':tol[v],'alignment_failure_reason':'',**s7.path_qc(path,cfg['stage5']['maxstep'])}
        for e in tc.EVENTS:
            mi = tc.map_event_to_ref(path,ev.loc[v,e+'_idx'])
            row[e+'_ref_err'] = mi-tev[e] if np.isfinite(mi) and tev[e]>=0 else np.nan
        rows.append(row); newpaths.append(path.astype(np.int32)); timemaps.append(tm);aligned_ids.append(v)
    summ = pd.DataFrame(rows)
    dba_cut = float(summ.dtw_cost.quantile(cfg['stage5']['ok_cost_quantile']))
    summ['dtw_ok'] = summ.pkh_ref_err.abs().le(summ.tol_frames) & summ.br_ref_err.abs().le(summ.tol_frames) & summ.dtw_cost.le(dba_cut)
    summ.to_csv(out/'tables/dba_summary.csv', index=False,encoding='utf-8-sig')
    np.savez_compressed(out/'templates.npz', pitchers=np.array([pid]),event_names=np.array(tc.EVENTS),
                        joint_names=np.array(list(s7.RJ)),template_0=template.astype(np.float32),
                        events_0=np.array([tev[e] for e in tc.EVENTS]),members_0=np.array(members),history_0=np.array(hist),
                        fit_scope=np.array('train_only'),reference_id=np.array(ref_id))
    reference_ids=[v for v in safe if np.isfinite(ref.loc[v,'dtw_cost'])]
    np.savez_compressed(out/'reference_path.npz', **tc.pack_concat([paths[v] for v in reference_ids],reference_ids,key='path'))
    np.savez_compressed(out/'dba_path.npz', **tc.pack_concat(newpaths,aligned_ids,key='path'),fit_scope=np.array('train_only'))
    np.savez_compressed(out/'time_map.npz', **tc.pack_concat(timemaps,aligned_ids,key='time_at_template'),fit_scope=np.array('train_only'))
    comparison = []
    for e in tc.EVENTS:
        for name,series in [('initial_reference',ref[e+'_ref_err']),('train_DBA',summ[e+'_ref_err'])]:
            x=series.dropna().abs()
            comparison.append({'event':e,'alignment':name,'n':len(x),'median_abs_error_frames':x.median(),
                               'within_2_frames_fraction':x.le(2).mean()})
    pd.DataFrame(comparison).to_csv(out/'tables/event_alignment_check.csv',index=False,encoding='utf-8-sig')
    inputs=[run/'pose.npz',run/'s4_events.csv',split/'split_manifest_v1.csv',Path(__file__).resolve()]
    inputs += [code/n for n in ['config.py','ts_common.py','s5_ref_align.py','s7_dba_align.py','skeletons.py']]
    if a.fixed_members_file: inputs.append(a.fixed_members_file.resolve())
    summary = {'train_pitches':len(ids),'train_games':int(train.game_pk.nunique()),'alignment_input_pitches':len(safe),
               'template_members':len(members),'template_nonmembers':len(ids)-len(members),'reference_id':ref_id,
               'finite_alignment_pitches':len(aligned_ids),'infeasible_alignment_pitches':len(safe)-len(aligned_ids),
               'reference_length':len(R),'template_length':len(template),'chosen_iteration':chosen,'template_events':tev,
               'dba_qc_pass':int(summ.dtw_ok.sum()),'reference_cost_q99':ref_cut,'dba_cost_q99':dba_cut,
               'reference_and_template_members_all_train':ref_id in ids and set(members)<=set(ids),
               'all_aligned_ids_train':set(safe)<=set(ids),'path_and_timestamp_checks_passed':True,
               'fit_scope':'train_only','alignment_scope':'full_saved_kept_interval',
               'weighting':'original teammate DBA coordinate associations; not game-equal feature mean',
               'preprocessing_scope':'delivered pose/events retained; not a certification of train-only upstream preprocessing',
               'source_delivery':str(root),'split_dir':str(split),'settings':{'stage5':cfg['stage5'],'stage7':cfg['stage7']},
               'reference_strategy':a.reference_strategy,
               'fixed_members_file':str(a.fixed_members_file.resolve()) if a.fixed_members_file else None,
               'fixed_members_failing_new_reference_qc':int((~ref.loc[members,'ref_dtw_ok']).sum()),
               'typical_reference_rule':'4 ordered events in kept span; coordinate-valid >=99%, interpolated <=1%; within fixed members if given; nearest median kept length, then normalized phase-duration deviation, interpolation ratio, ID',
               'input_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}}
    (out/'run_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    say(json.dumps({k:v for k,v in summary.items() if k not in ('settings','input_sha256')},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
