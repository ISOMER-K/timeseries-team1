"""받은 feature bank의 train 입력 점검. 특징 계산·정렬·label 관계 분석은 하지 않는다."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def truth(s):
    return s.astype(str).str.lower().eq('true')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True, type=Path)
    p.add_argument('--split-dir', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    a = p.parse_args()
    run, split, out = a.run_dir.resolve(), a.split_dir.resolve(), a.output_dir.resolve()
    if out.exists():
        raise FileExistsError(f'기존 결과를 보존합니다: {out}')
    if out == run or run in out.parents:
        raise ValueError('전달받은 결과 안에 출력할 수 없습니다.')
    manifest = pd.read_csv(split/'split_manifest_v1.csv', dtype=str)
    if manifest.video_id.duplicated().any() or manifest.pitch_uid.duplicated().any():
        raise ValueError('split의 투구/영상 ID 중복')
    if manifest.groupby('game_pk').split.nunique().max() != 1:
        raise ValueError('game split 중복')
    train = manifest.loc[manifest.split.eq('train')].copy()
    if len(train) == 0:
        raise ValueError('train 표본 없음')
    ev = pd.read_csv(run/'s4_events.csv', dtype={'video_id':str, 'game_id':str}).set_index('video_id', verify_integrity=True)
    e = ev.loc[train.video_id].copy()
    if not np.array_equal(e.game_id.to_numpy(), train.game_pk.to_numpy()):
        raise ValueError('이벤트와 split의 game ID 불일치')
    if not np.array_equal(e.pitch_uid.to_numpy(), train.pitch_uid.to_numpy()):
        raise ValueError('이벤트와 split의 pitch ID 불일치')
    ref = pd.read_csv(run/'s5_ref_align/ref_info.csv')
    assignments = manifest.set_index('video_id').split.to_dict()
    ref['reference_split'] = ref.ref_id.map(assignments).fillna('outside_split')
    with np.load(run/'alignment_dba/templates.npz', allow_pickle=False) as z:
        member_counts = {}
        for k in z.files:
            if k.startswith('members_'):
                member_counts[k] = pd.Series([assignments.get(str(v), 'outside_split') for v in z[k]]).value_counts().to_dict()
    with np.load(run/'features/features_ts.npz', allow_pickle=False) as z:
        ids, lengths, names = z['video_id'], z['length'], z['feature_names']
        if len(set(ids.tolist())) != len(ids) or len(set(names.tolist())) != len(names):
            raise ValueError('feature ID 또는 이름 중복')
        lookup = {str(v):i for i,v in enumerate(ids)}
        offsets = np.r_[0, np.cumsum(lengths)]
        X, valid, interp, times = z['X'], z['valid_mask'], z['interp_mask'], z['timestamps_sec']
        total = np.zeros(len(names), dtype=np.int64)
        usable = total.copy(); interpolated = total.copy(); complete = total.copy()
        interval_rows, delta = [], []
        for vid in train.video_id:
            i = lookup[vid]; start, end = int(offsets[i]), int(offsets[i+1])
            r = e.loc[vid]; lo, hi = r.pkh_idx, r.br_idx
            ok = bool(np.isfinite(lo) and np.isfinite(hi) and 0 <= lo <= hi < end-start)
            interval_rows.append({'video_id':vid, 'game_pk':r.game_id, 'pkh_br_index_usable':ok})
            if not ok:
                continue
            sl = slice(start+int(lo), start+int(hi)+1)
            good = np.isfinite(X[sl]) & valid[sl]
            total += len(X[sl]); usable += good.sum(axis=0)
            interpolated += (good & interp[sl]).sum(axis=0)
            complete += good.all(axis=0)
            dt = np.diff(times[sl])
            if not (np.isfinite(dt).all() and (dt > 0).all()):
                raise ValueError(f'시간축 오류: {vid}')
            delta.extend(dt.tolist())
    table = pd.DataFrame({'feature':names, 'window_frames':total, 'usable_frames':usable,
                          'usable_percent':100*usable/np.maximum(total,1),
                          'interpolated_usable_frames':interpolated,
                          'interpolated_percent_of_usable':100*interpolated/np.maximum(usable,1),
                          'complete_pitches':complete})
    flags = [{'flag':c,'true_pitches':int(truth(e[c]).sum()),'train_pitches':len(e)}
             for c in e.columns if c.startswith('ok_') or c.startswith('use_') or c in ('stance_ok','step3_target')]
    dba = pd.read_csv(run/'alignment_dba/dba_summary.csv', dtype={'video_id':str}).set_index('video_id', verify_integrity=True).loc[train.video_id]
    report = {'train_pitches':len(train), 'train_games':train.game_pk.nunique(),
              'feature_channels':len(names), 'assessed_window':'PKH to BR* inclusive',
              'pkh_br_index_usable_pitches':sum(x['pkh_br_index_usable'] for x in interval_rows),
              'median_interval_ms':float(np.median(delta)*1000),
              'reference':ref.to_dict(orient='records'), 'delivered_template_member_splits':member_counts,
              'delivered_dba_ok_train_pitches':int(truth(dba.dtw_ok).sum()) if 'dtw_ok' in dba else None,
              'new_template_computed':False, 'features_excluded':False, 'zone_relationships_examined':False,
              'notes':['usable = finite X AND supplied valid_mask; interpolation is not excluded',
                       'all 96 channels audited; this does not select final RQ1 features',
                       'existing event/DTW QC retained as flags, not newly fitted train-only QC',
                       'per-pitch preprocessing/event thresholds may have full-cohort ancestry; not a leakage-free preprocessing certification']}
    out.mkdir(parents=True)
    (out/'tables').mkdir()
    table.to_csv(out/'tables/train_feature_coverage.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(interval_rows).to_csv(out/'tables/train_window_availability.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(flags).to_csv(out/'tables/train_event_flags.csv', index=False, encoding='utf-8-sig')
    train[['video_id','pitch_uid','game_pk','season','pitch_type']].to_csv(out/'tables/train_sample_manifest.csv', index=False, encoding='utf-8-sig')
    (out/'input_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    sources = [run/'s4_events.csv', run/'s5_ref_align/ref_info.csv', run/'alignment_dba/dba_summary.csv',split/'split_manifest_v1.csv',Path(__file__).resolve()]
    provenance = {'run_dir':str(run),'split_dir':str(split),'output_dir':str(out),
                  'hashed_files':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
                  'npz_inputs':[{ 'path':str(f),'bytes':f.stat().st_size,'mtime_ns':f.stat().st_mtime_ns}
                                for f in [run/'features/features_ts.npz',run/'alignment_dba/templates.npz']],
                  'numpy':np.__version__,'pandas':pd.__version__}
    (out/'audit_provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
