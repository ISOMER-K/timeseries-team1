"""train에서 기존 DBA와 4개 이벤트 구간별 선형 시간 정렬을 비교하는 파일럿."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURES=['throw_elbow_angle','lead_knee_angle','throw_wrist_pelvis_dist']
EVENTS=['onset','pkh','fs','br']


def is_true(x):
    return str(x).lower()=='true'


def sample_without_bridging(t,x,good,im,q):
    """인접한 유효 행 사이만 시간 재표집. 기존 결측 구간을 건너 채우지 않는다."""
    right=np.searchsorted(t,q,side='left').clip(0,len(t)-1)
    left=(right-1).clip(0,len(t)-1)
    exact=np.isclose(t[right],q,rtol=0,atol=1e-10)
    left=np.where(exact,right,left)
    inside=(q>=t[0]-1e-10)&(q<=t[-1]+1e-10)
    ok=good[left]&good[right]&inside[:,None]
    denom=t[right]-t[left]
    w=np.divide(q-t[left],denom,out=np.zeros_like(q),where=denom>0)
    y=(1-w[:,None])*x[left]+w[:,None]*x[right]
    y=np.where(ok,y,np.nan)
    return y,ok,ok&(im[left]|im[right])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alignment-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();base=a.alignment_dir.resolve();out=a.output_dir.resolve()
    if out.exists():raise FileExistsError('새 출력 폴더를 지정하세요.')
    meta=json.loads((base/'run_summary.json').read_text(encoding='utf-8'))
    run=Path(meta['source_delivery'])/'data/runs/gerrit_cole_v2'
    split=pd.read_csv(Path(meta['split_dir'])/'split_manifest_v1.csv',dtype=str)
    train=split.loc[split.split.eq('train')].sort_values('video_id').copy()
    assert train.video_id.is_unique and train.pitch_uid.is_unique
    assert (split.groupby('game_pk').split.nunique()==1).all()
    ev=pd.read_csv(run/'s4_events.csv',dtype={'game_id':str}).set_index('video_id')
    qc=pd.read_csv(base/'tables/dba_summary.csv').set_index('video_id')
    with np.load(base/'dba_path.npz',allow_pickle=False) as z:
        lengths=z['length'];offset=np.r_[0,np.cumsum(lengths)]
        paths={str(v):z['path'][offset[i]:offset[i+1]].copy() for i,v in enumerate(z['video_id'])}
    with np.load(base/'templates.npz',allow_pickle=False) as z:
        event_names=z['event_names'].tolist();events=dict(zip(event_names,z['events_0'].tolist()))
    knots=np.array([events[e] for e in EVENTS])
    assert (np.diff(knots)>0).all()
    # 양쪽 모두 phase 구간에 같은 화면 폭을 배정한다. 실제 시간의 동등함을 뜻하지 않는다.
    phase_grid=np.linspace(0,3,91)
    k=np.arange(knots[0],knots[-1]+1)
    dba_axis=np.interp(k,knots,np.arange(4))
    records=[];common=[];ex=[];dx=[];em=[];ei=[];dm=[];di=[];time_maps=[];event_rows=[]
    with np.load(run/'features/features_ts.npz',allow_pickle=False) as z:
        ids=z['video_id'];offset=np.r_[0,np.cumsum(z['length'])];lookup={str(v):i for i,v in enumerate(ids)}
        names=z['feature_names'].tolist(); cols=[names.index(f) for f in FEATURES]
        all_x=z['X'][:,cols];all_good=z['valid_mask'][:,cols]&np.isfinite(all_x)
        all_im=z['interp_mask'][:,cols];all_t=z['timestamps_sec']
        for r in train.itertuples():
            v=r.video_id;e=ev.loc[v];i=lookup[v];lo,hi=int(offset[i]),int(offset[i+1]);t=all_t[lo:hi]
            idx=np.array([e[n+'_idx'] for n in EVENTS],float)
            available=bool(np.isfinite(idx).all() and (idx>=0).all() and (idx<len(t)).all() and (np.diff(idx)>0).all())
            flags=['use_phase_norm','ok_onset_pkh','ok_pkh_fs','ok_fs_br','ok_pkh_br','ok_fs']
            bad=[f for f in flags if not is_true(e[f])]
            event_ok=available and not bad
            dba_ok=v in qc.index and is_true(qc.loc[v,'dtw_ok'])
            why=[]
            if not available:why.append('missing_out_of_bounds_or_unordered_events')
            why.extend(bad)
            if not dba_ok:why.append('dba_qc_fail')
            records.append({'video_id':v,'pitch_uid':r.pitch_uid,'game_pk':r.game_pk,'season':r.season,
                            'four_events_available_ordered':available,'event_qc_ok':event_ok,'dba_qc_ok':dba_ok,
                            'common_comparison_sample':event_ok and dba_ok,'noninclusion_reason':';'.join(why)})
            if not(event_ok and dba_ok):continue
            assert e.game_id==r.game_pk
            idx=idx.astype(int); et=t[idx]
            assert np.isfinite(et).all() and (np.diff(et)>0).all()
            target=np.interp(phase_grid,np.arange(4),et)
            y,good,inter=sample_without_bridging(t,all_x[lo:hi],all_good[lo:hi],all_im[lo:hi],target)
            path=paths[v]; full_dx=all_x[lo+path];full_good=all_good[lo+path]
            dd=np.where(full_good[k],full_dx[k],np.nan)
            common.append(v);ex.append(y);em.append(good);ei.append(inter);dx.append(dd);dm.append(full_good[k]);di.append(all_im[lo+path[k]]&full_good[k]);time_maps.append(target)
            for event,event_idx in zip(EVENTS,idx):
                included=bool(path[0]<=event_idx<=path[-1])
                nearest=int(np.argmin(abs(path-event_idx))) if included else None
                event_rows.append({'video_id':v,'event':event,'inside_dba_path_span':included,
                                   'nearest_dba_reference_index':nearest,
                                   'error_to_template_event_frames':nearest-events[event] if included else np.nan,
                                   'path_start_minus_onset_sec':float(t[path[0]]-et[0])})
    table=pd.DataFrame(records); er=pd.DataFrame(event_rows)
    if not common:raise ValueError('공통 QC 표본 없음. 기준을 자동 완화하지 않습니다.')
    ex=np.stack(ex);dx=np.stack(dx);em=np.stack(em);ei=np.stack(ei);dm=np.stack(dm);di=np.stack(di)
    rng=np.random.default_rng(20261108)
    ct=table.loc[table.common_comparison_sample].set_index('video_id').loc[common]
    chosen=[]
    for year in ['2022','2023']:
        cand=np.flatnonzero(ct.season.astype(str).eq(year).to_numpy())
        if len(cand)<15:raise ValueError(f'{year}: 15개 예시 표본 부족. 자동 축소하지 않습니다.')
        chosen.extend(rng.choice(cand,15,replace=False).tolist())
    out.mkdir(parents=True);(out/'figures').mkdir();(out/'tables').mkdir()
    table.to_csv(out/'tables/sample_eligibility.csv',index=False,encoding='utf-8-sig')
    ct.iloc[chosen].reset_index().to_csv(out/'tables/plot_sample_30.csv',index=False,encoding='utf-8-sig')
    er.to_csv(out/'tables/dba_event_correspondence.csv',index=False,encoding='utf-8-sig')
    cov=[]
    for event,g in er.groupby('event',sort=False):
        x=g.loc[g.inside_dba_path_span,'error_to_template_event_frames'].abs()
        cov.append({'event':event,'common_pitches':len(common),'dba_span_includes_event':int(g.inside_dba_path_span.sum()),
                    'dba_median_abs_reference_error_frames':float(x.median()),
                    'event_alignment_anchor_included':len(common),'event_alignment_anchor_error_by_construction':0})
    pd.DataFrame(cov).to_csv(out/'tables/event_preservation.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([{'feature':f,'method':method,'valid_percent':float(100*mask[:,:,j].mean()),
                   'interpolation_involved_percent_of_valid':float(100*inter[:,:,j].sum()/max(1,mask[:,:,j].sum()))}
                  for j,f in enumerate(FEATURES) for method,mask,inter in [('DBA',dm,di),('event_piecewise_linear',em,ei)]]).to_csv(out/'tables/feature_coverage.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(out/'pilot_aligned_features.npz',video_id=np.array(common),feature_names=np.array(FEATURES),
                        event_axis=phase_grid,event_X=ex,event_valid=em,event_interp=ei,event_source_time=np.stack(time_maps),
                        dba_axis=dba_axis,dba_reference_index=k,dba_X=dx,dba_valid=dm,dba_interp=di,
                        fit_scope=np.array('train_only'),status=np.array('pilot_not_final_method'))
    colors=['#147e9b','#c06424','#6153a3'];titles=['Throwing elbow angle','Lead knee angle','Throwing wrist–pelvis distance']
    fig,ax=plt.subplots(3,2,figsize=(13,9),sharex='col',sharey='row',layout='constrained')
    for j in range(3):
        for col,x,Y in [(0,dba_axis,dx),(1,phase_grid,ex)]:
            for n in chosen:ax[j,col].plot(x,Y[n,:,j],color=colors[j],lw=.8,alpha=.35)
            for q in range(4):ax[j,col].axvline(q,color='#666666',ls=':',lw=.8)
            ax[j,col].grid(alpha=.12);ax[j,col].set_xlim(0,3)
            ax[j,col].set_title(titles[j]+(' | saved train DBA' if col==0 else ' | event alignment'),fontsize=11)
            ax[j,col].set_xticks(range(4),['Onset*','PKH','FS','BR*'] if col==0 else ['Onset','PKH','FS','BR*'])
        ax[j,0].set_ylabel('2D angle (degrees)' if j<2 else 'Fixed torso-length units')
    ax[2,0].set_xlabel('DBA reference index displayed on a phase axis\nOnset* = template onset; individual onset may be outside path')
    ax[2,1].set_xlabel('Each detected event interval linearly resampled\nEqual display width per phase; not actual elapsed seconds')
    fig.suptitle(f'Same 30 train pitches: DBA vs event-based alignment\nCommon QC cohort: {len(common)} pitches / {ct.game_pk.nunique()} games | 15 examples per season',fontsize=14)
    fig.savefig(out/'figures/dba_vs_event_alignment.png',dpi=160);plt.close(fig)
    # 프레임 잘림의 크기는 공통 표본 전체로 확인한다. 그림의 겹침만 비교하지 않는다.
    onset=er.loc[er.event.eq('onset')]
    fig,axs=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    axs[0].bar(['DBA span','Event alignment'],[onset.inside_dba_path_span.sum(),len(common)],color=['#147e9b','#888888'])
    for i,val in enumerate([int(onset.inside_dba_path_span.sum()),len(common)]):axs[0].text(i,val+5,f'{val}/{len(common)}',ha='center')
    axs[0].set_ylim(0,len(common)*1.15);axs[0].set_ylabel('Pitches');axs[0].set_title('Detected onset inside comparison interval')
    axs[1].hist(onset.path_start_minus_onset_sec*1000,bins=30,color='#147e9b',edgecolor='white')
    axs[1].axvline(0,color='black',ls='--');axs[1].set_xlabel('DBA path start minus detected onset (ms)');axs[1].set_ylabel('Pitches')
    axs[1].set_title('Positive value = initial motion omitted')
    fig.suptitle('Event anchors are preserved by construction, not independently validated')
    fig.savefig(out/'figures/onset_preservation_comparison.png',dpi=160);plt.close(fig)
    report={'train_pitches':len(train),'ordered_four_event_pitches':int(table.four_events_available_ordered.sum()),
            'event_qc_pass':int(table.event_qc_ok.sum()),'dba_qc_pass':int(table.dba_qc_ok.sum()),
            'common_pitches':len(common),'common_games':int(ct.game_pk.nunique()),'plotted_pitches':len(chosen),
            'dba_onset_inside_common':int(onset.inside_dba_path_span.sum()),
            'dba_start_minus_onset_ms_median':float(onset.path_start_minus_onset_sec.median()*1000),
            'feature_names':FEATURES,'event_points_per_phase':30,'seed':20261108,
            'alignment_dir':str(base),'source_run_dir':str(run),'fit_scope':'train_only',
            'event_QC_flags':flags,'no_new_dtw_or_feature_formulas':True,'final_method_selected':False,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'comparison_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
