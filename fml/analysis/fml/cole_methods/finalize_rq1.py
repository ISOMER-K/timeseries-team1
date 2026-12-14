"""기존 train DBA와 feature bank를 재사용해 선정 특징의 RQ1 결과를 정리한다."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FOCUS=['throw_elbow_angle','lead_knee_angle','throw_shoulder_angle','proj_trunk_tilt_deg',
       'bc_throw_wrist_x','bc_throw_wrist_y','shoulder_dx','spd_throw_wrist','throw_wrist_pelvis_dist']
TITLES=['Right elbow angle','Left knee angle','Right shoulder angle','Projected trunk tilt',
        'Wrist x relative to pelvis','Wrist y relative to pelvis','Projected shoulder dx',
        'Right wrist speed','Wrist–pelvis distance']
PHASES={'pkh_to_fs':slice(0,30),'fs_to_br_proxy':slice(30,60),'pkh_to_br_proxy':slice(0,60)}


def complete_timing(a):
    """같은 train 표본의 원래 시간·DBA 대응 시간·time map 변동을 연결한다."""
    analysis=a.analysis_dir.resolve();delivery=a.delivery_dir.resolve();run=delivery/'data/runs/gerrit_cole_v2'
    sys.path.insert(0,str(analysis))
    from summarize_reference_sensitivity import equal_game_profile
    from summarize_rq1_profiles import sha
    result=a.rq1_result_dir.resolve();out=a.output_dir.resolve();base=analysis/'GerritCole_RQ1_train_dba_20261108'
    if out.exists() or delivery==out or delivery in out.parents:
        raise ValueError('전달본 밖의 새 출력 폴더를 지정하세요.')
    sources=[result/'rq1_arrays.npz',result/'tables/rq2_motion_handoff.csv',base/'dba_path.npz',base/'time_map.npz',
             base/'templates.npz',run/'features/features_ts.npz',run/'s4_events.csv',
             analysis/'GerritCole_RQ1_event_comparison_20261108/tables/plot_sample_30.csv',
             a.split_dir/'split_manifest_v1.csv',analysis/'summarize_reference_sensitivity.py',
             delivery/'docs/decisions/D07_timing_resolution_and_smoothing.md']
    hashes={str(p):sha(p) for p in sources}
    with np.load(sources[0],allow_pickle=False) as z:
        ids=z['video_id'];games=z['game_id'];features=z['feature_names'].tolist();units=z['units'].tolist()
        axis=z['phase_axis'];aligned=z['DBA_X'];saved_map=z['source_time']
    assert len(ids)==960 and len(set(games))==43
    split=pd.read_csv(a.split_dir/'split_manifest_v1.csv',dtype=str)
    assert split.groupby('game_pk').split.nunique().eq(1).all()
    train=split.loc[split.split.eq('train')].set_index('video_id')
    assert set(ids)<=set(train.index) and np.array_equal(games,train.loc[ids,'game_pk'].to_numpy(dtype=str))
    ev=pd.read_csv(run/'s4_events.csv',dtype={'game_id':str}).set_index('video_id')
    assert np.array_equal(games,ev.loc[ids,'game_id'].to_numpy(dtype=str))
    sample=pd.read_csv(sources[7]);examples=sample.video_id.tolist()
    assert len(examples)==30 and set(examples)<=set(ids) and sample.season.value_counts().to_dict()=={2022:15,2023:15}
    with np.load(base/'templates.npz',allow_pickle=False) as z:
        knots=dict(zip(z['event_names'].tolist(),z['events_0'].astype(int)))
    anchors=np.array([knots[n] for n in ['pkh','fs','br']]);native=np.arange(anchors[0],anchors[-1]+1)
    display=np.interp(native,anchors,[1,2,3]);positions=anchors-anchors[0]
    absolute=[];indices=[];detected=[];records=[];raw_examples={}
    with np.load(base/'dba_path.npz',allow_pickle=False) as p, \
         np.load(base/'time_map.npz',allow_pickle=False) as m, \
         np.load(run/'features/features_ts.npz',allow_pickle=False) as f:
        assert np.array_equal(p['video_id'],m['video_id']) and np.array_equal(p['length'],m['length'])
        poff=np.r_[0,np.cumsum(p['length'])];off=np.r_[0,np.cumsum(f['length'])]
        plook={str(v):i for i,v in enumerate(p['video_id'])};lookup={str(v):i for i,v in enumerate(f['video_id'])}
        cols=[f['feature_names'].tolist().index(n) for n in features]
        X=f['X'][:,cols];valid=f['valid_mask'][:,cols]&np.isfinite(X);t=f['timestamps_sec']
        for i,vid in enumerate(ids):
            j=plook[vid];k=lookup[vid];lo,hi=map(int,off[k:k+2]);tt=t[lo:hi]
            path=p['path'][poff[j]:poff[j+1]].astype(int);tm=m['time_at_template'][poff[j]:poff[j+1]]
            assert np.array_equal(tt[path],tm) and (np.diff(path)>=0).all()
            source=path[native];T=tm[native];e=ev.loc[vid]
            ix=np.array([e[n+'_idx'] for n in ['pkh','fs','br']],int);et=tt[ix]
            assert (np.diff(ix)>0).all() and 0<=ix[0] and ix[-1]<len(tt)
            assert (np.diff(T)>=0).all() and T[-1]>T[0]
            assert axis.shape==(61,) and np.allclose(axis[[0,30,60]],[1,2,3])
            assert np.allclose(np.interp(np.interp(axis,[1,2,3],anchors),np.arange(len(path)),tm),saved_map[i],atol=1e-12)
            absolute.append(T);indices.append(source);detected.append(et)
            for ph,left,right in [('pkh_fs',0,1),('fs_br',1,2),('pkh_br',0,2)]:
                actual=float(1000*(et[right]-et[left]));mapped=float(1000*(T[positions[right]]-T[positions[left]]))
                if ph in ['pkh_fs','fs_br']:assert abs(actual-e['d_'+ph+'_ms'])<=.101
                seg=path[anchors[left]:anchors[right]+1];steps=np.diff(seg)
                records.append(dict(video_id=vid,pitch_uid=train.loc[vid,'pitch_uid'],game_pk=games[i],phase=ph,
                    actual_detected_duration_ms=actual,dba_mapped_duration_ms=mapped,difference_ms=mapped-actual,
                    left_event_mapping_offset_ms=float(1000*(T[positions[left]]-et[left])),
                    right_event_mapping_offset_ms=float(1000*(T[positions[right]]-et[right])),
                    zero_steps=int((steps==0).sum()),native_template_steps=len(steps),
                    exploratory=ph=='fs_br'))
            if vid in examples:
                # 전·후의 원래 프레임 범위를 일치시킨다. 원래 구간에는 DTW가 건너뛴 행도 남긴다.
                rr=np.arange(source[0],source[-1]+1)
                raw_examples[vid]=(tt[rr]-et[0],np.where(valid[lo+rr],X[lo+rr],np.nan),int(sample.set_index('video_id').loc[vid,'season']))
    absolute=np.stack(absolute);indices=np.stack(indices);detected=np.stack(detected)
    elapsed=(absolute-absolute[:,:1])*1000
    physical_relative=(absolute-detected[:,:1])*1000
    progress=elapsed/elapsed[:,-1:]
    linear=(native-native[0])/(native[-1]-native[0])
    warp=progress-linear[None,:]
    assert np.all(elapsed[:,0]==0) and np.allclose(progress[:,[0,-1]],[[0,1]])
    assert np.allclose(warp[:,[0,-1]],0)
    P=equal_game_profile(elapsed[:,:,None],games);W=equal_game_profile(warp[:,:,None],games)
    # 같은 경기 비중의 통계를 별도로 검산한다.
    unique=sorted(set(games));weights=np.array([1/(len(unique)*np.sum(games==g)) for g in games])
    assert np.isclose(weights.sum(),1)
    assert np.allclose(weights@elapsed,P['mean'][:,0])
    assert np.allclose(np.sum(weights[:,None]*(elapsed-P['mean'][:,0])**2,axis=0),P['total_sd'][:,0]**2)
    out.mkdir(parents=True);(out/'figures').mkdir();(out/'tables').mkdir()
    rec=pd.DataFrame(records);rec.to_csv(out/'tables/duration_pairs.csv',index=False,encoding='utf-8-sig')
    profiles=[];point_rows=[];summary=[]
    for k,frame in enumerate(native):
        profiles.append(dict(template_frame=int(frame),phase_axis=float(display[k]),
            mean_elapsed_ms=float(P['mean'][k,0]),total_SD_ms=float(P['total_sd'][k,0]),
            within_game_RMS_SD_ms=float(np.sqrt(P['within_variance'][k,0])),
            between_game_mean_SD_ms=float(np.sqrt(P['between_variance'][k,0])),
            mean_shape_deviation=float(W['mean'][k,0]),shape_SD=float(W['total_sd'][k,0]),
            n_pitch=960,n_game=43))
        for i,vid in enumerate(ids):
            point_rows.append(dict(video_id=vid,game_pk=games[i],template_frame=int(frame),phase_axis=float(display[k]),
                source_index=int(indices[i,k]),source_timestamp_sec=float(absolute[i,k]),
                elapsed_from_mapped_PKH_ms=float(elapsed[i,k]),relative_to_detected_PKH_ms=float(physical_relative[i,k]),
                normalized_source_progress=float(progress[i,k]),shape_deviation_from_linear_template=float(warp[i,k])))
    pd.DataFrame(profiles).to_csv(out/'tables/time_map_profiles.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(point_rows).to_csv(out/'tables/time_map_pitch_points.csv',index=False,encoding='utf-8-sig')
    for ph,df in rec.groupby('phase',sort=False):
        df=df.set_index('video_id').loc[ids]
        actual=df.actual_detected_duration_ms.to_numpy();mapped=df.dba_mapped_duration_ms.to_numpy();d=mapped-actual
        am=float(weights@actual);mm=float(weights@mapped)
        av=float(weights@(actual-am)**2);mv=float(weights@(mapped-mm)**2)
        corr=float((weights@((actual-am)*(mapped-mm)))/np.sqrt(av*mv)) if av>0 and mv>0 else None
        summary.append(dict(phase=ph,pitches=960,games=43,actual_mean_ms=am,actual_SD_ms=float(np.sqrt(av)),
            mapped_mean_ms=mm,mapped_SD_ms=float(np.sqrt(mv)),mapped_minus_actual_mean_ms=float(weights@d),
            game_equal_MAE_ms=float(weights@np.abs(d)),game_equal_RMSE_ms=float(np.sqrt(weights@(d*d))),
            game_equal_Pearson_r=corr,mapped_duration_unique_values=int(np.unique(np.round(mapped,6)).size),
            actual_duration_unique_values=int(np.unique(np.round(actual,6)).size)))
        assert np.allclose(d,df.right_event_mapping_offset_ms-df.left_event_mapping_offset_ms)
    summary=pd.DataFrame(summary);summary.to_csv(out/'tables/duration_pair_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame({'video_id':examples,'season':sample.set_index('video_id').loc[examples,'season'].to_numpy()}).to_csv(out/'tables/display_sample_30.csv',index=False,encoding='utf-8-sig')
    timing=pd.DataFrame({'video_id':ids,'game_pk':games,'dba_map_pkh_fs_ms':elapsed[:,positions[1]],
        'dba_map_fs_br_ms':elapsed[:,-1]-elapsed[:,positions[1]],'dba_map_pkh_br_ms':elapsed[:,-1],
        'dba_map_shape_RMS':np.sqrt(np.mean(warp[:,:-1]**2,axis=1)),
        'dba_map_shape_PKH_FS_mean':warp[:,:positions[1]].mean(axis=1),
        'dba_map_shape_FS_BR_mean':warp[:,positions[1]:-1].mean(axis=1)})
    timing['dba_map_total_deviation_ms']=timing.dba_map_pkh_br_ms-float(weights@elapsed[:,-1])
    timing.to_csv(out/'tables/pitch_mapping_timing.csv',index=False,encoding='utf-8-sig')
    handoff=pd.read_csv(result/'tables/rq2_motion_handoff.csv',dtype={'game_pk':str})
    joined=handoff.merge(timing.drop(columns='game_pk'),on='video_id',how='left',validate='one_to_one')
    assert len(joined)==960 and not any('zone' in c for c in joined.columns)
    joined.to_csv(out/'tables/rq2_motion_timing_handoff.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(out/'time_map_native.npz',video_id=ids.astype(str),game_id=games.astype(str),
        template_frames=native,phase_axis=display,source_indices=indices,source_timestamp=absolute,
        detected_event_timestamp=detected,elapsed_ms=elapsed,normalized_progress=progress,
        template_linear_progress=linear,shape_deviation=warp)
    palette=plt.get_cmap('tab20')(np.linspace(0,1,30));idlookup={v:i for i,v in enumerate(ids)}
    group_names=['angles','trunk_wrist_xy','shoulder_speed_distance']
    for group,name in enumerate(group_names):
        fig,axes=plt.subplots(3,2,figsize=(13,9),sharey='row',layout='constrained')
        for row,j in enumerate(range(group*3,group*3+3)):
            for c,vid in zip(palette,examples):
                x,y,_=raw_examples[vid]
                axes[row,0].plot(x,y[:,j],color=c,alpha=.5,lw=.8)
                axes[row,1].plot(axis,aligned[idlookup[vid],:,j],color=c,alpha=.5,lw=.8)
            axes[row,0].axvline(0,color='#777777',ls=':',lw=.8)
            for x in [1,2,3]:axes[row,1].axvline(x,color='#777777',ls=':',lw=.8)
            axes[row,1].axvspan(2,3,color='#ffdfb7',alpha=.25)
            for ax in axes[row]:ax.grid(alpha=.15);ax.set_title(features[j].replace('_',' '),fontsize=11)
            axes[row,0].set_ylabel(units[j]);axes[row,1].set_xticks([1,2,3],['Template PKH','Template FS','Template BR*'])
        axes[-1,0].set_xlabel('Original seconds relative to detected PKH; no temporal warping')
        axes[-1,1].set_xlabel('DBA template-event phase axis; not actual seconds')
        fig.suptitle('Same 30 TRAIN pitches | original time (left) vs existing DBA (right)\nSame pitch colors and same source-window endpoints; raw panel retains skipped source frames\nWindow is bounded by mapped template PKH/BR*, not each pitch’s exact detected events',fontsize=12)
        fig.savefig(out/f'figures/raw_vs_dba_{name}.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,4.8),layout='constrained')
    mu=P['mean'][:,0];sd=P['total_sd'][:,0]
    axes[0].fill_between(display,mu-sd,mu+sd,color='#147e9b',alpha=.2)
    axes[0].plot(display,mu,color='#147e9b');axes[0].set_ylabel('Elapsed time from mapped template-PKH (ms)')
    axes[0].set_title('Actual arrival time | game-equal mean ± SD')
    axes[1].plot(display,np.sqrt(P['within_variance'][:,0]),label='Within-game RMS SD',color='#147e9b')
    axes[1].plot(display,np.sqrt(P['between_variance'][:,0]),label='SD of game means',color='#c06424')
    axes[1].set_title('Timing variance components');axes[1].set_ylabel('SD (ms)');axes[1].legend(frameon=False,fontsize=8)
    wm=W['mean'][:,0];ws=W['total_sd'][:,0]
    axes[2].fill_between(display,wm-ws,wm+ws,color='#6153a3',alpha=.2)
    axes[2].plot(display,wm,color='#6153a3');axes[2].axhline(0,color='#777777',ls=':')
    axes[2].set_title('Relative timing shape | mean ± SD');axes[2].set_ylabel('Normalized source progress − linear template-index progress')
    for ax in axes:
        ax.set_xticks([1,2,3],['PKH*','FS*','BR*']);ax.axvspan(2,3,color='#ffdfb7',alpha=.2);ax.grid(alpha=.15)
        ax.set_xlabel('Template-event phase display; not actual seconds')
    fig.suptitle('Time-map variability | same 960 pitches / 43 equally weighted games\nNative template positions only; fixed paths, SD not CI; FS→BR* exploratory',fontsize=12)
    fig.savefig(out/'figures/time_map_variation.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    for ax,ph,title in zip(axes,['pkh_fs','fs_br','pkh_br'],['PKH→FS','FS→BR* (exploratory)','PKH→BR*']):
        df=rec.loc[rec.phase.eq(ph)];sr=summary.loc[summary.phase.eq(ph)].iloc[0]
        xx=df.actual_detected_duration_ms;yy=df.dba_mapped_duration_ms
        ax.scatter(xx,yy,s=10,alpha=.18,color='#147e9b');mn=min(xx.min(),yy.min());mx=max(xx.max(),yy.max())
        ax.plot([mn,mx],[mn,mx],ls=':',color='#777777',label='Equal durations')
        ax.set_title(title);ax.set_xlabel('Detected-event duration (ms)');ax.set_ylabel('DBA-mapped boundary duration (ms)');ax.grid(alpha=.15)
        ax.text(.03,.97,f'Game-equal r={sr.game_equal_Pearson_r:.3f}\nMean difference={sr.mapped_minus_actual_mean_ms:+.1f} ms\nMAE={sr.game_equal_MAE_ms:.1f} ms',va='top',transform=ax.transAxes,fontsize=9)
    axes[0].legend(frameon=False,fontsize=8,loc='lower right')
    fig.suptitle('Same 960 pitches / 43 games | physical timestamp differences, two boundary definitions\nMapping differences are not ground-truth event errors; r is descriptive, not validation',fontsize=12)
    fig.savefig(out/'figures/duration_vs_time_map.png',dpi=160);plt.close(fig)
    for p in sources:assert sha(p)==hashes[str(p)]
    with np.load(out/'time_map_native.npz',allow_pickle=False) as z:
        for key in z.files:_=z[key]
        assert np.array_equal(z['source_timestamp'],absolute)
    checks=dict(fixed_same_960_train_pitches=True,fixed_existing_30_examples=True,
        exact_native_time_map_source_reconstruction=True,source_windows_match_raw_and_aligned=True,
        existing_interpolated_source_times_reproduced=True,game_equal_timing_moments_checked=True,
        boundary_duration_difference_identity_checked=True,no_DTW_or_event_refit=True,
        no_zone_columns_in_handoff=True,all_NPZ_keys_read_without_pickle=True,input_hashes_unchanged=True)
    (out/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    (out/'run_summary.json').write_text(json.dumps(dict(pitches=960,games=43,examples=30,
        template_native_frames=len(native),template_knots=anchors.tolist(),new_fit=False,
        normalization='elapsed since own mapped template PKH; shape removes mapped total PKH-BR duration',
        weights='equal game; equal pitch within game',source_hashes=hashes,script_sha256=sha(Path(__file__))),ensure_ascii=False,indent=2),encoding='utf-8')
    print(summary.to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis-dir',type=Path,required=True)
    p.add_argument('--delivery-dir',type=Path,required=True)
    p.add_argument('--split-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--timing-only',action='store_true',help='기존 RQ1 결과에 원래 시간과 time map 비교를 보완')
    p.add_argument('--rq1-result-dir',type=Path,help='--timing-only 입력: 기존 RQ1 결과 폴더')
    p.add_argument('--bootstrap',type=int,default=4000)
    p.add_argument('--seed',type=int,default=20261109)
    a=p.parse_args()
    if a.timing_only:
        if a.rq1_result_dir is None:p.error('--timing-only에는 --rq1-result-dir가 필요합니다.')
        return complete_timing(a)
    analysis=a.analysis_dir.resolve();delivery=a.delivery_dir.resolve()
    sys.path.insert(0,str(analysis))
    from compare_event_dba import sample_without_bridging
    from summarize_reference_sensitivity import equal_game_profile
    from summarize_rq1_profiles import sha
    run=delivery/'data/runs/gerrit_cole_v2';base=analysis/'GerritCole_RQ1_train_dba_20261108'
    old=analysis/'GerritCole_RQ1_event_intervals_20261109'
    comparison=analysis/'GerritCole_RQ1_event_comparison_20261108'
    out=a.output_dir.resolve()
    if out.exists() or out==delivery or delivery in out.parents:
        raise ValueError('전달본 밖의 새 결과 폴더를 지정하세요.')
    if a.bootstrap<1000: raise ValueError('이 실행은 bootstrap 1000회 이상으로 설정하세요.')
    inputs=[run/'features/features_ts.npz',run/'features/features_ts_nosmooth.npz',run/'s4_events.csv',
        run/'features/feature_dictionary.csv',run/'feature_validation/feature_screening.csv',
        run/'feature_validation/must_keep_features.csv',base/'dba_path.npz',base/'time_map.npz',base/'templates.npz',
        comparison/'tables/sample_eligibility.csv',a.split_dir/'split_manifest_v1.csv',
        old/'tables/included_durations_and_weights.csv',old/'tables/duration_summary.csv',
        delivery/'docs/decisions/D03_dba_template.md',delivery/'docs/decisions/D04_alignment_comparison.md',
        delivery/'docs/decisions/D07_timing_resolution_and_smoothing.md',delivery/'docs/feature_validation_ko.md',
        analysis/'compare_event_dba.py',analysis/'summarize_reference_sensitivity.py']
    hashes={str(x):sha(x) for x in inputs}
    split=pd.read_csv(a.split_dir/'split_manifest_v1.csv',dtype=str)
    assert split.video_id.is_unique and split.pitch_uid.is_unique
    assert split.groupby('game_pk').split.nunique().eq(1).all()
    train=split.loc[split.split.eq('train')].set_index('video_id')
    eligibility=pd.read_csv(comparison/'tables/sample_eligibility.csv',dtype={'game_pk':str})
    flag=lambda s:s.astype(str).str.lower().eq('true')
    ids=sorted(eligibility.loc[flag(eligibility.common_comparison_sample),'video_id'])
    assert set(eligibility.video_id)==set(train.index) and len(ids)==960
    events=pd.read_csv(run/'s4_events.csv',dtype={'game_id':str}).set_index('video_id')
    games=train.loc[ids,'game_pk'].to_numpy(dtype=str);ug=np.array(sorted(set(games)))
    assert len(ug)==43 and np.array_equal(games,events.loc[ids,'game_id'].to_numpy(dtype=str))
    assert np.array_equal(train.loc[ids,'pitch_uid'].to_numpy(),events.loc[ids,'pitch_uid'].to_numpy())
    with np.load(base/'templates.npz',allow_pickle=False) as z:
        knots=dict(zip(z['event_names'].tolist(),z['events_0'].astype(int)))
        members=set(z['members_0'].astype(str))
    assert members<=set(train.index) and len(members)==1013
    k=np.array([knots[n] for n in ['pkh','fs','br']]);assert (np.diff(k)>0).all()
    axis=np.linspace(1,3,61);target_template=np.interp(axis,[1,2,3],k)
    registry=pd.read_csv(run/'features/feature_dictionary.csv').set_index('name')
    assert registry.index.is_unique and set(FOCUS)<=set(registry.index)
    units=registry.loc[FOCUS,'unit'].tolist()
    arrays={m:[] for m in ['DBA','Event','DBA_nosmooth']};masks={};interps=[];source_times=[];anchor_rows=[]
    with np.load(run/'features/features_ts.npz',allow_pickle=False) as f, \
         np.load(run/'features/features_ts_nosmooth.npz',allow_pickle=False) as ns, \
         np.load(base/'dba_path.npz',allow_pickle=False) as paths, \
         np.load(base/'time_map.npz',allow_pickle=False) as tm:
        assert np.array_equal(f['video_id'],ns['video_id']) and np.array_equal(f['length'],ns['length'])
        assert np.array_equal(f['feature_names'],ns['feature_names'])
        assert np.array_equal(paths['video_id'],tm['video_id']) and np.array_equal(paths['length'],tm['length'])
        off=np.r_[0,np.cumsum(f['length'])];poff=np.r_[0,np.cumsum(paths['length'])]
        lookup={str(v):i for i,v in enumerate(f['video_id'])};plook={str(v):i for i,v in enumerate(paths['video_id'])}
        cols=[f['feature_names'].tolist().index(n) for n in FOCUS]
        X=f['X'][:,cols];V=f['valid_mask'][:,cols]&np.isfinite(X);I=f['interp_mask'][:,cols]
        NX=ns['X'][:,cols];NV=np.isfinite(NX);ts=f['timestamps_sec']
        assert np.array_equal(f['valid_mask'][:,cols],np.isfinite(X))
        for vid in ids:
            i=lookup[vid];lo,hi=map(int,off[i:i+2]);j=plook[vid];path=paths['path'][poff[j]:poff[j+1]].astype(int)
            t=ts[lo:hi];e=events.loc[vid]
            assert np.all(np.diff(t)>0) and path.min()>=0 and path.max()<len(t)
            assert (np.diff(path)>=0).all() and (np.diff(path)<=3).all() and k[-1]<len(path)
            assert np.array_equal(t[path],tm['time_at_template'][poff[j]:poff[j+1]])
            ix=np.array([e[n+'_idx'] for n in ['pkh','fs','br']],int)
            assert 0<=ix[0]<ix[1]<ix[2]<len(t)
            assert path[0]<=ix[0] and ix[-1]<=path[-1]
            q=np.interp(axis,[1,2,3],t[ix])
            dy,dv,di=sample_without_bridging(np.arange(len(path)),X[lo+path],V[lo+path],I[lo+path],target_template)
            ey,ev,_=sample_without_bridging(t,X[lo:hi],V[lo:hi],I[lo:hi],q)
            ny,nv,_=sample_without_bridging(np.arange(len(path)),NX[lo+path],NV[lo+path],np.zeros_like(NV[lo+path]),target_template)
            assert np.allclose(ey[::30],np.where(V[lo+ix],X[lo+ix],np.nan),equal_nan=True)
            assert np.allclose(q[::30],t[ix])
            assert np.array_equal(np.isfinite(dy),dv) and np.array_equal(np.isfinite(ey),ev) and np.array_equal(np.isfinite(ny),nv)
            assert np.allclose(dy[::30],np.where(V[lo+path[k]],X[lo+path[k]],np.nan),equal_nan=True)
            arrays['DBA'].append(dy);arrays['Event'].append(ey);arrays['DBA_nosmooth'].append(ny)
            interps.append(di);source_times.append(np.interp(target_template,np.arange(len(path)),t[path]))
            for name,idx,ref in zip(['pkh','fs','br'],ix,k):
                anchor_rows.append(dict(video_id=vid,game_pk=e.game_id,event=name,
                    mapped_minus_detected_ms=float(1000*(t[path[ref]]-t[idx])),
                    detected_event_inside_path=True))
    arrays={m:np.stack(y) for m,y in arrays.items()};IP=np.stack(interps);Y=arrays['DBA']
    P=equal_game_profile(Y,games)
    # 시점별 경기 균등 가중치를 별도 구성해 총 평균·분산을 검산한다.
    W=np.zeros_like(Y);gm=[];gv=[];gn=[]
    for game in ug:
        sel=games==game;Z=Y[sel];n=np.isfinite(Z).sum(axis=0)
        mean=np.divide(np.nansum(Z,axis=0),n,out=np.full(n.shape,np.nan),where=n>0)
        var=np.divide(np.nansum((Z-mean)**2,axis=0),n,out=np.full(n.shape,np.nan),where=n>0)
        gm.append(mean);gv.append(var);gn.append(n)
        W[sel]=np.divide(np.isfinite(Z),n*P['n_game'],out=np.zeros_like(Z),where=n*P['n_game']>0)
    GM=np.stack(gm);GV=np.stack(gv);GN=np.stack(gn)
    assert np.allclose(W.sum(axis=0),1)
    assert np.allclose(np.nansum(W*Y,axis=0),P['mean'],atol=1e-10)
    assert np.allclose(np.nansum(W*(Y-P['mean'])**2,axis=0),P['total_sd']**2,atol=1e-9)
    out.mkdir(parents=True);(out/'tables').mkdir();(out/'figures').mkdir()
    summary=[];profiles=[];game_profiles=[]
    for j,f in enumerate(FOCUS):
        for index,x in enumerate(axis):
            profiles.append(dict(feature=f,unit=units[j],phase_axis=float(x),
                **{key:float(v[index,j]) for key,v in P.items()},pitch_equal_mean=float(np.nanmean(Y[:,index,j])),
                pitch_equal_SD=float(np.nanstd(Y[:,index,j],ddof=0)),
                interpolation_percent_of_valid=float(100*IP[:,index,j].sum()/max(1,np.isfinite(Y[:,index,j]).sum()))))
        for phase,sl in PHASES.items():
            summary.append(dict(feature=f,unit=units[j],phase=phase,
                RMS_total_SD=float(np.sqrt(np.nanmean(P['total_sd'][sl,j]**2))),
                within_game_RMS_SD=float(np.sqrt(np.nanmean(P['within_variance'][sl,j]))),
                between_game_RMS_SD=float(np.sqrt(np.nanmean(P['between_variance'][sl,j]))),
                min_n_pitch=int(P['n_pitch'][sl,j].min()),min_n_game=int(P['n_game'][sl,j].min()),
                includes_exploratory_BR_proxy_phase=phase!='pkh_to_fs'))
        for gi,g in enumerate(ug):
            for phase,sl in PHASES.items():
                game_profiles.append(dict(game_pk=g,feature=f,phase=phase,
                    within_RMS_SD=float(np.sqrt(np.nanmean(GV[gi,sl,j]))),
                    mean_feature=float(np.nanmean(GM[gi,sl,j])),min_n_pitch=int(GN[gi,sl,j].min())))
    pd.DataFrame(profiles).to_csv(out/'tables/dba_profiles.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(summary).to_csv(out/'tables/phase_variation.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(game_profiles).to_csv(out/'tables/game_phase_variation.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(anchor_rows).to_csv(out/'tables/event_correspondence.csv',index=False,encoding='utf-8-sig')
    # 단계 비교는 모든 방법에 유효한 같은 점/투구를 쓰고 경기별 짝을 보존한다.
    shared=np.logical_and.reduce([np.isfinite(z) for z in arrays.values()])
    compareP={m:equal_game_profile(np.where(shared,z,np.nan),games) for m,z in arrays.items()}
    rng=np.random.default_rng(a.seed);bootstrap_counts=rng.multinomial(len(ug),np.ones(len(ug))/len(ug),size=a.bootstrap)
    comparisons=[];sensitivity=[];game_metrics={}
    for method,z in arrays.items():
        gmetrics=[]
        for g in ug:
            mask=games==g;zz=np.where(shared[mask],z[mask],np.nan);n=np.isfinite(zz).sum(axis=0)
            mean=np.divide(np.nansum(zz,axis=0),n,out=np.full(n.shape,np.nan),where=n>0)
            var=np.divide(np.nansum((zz-mean)**2,axis=0),n,out=np.full(n.shape,np.nan),where=n>0)
            var=np.where(n>=2,var,np.nan)
            gmetrics.append(np.stack([np.sqrt(np.nanmean(var[sl],axis=0)) for sl in [slice(0,30),slice(30,60)]]))
        game_metrics[method]=np.stack(gmetrics)
        for j,f in enumerate(FOCUS):
            diff=game_metrics[method][:,1,j]-game_metrics[method][:,0,j];ok=np.isfinite(diff)
            assert ok.all()  # 이번 표본은 43경기 모두 짝지은 추정이 가능해야 한다.
            draws=bootstrap_counts@diff/len(ug);ci=np.quantile(draws,[.025,.975])
            comparisons.append(dict(method=method,feature=f,unit=units[j],paired_games=len(diff),
                contrast='FS_BRproxy_minus_PKH_FS_mean_game_within_RMS_SD',
                estimate=float(diff.mean()),CI_low=float(ci[0]),CI_high=float(ci[1]),
                bootstrap_replicates=a.bootstrap,exploratory=True,simultaneous_interval=False,
                template_refitted_in_bootstrap=False))
            for ph,sl in list(PHASES.items())[:2]:
                pp=compareP[method];b=compareP['DBA'];r=float(np.sqrt(np.nanmean(pp['total_sd'][sl,j]**2)))
                br=float(np.sqrt(np.nanmean(b['total_sd'][sl,j]**2)))
                sensitivity.append(dict(method=method,feature=f,unit=units[j],phase=ph,
                    RMS_total_SD=r,percent_change_vs_DBA=100*(r/br-1),
                    min_paired_pitches=int(pp['n_pitch'][sl,j].min()),min_paired_games=int(pp['n_game'][sl,j].min())))
    pd.DataFrame(comparisons).to_csv(out/'tables/exploratory_game_bootstrap_contrasts.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(sensitivity).to_csv(out/'tables/matched_method_sensitivity.csv',index=False,encoding='utf-8-sig')
    # RQ2 전달용 편차: 같은 단위·같은 특징 안에서만 계산하며 label을 읽지 않는다.
    deviations=[];gamemap={g:i for i,g in enumerate(ug)}
    for i,vid in enumerate(ids):
        gi=gamemap[games[i]]
        for j,f in enumerate(FOCUS):
            for ph,sl in PHASES.items():
                d=Y[i,sl,j]-P['mean'][sl,j];w=Y[i,sl,j]-GM[gi,sl,j];n=int(np.isfinite(d).sum())
                deviations.append(dict(video_id=vid,pitch_uid=train.loc[vid,'pitch_uid'],game_pk=games[i],
                    feature=f,unit=units[j],phase=ph,valid_points=n,total_points=len(d),
                    signed_mean_deviation=float(np.nanmean(d)) if n else np.nan,
                    RMSE_to_game_equal_mean=float(np.sqrt(np.nanmean(d*d))) if n else np.nan,
                    within_game_signed_mean=float(np.nanmean(w)) if n else np.nan,
                    within_game_RMSE=float(np.sqrt(np.nanmean(w*w))) if n else np.nan,
                    reference_includes_self=True,alignment='train_DBA_full_interval',
                    BR_proxy_phase_included=ph!='pkh_to_fs'))
    dev=pd.DataFrame(deviations);dev.to_csv(out/'tables/pitch_feature_deviations.csv',index=False,encoding='utf-8-sig')
    # 시점별 중심화 항등식 검산. 자기 투구가 포함된 기술적 기준이므로 독립 예측 성능이 아니다.
    assert np.allclose(np.nansum(W*(Y-P['mean']),axis=0),0,atol=1e-10)
    for gi,g in enumerate(ug):assert np.allclose(np.nanmean(Y[games==g]-GM[gi],axis=0),0,atol=1e-10,equal_nan=False)
    durations=pd.read_csv(old/'tables/included_durations_and_weights.csv',dtype={'game_pk':str})
    assert set(durations.video_id)<=set(train.index)
    timing=[]
    for phase,df in durations.groupby('interval'):
        game_means=df.groupby('game_pk').duration_ms.mean();mu=float(game_means.mean())
        assert np.isclose(np.dot(df.equal_game_pitch_weight,df.duration_ms),mu)
        for row in df.itertuples():
            timing.append(dict(video_id=row.video_id,game_pk=row.game_pk,interval=phase,duration_ms=row.duration_ms,
                deviation_from_game_equal_mean_ms=row.duration_ms-mu,
                within_game_deviation_ms=row.duration_ms-game_means.loc[row.game_pk],
                interval_pitches=len(df),interval_games=len(game_means)))
    time_df=pd.DataFrame(timing);time_df.to_csv(out/'tables/pitch_timing_deviations.csv',index=False,encoding='utf-8-sig')
    cols=['signed_mean_deviation','RMSE_to_game_equal_mean','within_game_signed_mean','within_game_RMSE','valid_points','total_points']
    wide=dev.loc[dev.phase.ne('pkh_to_br_proxy')].pivot(index='video_id',columns=['feature','phase'],values=cols)
    wide.columns=['__'.join(c) for c in wide.columns];wide=wide.reindex(ids)
    tw=time_df.pivot(index='video_id',columns='interval',values=['duration_ms','deviation_from_game_equal_mean_ms','within_game_deviation_ms'])
    tw.columns=['__'.join(c).replace('->','_to_') for c in tw.columns]
    meta=train.loc[ids,['pitch_uid','game_pk','season']].copy();meta['split']='train';meta['rq1_cohort']='common_DBA_event_960'
    wide=meta.join(wide).join(tw)
    qc=events.loc[ids,['fs_method','br_definition']];wide=wide.join(qc)
    assert len(wide)==960 and wide.index.is_unique and not any('zone' in c for c in wide.columns)
    wide.to_csv(out/'tables/rq2_motion_handoff.csv',encoding='utf-8-sig')
    selection=registry.loc[FOCUS].reset_index()
    selection['rq1_role']=['descriptive_geometry']*7+['exploratory_derivative','descriptive_geometry']
    selection['selection_basis']=['Teammate D04 focus set']*8+['Previously reviewed RQ1 three-feature pilot']
    selection['main_window']='template PKH to BRproxy; no physical release claim'
    selection.to_csv(out/'tables/feature_scope.csv',index=False,encoding='utf-8-sig')
    pd.read_csv(run/'feature_validation/must_keep_features.csv').to_csv(out/'tables/received_must_keep_reference.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(out/'rq1_arrays.npz',video_id=np.asarray(ids,dtype=str),game_id=games.astype(str),feature_names=np.asarray(FOCUS,dtype=str),
        units=np.asarray(units,dtype=str),phase_axis=axis,DBA_X=Y,Event_X=arrays['Event'],DBA_nosmooth_X=arrays['DBA_nosmooth'],
        valid_mask=np.isfinite(Y),interpolation_involved=IP,source_time=np.stack(source_times),matched_valid=shared,
        game_names=ug,game_mean=GM,game_variance=GV,game_counts=GN,bootstrap_game_counts=bootstrap_counts)
    # 그림: 특징별 단위와 n을 유지한다. 마지막 구간은 탐색 배경으로 표시한다.
    fig,axs=plt.subplots(3,3,figsize=(15,11),layout='constrained')
    for j,ax in enumerate(axs.flat):
        mu=P['mean'][:,j];sd=P['total_sd'][:,j];color='#147e9b' if j<4 else '#6153a3'
        ax.axvspan(2,3,color='#ffdfb7',alpha=.3);ax.fill_between(axis,mu-sd,mu+sd,color=color,alpha=.2)
        ax.plot(axis,mu,color=color,lw=1.8);ax.plot(axis,np.nanmean(Y[:,:,j],axis=0),ls='--',color='#555555',lw=.8)
        ax.set_title(TITLES[j]+(' | exploratory' if j==7 else ''),fontsize=11)
        ax.set_ylabel(units[j]);ax.set_xticks([1,2,3],['PKH*','FS*','BR*']);ax.grid(alpha=.15)
        ax.text(.98,.04,f'n={int(P["n_pitch"][:,j].min())}–{int(P["n_pitch"][:,j].max())}; games={int(P["n_game"][:,j].min())}–{int(P["n_game"][:,j].max())}',ha='right',transform=ax.transAxes,fontsize=8)
    fig.suptitle('RQ1 | 960 train pitches / 43 games | received-function train DBA\nGame-equal mean ± population SD, not CI | dashed: pitch-equal mean\n*Template-event phase axis, not actual seconds; shaded FS→BR* is exploratory',fontsize=13)
    fig.savefig(out/'figures/rq1_dba_mean_sd.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(3,3,figsize=(15,10),layout='constrained')
    for j,ax in enumerate(axs.flat):
        ax.axvspan(2,3,color='#ffdfb7',alpha=.3)
        ax.plot(axis,np.sqrt(P['within_variance'][:,j]),label='Within-game RMS SD',color='#147e9b')
        ax.plot(axis,np.sqrt(P['between_variance'][:,j]),label='SD of game means',color='#c06424')
        ax.set_title(TITLES[j],fontsize=11);ax.set_ylabel(units[j]);ax.set_xticks([1,2,3],['PKH*','FS*','BR*']);ax.grid(alpha=.15)
    axs[0,0].legend(fontsize=8,frameon=False)
    fig.suptitle('RQ1 variance components | equal game weight | 960 pitches / 43 games\nTotal variance = within-game + between-game; SDs do not add | FS→BR* exploratory',fontsize=13)
    fig.savefig(out/'figures/rq1_variance_components.png',dpi=160);plt.close(fig)
    cdf=pd.DataFrame(comparisons);sdf=pd.DataFrame(sensitivity)
    unique_units=list(dict.fromkeys(units));fig,axes=plt.subplots(1,len(unique_units),figsize=(15,5.8),layout='constrained')
    for ax,unit in zip(np.atleast_1d(axes),unique_units):
        fs=[f for f,u in zip(FOCUS,units) if u==unit]
        for mi,(method,color) in enumerate([('DBA','#147e9b'),('Event','#c06424'),('DBA_nosmooth','#6153a3')]):
            dd=cdf.loc[cdf.method.eq(method)].set_index('feature').loc[fs];yy=np.arange(len(fs))+(mi-1)*.17
            ax.errorbar(dd.estimate,yy,xerr=np.stack([dd.estimate-dd.CI_low,dd.CI_high-dd.estimate]),fmt='o',color=color,label=method,ms=4,capsize=2)
        ax.axvline(0,color='#777777',lw=.8);ax.set_yticks(range(len(fs)),[TITLES[FOCUS.index(f)] for f in fs],fontsize=9)
        ax.set_xlabel('Mean paired game difference ('+unit+')');ax.grid(axis='x',alpha=.2)
    np.atleast_1d(axes)[0].legend(frameon=False,fontsize=8)
    fig.suptitle(f'Exploratory contrast: FS→BR* minus PKH→FS within-game RMS SD\n{a.bootstrap:,} game-bootstrap replicates; marginal 95% intervals, fixed templates/events\nPost-EDA comparisons; no confirmatory significance claim',fontsize=12)
    fig.savefig(out/'figures/rq1_exploratory_contrasts.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(15,10),layout='constrained')
    for j,ax in enumerate(axes.flat):
        for method,color in [('DBA','#147e9b'),('Event','#c06424'),('DBA_nosmooth','#6153a3')]:ax.plot(axis,compareP[method]['total_sd'][:,j],label=method,color=color,lw=1.5)
        ax.axvspan(2,3,color='#ffdfb7',alpha=.3);ax.set_title(TITLES[j],fontsize=11);ax.set_ylabel('SD ('+units[j]+')')
        ax.set_xticks([1,2,3],['PKH*','FS*','BR*']);ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8,frameon=False)
    fig.suptitle('RQ1 condition sensitivity | same 960 pitches, pointwise jointly valid values\nDBA vs Event alignment; smoothed vs nosmooth on fixed DBA paths\nTemplate/individual event correspondence differs; shaded phase exploratory',fontsize=12)
    fig.savefig(out/'figures/rq1_method_sensitivity.png',dpi=160);plt.close(fig)
    with np.load(out/'rq1_arrays.npz',allow_pickle=False) as z:
        for key in z.files:_=z[key]
        assert np.allclose(z['DBA_X'],Y,equal_nan=True)
    # 기존 세 특징의 DBA late-window 배열과 정확히 연결되는지 확인한다.
    with np.load(analysis/'GerritCole_RQ1_reference_sensitivity_20261108/comparison_arrays.npz',allow_pickle=False) as z:
        order=[z['video_id'].tolist().index(v) for v in ids]
        focus=[FOCUS.index(f) for f in z['feature_names'].tolist()]
        assert np.allclose(Y[:,:,focus],z['shortest_X'][order,30:,:],equal_nan=True)
    for path in inputs:assert sha(path)==hashes[str(path)]
    checks=dict(train_ids_and_game_split=True,only_train_template_members=True,source_time_maps_verified=True,
        event_and_template_anchors_checked=True,weighted_mean_variance_independently_checked=True,
        residual_centering_identity_checked=True,paired_game_bootstrap_43_games=True,bootstrap_counts_sum=np.all(bootstrap_counts.sum(axis=1)==43).item(),
        existing_three_feature_DBA_reproduced=True,all_arrays_no_pickle=True,input_hashes_unchanged=True,
        no_new_DTW_or_preprocessing=True,no_zone_relationship_test=True)
    (out/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    report=dict(status='selected_feature_RQ1_train_descriptive_and_exploratory_analysis',pitches=960,games=43,features=FOCUS,
        feature_units=units,primary_alignment='existing_train_DBA_101point_template',window='template PKH to BRproxy',
        early_motion='reuse prior event-aligned onset-PKH descriptive result; not recovered by DBA',
        phase_axis='equal-width template event phase display, not seconds',bootstrap=a.bootstrap,seed=a.seed,
        bootstrap_templates_events_fixed=True,bootstrap_confidence_intervals_marginal_not_simultaneous=True,
        references_include_self=True,RQ2_analysis_executed=False,RQ3_inputs_ready=False,
        source_hashes=hashes,script_sha256=sha(Path(__file__)))
    (out/'run_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).loc[lambda d:d.phase.ne('pkh_to_br_proxy')].to_string(index=False))
    print(cdf.loc[cdf.method.eq('DBA'),['feature','estimate','CI_low','CI_high']].to_string(index=False))
    print('Saved',str(out))


if __name__=='__main__':main()
