"""기존 이벤트의 입력 품질과 ±1행 경계 민감도를 train 안에서 점검한다."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_event_dba import sample_without_bridging,FEATURES,EVENTS
from summarize_reference_sensitivity import equal_game_profile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alignment-dir',type=Path,required=True)
    p.add_argument('--event-comparison-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();out=a.output_dir.resolve()
    if out.exists():raise FileExistsError('기존 결과를 보존합니다. 새 출력 폴더를 지정하세요.')
    original=json.loads((a.alignment_dir/'run_summary.json').read_text(encoding='utf-8'))
    run=Path(original['source_delivery'])/'data/runs/gerrit_cole_v2'
    cohort=pd.read_csv(a.event_comparison_dir/'tables/sample_eligibility.csv',dtype={'video_id':str,'game_pk':str})
    train=pd.read_csv(Path(original['split_dir'])/'train_manifest_v1.csv',dtype=str)
    assert set(cohort.video_id)==set(train.video_id) and cohort.video_id.is_unique
    events=pd.read_csv(run/'s4_events.csv',dtype={'game_id':str}).set_index('video_id')
    event_ids=sorted(cohort.loc[cohort.event_qc_ok,'video_id'])
    game=events.loc[event_ids,'game_id'].to_numpy();fixed960=set(cohort.loc[cohort.common_comparison_sample,'video_id'])
    grid=np.linspace(0,3,91);variants=[f'{e}_{s:+d}' for e in EVENTS for s in [-1,1]]
    support=[];duration_rows=[];event_method_rows=[];perturb_rows=[]
    base=[];shifted={v:[] for v in variants};variant_ok={v:[] for v in variants}
    with np.load(run/'pose.npz',allow_pickle=False) as pose,np.load(run/'features/features_ts.npz',allow_pickle=False) as f:
        assert np.array_equal(pose['video_id'],f['video_id']) and np.array_equal(pose['length'],f['length'])
        offset=np.r_[0,np.cumsum(pose['length'])];lookup={str(v):i for i,v in enumerate(pose['video_id'])}
        joint=pose['joint_names'].tolist();req={'onset':['lead_hip','back_hip','lead_knee'],
             'pkh':['lead_hip','back_hip','lead_knee'],'fs':['lead_ankle'],'br':['throw_wrist']}
        ts=pose['timestamps_sec'];frames=pose['frame_indices'];valid=pose['valid'];interp=pose['interpolated'];conf=pose['kp_conf']
        assert np.array_equal(ts,f['timestamps_sec'])
        cols=[f['feature_names'].tolist().index(n) for n in FEATURES]
        X=f['X'][:,cols];fgood=f['valid_mask'][:,cols]&np.isfinite(X);fim=f['interp_mask'][:,cols]
        for r in train.itertuples():
            vid=r.video_id;row=events.loc[vid];i=lookup[vid];lo,hi=int(offset[i]),int(offset[i+1]);n=hi-lo
            for event in EVENTS:
                idx=row[event+'_idx'];available=bool(np.isfinite(idx) and 0<=idx<n)
                rec={'video_id':vid,'game_pk':r.game_pk,'event':event,'available':available,
                     'event_qc_cohort':vid in event_ids,'fixed960_cohort':vid in fixed960}
                if available:
                    idx=int(idx);js=[joint.index(j) for j in req[event]];w=np.arange(max(0,idx-1),min(n,idx+2))+lo
                    cf=conf[np.ix_(w,js)].astype(float);vv=valid[np.ix_(w,js)];ip=interp[np.ix_(w,js)]
                    rec.update({'index':idx,'timestamp_sec':float(ts[lo+idx]),
                                'timestamp_record_error_ms':float((row['t_'+event]-ts[lo+idx])*1000),
                                'frame_record_matches':bool(row[event+'_frame']==frames[lo+idx]),
                                'required_joints':','.join(req[event]),'window_rows':len(w),
                                'all_required_valid_in_window':bool(vv.all()),'any_interpolated_in_window':bool(ip.any()),
                                'any_low_confidence_in_window':bool((cf<.3).any()),
                                'any_missing_confidence_in_window':bool((~np.isfinite(cf)).any()),
                                'min_confidence_in_window':float(np.nanmin(cf)) if np.isfinite(cf).any() else np.nan})
                    assert abs(rec['timestamp_record_error_ms'])<=.051
                    assert rec['frame_record_matches']
                support.append(rec)
        for vid in event_ids:
            row=events.loc[vid];i=lookup[vid];lo,hi=int(offset[i]),int(offset[i+1]);t=ts[lo:hi]
            ix=np.array([row[e+'_idx'] for e in EVENTS],int)
            assert (np.diff(ix)>0).all()
            et=t[ix];y,_,_=sample_without_bridging(t,X[lo:hi],fgood[lo:hi],fim[lo:hi],np.interp(grid,range(4),et))
            base.append(y)
            for ph in range(3):duration_rows.append({'video_id':vid,'game_pk':row.game_id,'phase':EVENTS[ph]+'->'+EVENTS[ph+1],
                                                    'duration_ms':float((et[ph+1]-et[ph])*1000),
                                                    'row_intervals':int(ix[ph+1]-ix[ph])})
            event_method_rows.append({'video_id':vid,'game_pk':row.game_id,'fs_method':row.fs_method,'br_definition':row.br_definition})
            for j,event in enumerate(EVENTS):
                for step in [-1,1]:
                    name=f'{event}_{step:+d}';pert=ix.copy();pert[j]+=step
                    ok=bool((pert>=0).all() and (pert<len(t)).all() and (np.diff(pert)>0).all())
                    variant_ok[name].append(ok)
                    if ok:
                        qq=np.interp(grid,range(4),t[pert])
                        yy,_,_=sample_without_bridging(t,X[lo:hi],fgood[lo:hi],fim[lo:hi],qq)
                        delta_ms=float((t[pert[j]]-t[ix[j]])*1000)
                    else:yy=np.full(y.shape,np.nan);delta_ms=np.nan
                    shifted[name].append(yy)
                    perturb_rows.append({'video_id':vid,'variant':name,'ordered_and_in_bounds':ok,'moved_time_ms':delta_ms})
    Y=np.stack(base);Z={k:np.stack(v) for k,v in shifted.items()};ok_all=np.logical_and.reduce([np.array(v) for v in variant_ok.values()])
    if not ok_all.any():raise ValueError('모든 민감도 변형에 공통인 투구가 없습니다. 기준을 완화하지 않습니다.')
    P=equal_game_profile(Y[ok_all],game[ok_all]);P970=equal_game_profile(Y,game)
    prof={k:equal_game_profile(v[ok_all],game[ok_all]) for k,v in Z.items()}
    phase_sensitivity=[];pitch_sensitivity=[]
    for name in variants:
        diff=Z[name][ok_all]-Y[ok_all]
        for j,feature in enumerate(FEATURES):
            for ph in range(3):
                sl=slice(ph*30,(ph+1)*30);D=diff[:,sl,j]
                count=np.isfinite(D).sum(axis=1)
                mse=np.divide(np.nansum(D**2,axis=1),count,out=np.full(len(count),np.nan),where=count>0)
                rmse=np.sqrt(mse);baseline_sd=float(np.sqrt(np.nanmean(P['total_sd'][sl,j]**2)))
                med=float(np.nanmedian(rmse));p95=float(np.nanquantile(rmse,.95))
                phase_sensitivity.append({'variant':name,'feature':feature,'phase':EVENTS[ph]+'->'+EVENTS[ph+1],
                                          'paired_pitches':int(ok_all.sum()),'paired_games':len(set(game[ok_all])),
                                          'median_pitch_RMSE':med,'p95_pitch_RMSE':p95,
                                          'baseline_game_equal_RMS_SD':baseline_sd,
                                          'median_RMSE_over_baseline_SD':med/baseline_sd if baseline_sd>0 else np.nan,
                                          'perturbed_game_equal_RMS_SD':float(np.sqrt(np.nanmean(prof[name]['total_sd'][sl,j]**2)))})
                for vid,value in zip(np.array(event_ids)[ok_all],rmse):
                    pitch_sensitivity.append({'video_id':vid,'variant':name,'feature':feature,'phase':EVENTS[ph]+'->'+EVENTS[ph+1],'RMSE':value})
    out.mkdir(parents=True);(out/'tables').mkdir();(out/'figures').mkdir()
    sup=pd.DataFrame(support);dur=pd.DataFrame(duration_rows);sens=pd.DataFrame(phase_sensitivity)
    sup.to_csv(out/'tables/event_input_support.csv',index=False,encoding='utf-8-sig')
    dur.to_csv(out/'tables/event_phase_durations.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(event_method_rows).to_csv(out/'tables/event_methods.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(perturb_rows).to_csv(out/'tables/event_shift_feasibility.csv',index=False,encoding='utf-8-sig')
    sens.to_csv(out/'tables/phase_shift_sensitivity.csv',index=False,encoding='utf-8-sig')
    pitchsens=pd.DataFrame(pitch_sensitivity);pitchsens.to_csv(out/'tables/pitch_shift_sensitivity.csv',index=False,encoding='utf-8-sig')
    aggregate=[]
    for cohort_name,mask in [('train_available',sup.available),('event_QC',sup.available&sup.event_qc_cohort),('fixed960',sup.available&sup.fixed960_cohort)]:
        for event,g in sup.loc[mask].groupby('event',sort=False):
            aggregate.append({'cohort':cohort_name,'event':event,'n':len(g),
                              'all_valid_percent':100*g.all_required_valid_in_window.astype(bool).mean(),
                              'any_interpolated_percent':100*g.any_interpolated_in_window.astype(bool).mean(),
                              'any_low_confidence_percent':100*g.any_low_confidence_in_window.astype(bool).mean(),
                              'any_missing_confidence_percent':100*g.any_missing_confidence_in_window.astype(bool).mean(),
                              'median_min_confidence':g.min_confidence_in_window.median()})
    agg=pd.DataFrame(aggregate);agg.to_csv(out/'tables/event_support_summary.csv',index=False,encoding='utf-8-sig')
    # 검토용 사례는 민감도 상위 각 이벤트1개와 신뢰도 최하위 각 이벤트1개. 정답을 판정한 목록은 아님.
    review=[]
    for event in EVENTS:
        q=pitchsens.loc[pitchsens.variant.str.startswith(event+'_')].sort_values(['RMSE','video_id'],ascending=[False,True])
        if len(q):review.append({'video_id':q.iloc[0].video_id,'event':event,'reason':'largest_boundary_shift_RMSE_across_candidate_features'})
        q=sup.loc[sup.event_qc_cohort&sup.event.eq(event)&sup.available].sort_values(['min_confidence_in_window','video_id'])
        if len(q):review.append({'video_id':q.iloc[0].video_id,'event':event,'reason':'lowest_required_joint_confidence_in_nearby_window'})
    pd.DataFrame(review).drop_duplicates().to_csv(out/'tables/manual_review_candidates.csv',index=False,encoding='utf-8-sig')
    profile=[]
    for name,pp in [('baseline_all_event_QC',P970),('baseline_paired_shift_cohort',P),*prof.items()]:
        for fi,feature in enumerate(FEATURES):
            for k,x in enumerate(grid):profile.append({'variant':name,'feature':feature,'phase_axis':x,
                                                      **{n:float(v[k,fi]) for n,v in pp.items()}})
    pd.DataFrame(profile).to_csv(out/'tables/game_equal_profiles.csv',index=False,encoding='utf-8-sig')
    fig,axs=plt.subplots(3,1,figsize=(11,9),sharex=True,layout='constrained')
    for j,feature in enumerate(FEATURES):
        all_sd=np.stack([pp['total_sd'][:,j] for pp in prof.values()])
        axs[j].fill_between(grid,np.nanmin(all_sd,axis=0),np.nanmax(all_sd,axis=0),color='#8cb7cd',alpha=.5,label='Range over eight one-event shifts')
        axs[j].plot(grid,P['total_sd'][:,j],color='#164d6b',lw=1.5,label='Original event alignment (paired cohort)')
        for x in range(4):axs[j].axvline(x,ls=':',lw=.8,color='#777777')
        axs[j].set_title(feature.replace('_',' '));axs[j].set_ylabel('SD (degrees)' if j<2 else 'SD (torso-length units)');axs[j].grid(alpha=.15)
    axs[0].legend(frameon=False);axs[-1].set_xticks(range(4),['Onset','PKH','FS','BR*'])
    axs[-1].set_xlabel('Event phase axis; not actual seconds. Band is a sensitivity range, not a confidence interval.')
    fig.suptitle(f'One-event ±1 sampled-row sensitivity | {int(ok_all.sum())} paired train pitches\nOne boundary shifted at a time; no new event detection or preprocessing',fontsize=13)
    fig.savefig(out/'figures/event_boundary_shift_sd.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
    g=agg.loc[agg.cohort.eq('event_QC')].set_index('event').loc[EVENTS]
    xx=np.arange(4);axs[0].bar(xx-.18,g.any_interpolated_percent,width=.35,label='Any interpolation',color='#d18c51')
    axs[0].bar(xx+.18,g.any_low_confidence_percent,width=.35,label='Any confidence <0.3',color='#487d9b')
    axs[0].set_xticks(xx,['Onset','PKH','FS','BR*']);axs[0].set_ylabel('Pitches (%)');axs[0].set_title('Required joints in ±1-row event window');axs[0].legend(frameon=False,fontsize=8)
    phases=['onset->pkh','pkh->fs','fs->br'];box=[dur.loc[dur.phase.eq(ph),'row_intervals'] for ph in phases]
    axs[1].boxplot(box,tick_labels=['Onset→PKH','PKH→FS','FS→BR*'],showfliers=False)
    axs[1].set_ylabel('Original sampled-row intervals');axs[1].set_title('Phase duration in ~30 fps samples (outliers hidden)')
    fig.suptitle('Event input quality and time resolution | 970 event-QC pitches; not ground-truth validation')
    fig.savefig(out/'figures/event_input_quality.png',dpi=160);plt.close(fig)
    np.savez_compressed(out/'event_sensitivity_arrays.npz',video_id=np.array(event_ids),game_id=game,feature_names=np.array(FEATURES),phase_axis=grid,
                        baseline_X=Y,shift_paired_mask=ok_all,**{name.replace('-','minus').replace('+','plus'):value for name,value in Z.items()})
    report={'train_pitches':len(train),'event_QC_pitches':len(event_ids),'event_QC_games':len(set(game)),
            'paired_all_eight_shifts_pitches':int(ok_all.sum()),'paired_games':len(set(game[ok_all])),
            'invalid_shift_counts':{k:int((~np.array(v)).sum()) for k,v in variant_ok.items()},
            'timestamp_and_frame_records_match_source':True,'conf_threshold_from_preprocessing':.3,
            'confidence_window':'event row +/-1 sampled row; required detector joints',
            'jitter_interpretation':'sensitivity scenario, not an estimate or upper bound of actual annotation error',
            'source_run_dir':str(run),'event_comparison_dir':str(a.event_comparison_dir.resolve()),
            'feature_names':FEATURES,'video_or_manual_event_ground_truth_checked':False,
            'source_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'source_event_csv_sha256':hashlib.sha256((run/'s4_events.csv').read_bytes()).hexdigest()}
    (out/'audit_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2));print(agg.loc[agg.cohort.eq('event_QC')].to_string(index=False))
    print(sens.groupby(['feature','phase'])[['median_pitch_RMSE','p95_pitch_RMSE','median_RMSE_over_baseline_SD']].max().to_string())


if __name__=='__main__':main()
