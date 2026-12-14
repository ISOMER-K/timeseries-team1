"""train의 실제 이벤트 소요 시간과 초기 두 구간의 예비 평균·SD를 요약한다."""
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

INTERVALS=[('onset','pkh'),('pkh','fs'),('fs','br')]


def weighted_quantile(x,w,qs):
    """가중 경험 CDF의 역함수. 보간하지 않고 해당 누적비율에 처음 도달한 값을 선택."""
    order=np.argsort(x,kind='stable');xx=np.asarray(x)[order];ww=np.asarray(w)[order]
    cum=np.cumsum(ww)/np.sum(ww)
    return xx[np.searchsorted(cum,qs,side='left').clip(0,len(xx)-1)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--split-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();run=a.run_dir.resolve();out=a.output_dir.resolve()
    if out.exists() or run==out or run in out.parents:raise ValueError('전달본 밖의 새 출력 폴더를 지정하세요.')
    manifest=pd.read_csv(a.split_dir/'split_manifest_v1.csv',dtype=str)
    assert manifest.video_id.is_unique and manifest.pitch_uid.is_unique
    assert (manifest.groupby('game_pk').split.nunique()==1).all()
    train=manifest.loc[manifest.split.eq('train')].sort_values('video_id').copy()
    ev=pd.read_csv(run/'s4_events.csv',dtype={'game_id':str}).set_index('video_id')
    assert ev.index.is_unique
    ev=ev.loc[train.video_id]
    assert np.array_equal(ev.game_id.to_numpy(),train.game_pk.to_numpy())
    assert np.array_equal(ev.pitch_uid.to_numpy(),train.pitch_uid.to_numpy())
    with np.load(run/'features/features_ts.npz',allow_pickle=False) as z:
        ids=z['video_id'];lengths=z['length'];offset=np.r_[0,np.cumsum(lengths)]
        lookup={str(v):i for i,v in enumerate(ids)};names=z['feature_names'].tolist();cols=[names.index(f) for f in FEATURES]
        t=z['timestamps_sec'];X=z['X'][:,cols];valid=z['valid_mask'][:,cols]&np.isfinite(X);interp=z['interp_mask'][:,cols]
        records=[]
        for r in train.itertuples():
            e=ev.loc[r.video_id];i=lookup[r.video_id];lo,hi=int(offset[i]),int(offset[i+1]);tt=t[lo:hi]
            assert np.isfinite(tt).all() and (np.diff(tt)>0).all()
            for start,end in INTERVALS:
                sa,sb=e[start+'_idx'],e[end+'_idx'];ok=bool(np.isfinite(sa) and np.isfinite(sb) and 0<=sa<sb<len(tt))
                qc=str(e['ok_'+start+'_'+end]).lower()=='true'
                ms=float((tt[int(sb)]-tt[int(sa)])*1000) if ok else np.nan
                if ok:
                    stored=e['d_'+start+'_'+end+'_ms']
                    assert abs(ms-stored)<=.101 # CSV의 각 endpoint 반올림 오차 허용
                reasons=[]
                if not ok:reasons.append('missing_unordered_or_out_of_bounds_endpoints')
                if not qc:reasons.append('existing_interval_QC_false')
                records.append({'video_id':r.video_id,'pitch_uid':r.pitch_uid,'game_pk':r.game_pk,'season':r.season,
                                'interval':start+'->'+end,'endpoints_ordered_in_bounds':ok,'existing_interval_QC':qc,
                                'included':ok and qc,'duration_ms':ms,'row_intervals':int(sb-sa) if ok else np.nan,
                                'noninclusion_reason':';'.join(reasons),'release_proxy_dependent_interval':end=='br'})
        eligibility=pd.DataFrame(records)
        early_sets=[set(eligibility.loc[eligibility.interval.eq(start+'->'+end)&eligibility.included,'video_id']) for start,end in INTERVALS[:2]]
        common=sorted(set.intersection(*early_sets))
        if not common:raise ValueError('초기 두 구간 공통 표본 없음. 조건을 완화하지 않습니다.')
        grid=np.linspace(0,2,61);features=[];vm=[];im=[];time_map=[]
        for v in common:
            i=lookup[v];lo,hi=int(offset[i]),int(offset[i+1]);tt=t[lo:hi];e=ev.loc[v]
            idx=np.array([e[n+'_idx'] for n in EVENTS[:3]],int);et=tt[idx]
            target=np.interp(grid,[0,1,2],et)
            yy,vv,ii=sample_without_bridging(tt,X[lo:hi],valid[lo:hi],interp[lo:hi],target)
            assert np.isfinite(target).all() and (np.diff(target)>0).all()
            assert np.allclose(target[[0,30,60]],et,atol=1e-12,rtol=0)
            assert np.array_equal(np.isfinite(yy),vv)
            expected=np.where(valid[lo+idx],X[lo+idx],np.nan)
            assert np.allclose(yy[[0,30,60]],expected,equal_nan=True)
            features.append(yy);vm.append(vv);im.append(ii);time_map.append(target)
    out.mkdir(parents=True);(out/'tables').mkdir();(out/'figures').mkdir()
    eligibility.to_csv(out/'tables/interval_eligibility.csv',index=False,encoding='utf-8-sig')
    included=eligibility.loc[eligibility.included].copy();summaries=[];game_rows=[]
    hist_data={}
    for start,end in INTERVALS:
        label=start+'->'+end;df=included.loc[included.interval.eq(label)].copy()
        if df.empty:raise ValueError(f'{label}: 포함 표본 없음')
        cnt=df.groupby('game_pk').video_id.transform('size');G=df.game_pk.nunique()
        weights=1/(G*cnt.to_numpy());x=df.duration_ms.to_numpy()
        assert np.isclose(weights.sum(),1)
        df['equal_game_pitch_weight']=weights
        included.loc[df.index,'equal_game_pitch_weight']=weights
        mean=float(np.sum(weights*x));var=float(np.sum(weights*(x-mean)**2))
        q10,median,q90=weighted_quantile(x,weights,np.array([.1,.5,.9]))
        grouped=[]
        for game,g in df.groupby('game_pk'):
            xx=g.duration_ms.to_numpy();mu=float(xx.mean());vv=float(np.var(xx,ddof=0))
            game_rows.append({'interval':label,'game_pk':game,'n_pitch':len(g),'mean_ms':mu,'population_variance_ms2':vv,
                              'population_SD_ms':float(np.sqrt(vv))});grouped.append((mu,vv))
        means=np.array([g[0] for g in grouped]);within=float(np.mean([g[1] for g in grouped]));between=float(np.var(means,ddof=0))
        assert np.isclose(mean,means.mean()) and np.isclose(var,within+between)
        summaries.append({'interval':label,'n_pitch':len(df),'n_game':G,'game_equal_mean_ms':mean,'game_equal_median_ms':float(median),
                          'game_equal_q10_ms':float(q10),'game_equal_q90_ms':float(q90),'game_equal_total_SD_ms':float(np.sqrt(var)),
                          'within_game_RMS_SD_ms':float(np.sqrt(within)),'between_game_mean_SD_ms':float(np.sqrt(between)),
                          'within_game_variance_ms2':within,'between_game_variance_ms2':between,
                          'pitch_weighted_mean_ms':float(x.mean()),'pitch_weighted_SD_ms':float(x.std(ddof=0)),
                          'row_intervals_median':float(df.row_intervals.median()),'one_row_interval_pitches':int(df.row_intervals.eq(1).sum()),
                          'interpretation':'exploratory_release_proxy_interval' if end=='br' else 'detected_event_duration'})
        hist_data[label]=(x,weights)
    included.to_csv(out/'tables/included_durations_and_weights.csv',index=False,encoding='utf-8-sig')
    summary=pd.DataFrame(summaries);summary.to_csv(out/'tables/duration_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(game_rows).to_csv(out/'tables/game_duration_summaries.csv',index=False,encoding='utf-8-sig')
    Y=np.stack(features);V=np.stack(vm);I=np.stack(im);T=np.stack(time_map);games=ev.loc[common,'game_id'].to_numpy()
    prof=equal_game_profile(Y,games)
    pitch_mu=np.nanmean(Y,axis=0);pitch_sd=np.nanstd(Y,axis=0,ddof=0)
    rows=[]
    for j,feature in enumerate(FEATURES):
        for k,phase in enumerate(grid):
            rows.append({'feature':feature,'phase_axis':phase,**{name:float(value[k,j]) for name,value in prof.items()},
                         'pitch_weighted_mean':float(pitch_mu[k,j]),'pitch_weighted_SD':float(pitch_sd[k,j]),
                         'interpolation_percent_of_valid':float(100*I[:,k,j].sum()/max(1,V[:,k,j].sum()))})
    pd.DataFrame(rows).to_csv(out/'tables/early_feature_profiles.csv',index=False,encoding='utf-8-sig')
    ev.loc[common,['pitch_uid','game_id','season','pitch_type','fs_method']].reset_index().to_csv(out/'tables/early_common_sample.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(out/'early_event_aligned_features.npz',video_id=np.array(common),game_id=np.asarray(games,dtype=str),feature_names=np.array(FEATURES),
                        phase_axis=grid,X=Y,valid_mask=V,interpolation_involved=I,source_time=T,status=np.array('preliminary_event_aligned'))
    labels=['Onset → PKH','PKH → FS','FS → BR* (exploratory)'];fig,axs=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    for ax,(start,end),label in zip(axs,INTERVALS,labels):
        key=start+'->'+end;x,w=hist_data[key];row=summary.loc[summary.interval.eq(key)].iloc[0];bins=np.linspace(x.min(),x.max(),21)
        color='#bd752e' if end=='br' else '#1b819b'
        ax.hist(x,bins=bins,weights=w*100,color=color,alpha=.65,label='Equal game weight')
        ax.hist(x,bins=bins,weights=np.ones(len(x))*100/len(x),histtype='step',color='#444444',lw=1,label='Equal pitch weight')
        ax.axvline(row.game_equal_mean_ms,color='#273b58',ls='--',label='Game-equal mean')
        ax.set_title(f'{label}\nn={len(x)} pitches / {int(row.n_game)} games');ax.set_xlabel('Actual event duration (ms)');ax.set_ylabel('Weighted pitch mass (%)');ax.grid(alpha=.12)
        ax.text(.98,.96,f'Mean {row.game_equal_mean_ms:.1f} ms\nMedian {row.game_equal_median_ms:.1f} ms\nSD {row.game_equal_total_SD_ms:.1f} ms',transform=ax.transAxes,ha='right',va='top',fontsize=9)
    axs[0].legend(frameon=False,fontsize=8,loc='upper left')
    fig.suptitle('Train-only detected-event durations | original timestamps, before temporal alignment\nEach interval uses its own endpoint and existing interval-QC eligibility',fontsize=12)
    fig.savefig(out/'figures/actual_event_duration_distributions.png',dpi=160);plt.close(fig)
    colors=['#147e9b','#c06424','#6153a3'];titles=['Throwing elbow angle','Lead knee angle','Throwing wrist–pelvis distance']
    fig,axs=plt.subplots(3,2,figsize=(13,9),sharex=True,sharey='row',layout='constrained')
    for j in range(3):
        for phase in range(2):
            sl=slice(phase*30,phase*30+31);xx=np.linspace(0,100,31);ax=axs[j,phase];mu=prof['mean'][sl,j];sd=prof['total_sd'][sl,j]
            ax.fill_between(xx,mu-sd,mu+sd,color=colors[j],alpha=.2,label='Game-equal mean ± population SD')
            ax.plot(xx,mu,color=colors[j],lw=1.8)
            ax.plot(xx,pitch_mu[sl,j],color='#555555',ls='--',lw=.9,label='Pitch-weighted mean')
            ax.set_title(titles[j]+' | '+labels[phase]);ax.grid(alpha=.15)
            ax.text(.98,.04,f'Valid pitches {int(prof["n_pitch"][sl,j].min())}–{int(prof["n_pitch"][sl,j].max())}\nValid games {int(prof["n_game"][sl,j].min())}–{int(prof["n_game"][sl,j].max())}',transform=ax.transAxes,ha='right',fontsize=8)
        axs[j,0].set_ylabel('2D angle (degrees)' if j<2 else 'Fixed torso-length units')
    axs[0,0].legend(frameon=False,fontsize=8)
    for ax in axs[-1]:ax.set_xlabel('Within-interval progress (%); not actual elapsed seconds')
    fig.suptitle(f'Preliminary early-motion features | fixed {len(common)} train pitches / {len(set(games))} games\nNo BR* anchor and no DBA; FS detection upstream still references BR* | bands are SD, not CI',fontsize=12)
    fig.savefig(out/'figures/early_event_mean_sd.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(3,2,figsize=(13,8),sharex=True,sharey='row',layout='constrained')
    for j in range(3):
        for phase in range(2):
            sl=slice(phase*30,phase*30+31);ax=axs[j,phase];xx=np.linspace(0,100,31)
            ax.plot(xx,np.sqrt(prof['within_variance'][sl,j]),color='#147e9b',label='Within-game RMS SD')
            ax.plot(xx,np.sqrt(prof['between_variance'][sl,j]),color='#b86c34',label='SD of game means')
            ax.set_title(titles[j]+' | '+labels[phase]);ax.grid(alpha=.15)
        axs[j,0].set_ylabel('SD (degrees)' if j<2 else 'SD (torso units)')
    axs[0,0].legend(frameon=False,fontsize=8)
    for ax in axs[-1]:ax.set_xlabel('Within-interval progress (%); not actual seconds')
    fig.suptitle('Early-motion variance components | equal game weight, descriptive population moments\nTotal variance = within-game component + between-game component; SDs do not add',fontsize=12)
    fig.savefig(out/'figures/early_variance_components.png',dpi=160);plt.close(fig)
    checks={'train_ids_unique_and_game_split_disjoint':True,'events_match_pitch_and_game_ids':True,
            'timestamps_strictly_increase_per_pitch':True,'CSV_durations_match_actual_time_rounding':True,
            'each_interval_game_weights_sum_to_one':True,'duration_variance_decomposition_identity':True,
            'early_event_anchor_values_and_times_match_source':True,'finite_values_match_valid_masks':True,
            'BR_not_used_as_early_resampling_anchor':True,'upstream_FS_detection_references_BR':True}
    (out/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    report={'train_pitches':len(train),'train_games':train.game_pk.nunique(),'interval_summary':summaries,
            'early_common_pitches':len(common),'early_common_games':len(set(games)),
            'feature_names':FEATURES,'n_plot_grid_intervals_per_phase':30,'raw_preprocessing_modified':False,
            'new_DTW_fitted':False,'RQ2_or_RQ3_performed':False,'alignment_method_finalized':False,
            'source_run_dir':str(run),'split_dir':str(a.split_dir.resolve()),
            'eligibility_rule':'interval endpoints ordered/in bounds AND existing ok_start_end flag; early common intersects first two intervals',
            'BR_flags_not_required_for_early_inclusion':True,'FS_upstream_depends_on_BR':True,
            'event_ground_truth_checked':False,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'input_csv_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [run/'s4_events.csv',a.split_dir/'split_manifest_v1.csv']}}
    (out/'run_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(summary.to_string(index=False));print(f'Early feature cohort: {len(common)} pitches / {len(set(games))} games')


if __name__=='__main__':main()
