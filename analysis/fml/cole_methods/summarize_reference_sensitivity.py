"""같은 member·비교 코호트에서 초기 reference 선택에 대한 DBA 민감도를 점검한다."""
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


def equal_game_profile(Y,games):
    """경기 균등 혼합의 모집단 분산: E_game[Var_pitch] + Var_game[E_pitch]."""
    means=[];variances=[];counts=[]
    for game in sorted(set(games)):
        X=Y[games==game];n=np.isfinite(X).sum(axis=0)
        mu=np.divide(np.nansum(X,axis=0),n,out=np.full(n.shape,np.nan),where=n>0)
        var=np.divide(np.nansum((X-mu)**2,axis=0),n,out=np.full(n.shape,np.nan),where=n>0)
        means.append(mu);variances.append(var);counts.append(n)
    means=np.stack(means);variances=np.stack(variances);counts=np.stack(counts)
    n_game=(counts>0).sum(axis=0)
    mean=np.nanmean(means,axis=0)
    within=np.nanmean(variances,axis=0)
    between=np.nanmean((means-mean)**2,axis=0)
    return {'mean':mean,'within_variance':within,'between_variance':between,
            'total_sd':np.sqrt(within+between),'n_pitch':np.isfinite(Y).sum(axis=0),'n_game':n_game}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-dir',required=True,type=Path)
    p.add_argument('--alternative-dir',required=True,type=Path)
    p.add_argument('--event-comparison-dir',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args();out=a.output_dir.resolve()
    if out.exists():raise FileExistsError(out)
    baseline=a.baseline_dir.resolve();alt=a.alternative_dir.resolve();comparison=a.event_comparison_dir.resolve()
    meta=json.loads((baseline/'run_summary.json').read_text(encoding='utf-8'))
    altmeta=json.loads((alt/'run_summary.json').read_text(encoding='utf-8'))
    run=Path(meta['source_delivery'])/'data/runs/gerrit_cole_v2'
    cohort=pd.read_csv(comparison/'tables/sample_eligibility.csv',dtype={'video_id':str,'game_pk':str})
    cohort=cohort.loc[cohort.common_comparison_sample].set_index('video_id')
    common=cohort.index.tolist();games=cohort.game_pk.to_numpy()
    plotted=pd.read_csv(comparison/'tables/plot_sample_30.csv').video_id.tolist()
    ev=pd.read_csv(run/'s4_events.csv').set_index('video_id')
    results={};event_checks=[];checks={}
    # 통제 비교: 대체 reference의 QC 결과로 기존 960개를 다시 거르지 않는다.
    with np.load(run/'features/features_ts.npz',allow_pickle=False) as f:
        offsets=np.r_[0,np.cumsum(f['length'])];lookup={str(v):i for i,v in enumerate(f['video_id'])}
        cols=[f['feature_names'].tolist().index(n) for n in FEATURES]
        X=f['X'][:,cols];good=f['valid_mask'][:,cols]&np.isfinite(X);im=f['interp_mask'][:,cols];times=f['timestamps_sec']
        member_sets=[]
        for method,folder in [('shortest_reference',baseline),('typical_reference',alt)]:
            with np.load(folder/'templates.npz',allow_pickle=False) as t,np.load(folder/'dba_path.npz',allow_pickle=False) as paths,np.load(folder/'time_map.npz',allow_pickle=False) as tm:
                members=set(t['members_0'].astype(str));member_sets.append(members)
                assert np.isfinite(t['template_0']).all()
                knots=np.array([t['events_0'][t['event_names'].tolist().index(e)] for e in EVENTS],int)
                if not ((knots>=0).all() and (np.diff(knots)>0).all()):raise ValueError(f'이벤트 축 구성 불가: {method}, {knots}')
                lookup_path={str(v):i for i,v in enumerate(paths['video_id'])}; plen=paths['length'];poff=np.r_[0,np.cumsum(plen)]
                assert np.array_equal(paths['video_id'],tm['video_id']) and np.array_equal(plen,tm['length'])
                all_path=paths['path'];all_time=tm['time_at_template']
                ref_target=np.interp(np.linspace(0,3,91),np.arange(4),knots)
                values=[]
                for v in paths['video_id']:
                    v=str(v);i=lookup[v];lo,hi=int(offsets[i]),int(offsets[i+1]);j=lookup_path[v]
                    path=all_path[poff[j]:poff[j+1]];ts=times[lo:hi]
                    assert (path>=0).all() and (path<hi-lo).all() and (np.diff(path)>=0).all() and (np.diff(path)<=3).all()
                    assert np.array_equal(ts[path],all_time[poff[j]:poff[j+1]])
                    e=ev.loc[v]
                    for name,ref_idx in zip(EVENTS,knots):
                        idx=e[name+'_idx'];present=bool(np.isfinite(idx) and 0<=idx<len(ts))
                        event_checks.append({'video_id':v,'method':method,'event':name,
                                             'inside_path_span':present and path[0]<=idx<=path[-1],
                                             'source_time_error_ms':float((ts[path[ref_idx]]-ts[int(idx)])*1000) if present else np.nan,
                                             'in_fixed_comparison_cohort':v in cohort.index})
                for v in common:
                    i=lookup[v];lo=int(offsets[i]);j=lookup_path[v];path=all_path[poff[j]:poff[j+1]]
                    y,valid,_=sample_without_bridging(np.arange(len(path)),X[lo+path],good[lo+path],im[lo+path],ref_target)
                    assert np.array_equal(np.isfinite(y),valid)
                    values.append(y)
                values=np.stack(values)
                results[method]={'X':values,'profile':equal_game_profile(values,games),'knots':knots.tolist(),'template_length':int(plen[0])}
        assert member_sets[0]==member_sets[1] and len(member_sets[0])==1013
    assert set(common)<=set(pd.read_csv(Path(meta['split_dir'])/'train_manifest_v1.csv').video_id)
    assert set(plotted)<=set(common)
    checks={'same_1013_template_members':True,'fixed_960_pitch_comparison_cohort':True,
            'same_30_plot_examples':True,'all_paths_bounded_monotone_maxstep_valid':True,
            'both_time_maps_exact_source_timestamp_reconstruction':True,
            'phase_resampling_masks_match_finite_values':True}
    out.mkdir(parents=True);(out/'figures').mkdir();(out/'tables').mkdir()
    echecks=pd.DataFrame(event_checks);echecks.to_csv(out/'tables/event_time_errors.csv',index=False,encoding='utf-8-sig')
    event_summary=[]
    for (method,event),g in echecks.loc[echecks.in_fixed_comparison_cohort].groupby(['method','event'],sort=False):
        x=g.source_time_error_ms.dropna().abs()
        event_summary.append({'method':method,'event':event,'n_recorded_events':len(x),
                              'inside_path_span':int(g.inside_path_span.sum()),
                              'median_abs_source_time_error_ms':x.median(),'p95_abs_source_time_error_ms':x.quantile(.95)})
    pd.DataFrame(event_summary).to_csv(out/'tables/event_time_error_summary.csv',index=False,encoding='utf-8-sig')
    rows=[];phase_rows=[];axis=np.linspace(0,3,91)
    for method,r in results.items():
        prof=r['profile']
        for fi,feature in enumerate(FEATURES):
            for k,x in enumerate(axis):
                rows.append({'method':method,'feature':feature,'phase_axis':x,**{n:float(z[k,fi]) for n,z in prof.items()}})
            for ph in range(3):
                s=slice(ph*30,(ph+1)*30) # 중복 경계 가중 방지; BR 끝점은 이 요약에 포함하지 않음
                phase_rows.append({'method':method,'feature':feature,'phase':f'{EVENTS[ph]}->{EVENTS[ph+1]}',
                                   'rms_within_game_sd':float(np.sqrt(np.nanmean(prof['within_variance'][s,fi]))),
                                   'rms_between_game_mean_sd':float(np.sqrt(np.nanmean(prof['between_variance'][s,fi]))),
                                   'rms_total_sd':float(np.sqrt(np.nanmean(prof['total_sd'][s,fi]**2)))})
    pd.DataFrame(rows).to_csv(out/'tables/game_equal_profiles.csv',index=False,encoding='utf-8-sig')
    phase_df=pd.DataFrame(phase_rows);phase_df.to_csv(out/'tables/phase_sd_comparison.csv',index=False,encoding='utf-8-sig')
    index=[common.index(v) for v in plotted]
    colors=['#147e9b','#c06424','#6153a3'];fig,axs=plt.subplots(3,2,figsize=(13,9),sharex=True,sharey='row',layout='constrained')
    for fi,feature in enumerate(FEATURES):
        for col,(method,r) in enumerate(results.items()):
            for i in index:axs[fi,col].plot(axis,r['X'][i,:,fi],color=colors[fi],alpha=.35,lw=.8)
            axs[fi,col].set_title(feature.replace('_',' ')+f" | template {r['template_length']} points",fontsize=10)
            for event in range(4):axs[fi,col].axvline(event,color='#777777',ls=':',lw=.7)
            axs[fi,col].grid(alpha=.12);axs[fi,col].set_xticks(range(4),['Onset*','PKH*','FS*','BR*'])
        axs[fi,0].set_ylabel('2D angle (degrees)' if fi<2 else 'Fixed torso-length units')
    for ax in axs[-1]:ax.set_xlabel('Template-event phase axis; not actual elapsed time\n*Template event, not exact individual event')
    fig.suptitle('DBA initialization sensitivity | same 1,013 members, same 30 examples\nLeft: shortest reference | Right: typical-length, quality-screened reference',fontsize=13)
    fig.savefig(out/'figures/reference_trajectory_comparison.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(11,9),sharex=True,layout='constrained')
    for fi,feature in enumerate(FEATURES):
        for method,color in [('shortest_reference','#147e9b'),('typical_reference','#ce6846')]:
            axs[fi].plot(axis,results[method]['profile']['total_sd'][:,fi],color=color,label=method.replace('_',' '))
        axs[fi].set_ylabel('SD (degrees)' if fi<2 else 'SD (torso units)');axs[fi].set_title(feature.replace('_',' '))
        for event in range(4):axs[fi].axvline(event,color='#777777',ls=':',lw=.7)
        axs[fi].grid(alpha=.15)
    axs[0].legend(frameon=False);axs[-1].set_xticks(range(4),['Onset*','PKH*','FS*','BR*'])
    axs[-1].set_xlabel('Template-event phase axis; equal display width per phase, not actual seconds')
    fig.suptitle('Pilot variability profiles | fixed 960 pitches / 43 equally weighted games\nPopulation SD of an equal-game mixture; diagnostic, not a final RQ1 estimate',fontsize=13)
    fig.savefig(out/'figures/reference_sd_sensitivity.png',dpi=160);plt.close(fig)
    np.savez_compressed(out/'comparison_arrays.npz',video_id=np.array(common),game_id=games,feature_names=np.array(FEATURES),phase_axis=axis,
                        shortest_X=results['shortest_reference']['X'],typical_X=results['typical_reference']['X'])
    summary={'same_members':len(member_sets[0]),'comparison_pitches':len(common),'comparison_games':len(set(games)),
             'plotted_pitches':len(plotted),'baseline':str(baseline),'alternative':str(alt),
             'baseline_template_length':meta['template_length'],'alternative_template_length':altmeta['template_length'],
             'alternative_chosen_iteration':altmeta['chosen_iteration'],'alternative_qc_pass_all_train':altmeta['dba_qc_pass'],
             'alternative_fixed_members_failing_new_reference_qc':altmeta['fixed_members_failing_new_reference_qc'],
             'final_method_selected':False,'phase_axis_note':'each template event mapped to 0/1/2/3; nonlinear paths retained',
             'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'comparison_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2));print(pd.DataFrame(event_summary).to_string(index=False));print(phase_df.to_string(index=False))


if __name__=='__main__':main()
