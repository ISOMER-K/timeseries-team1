"""확정한 RQ1 작업 표본의 이벤트 정렬 평균·SD와 경기 내/간 변동을 요약한다."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--split-dir',type=Path,required=True)
    parser.add_argument('--decision-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    a=parser.parse_args()
    sys.path.insert(0,str(a.analysis_dir.resolve()))
    from compare_event_dba import sample_without_bridging, FEATURES, EVENTS
    from summarize_reference_sensitivity import equal_game_profile
    out=a.output_dir.resolve();run=a.run_dir.resolve()
    if out.exists() or out==run or run in out.parents:
        raise ValueError('전달본 밖의 새 출력 폴더를 지정하세요. 기존 결과는 덮어쓰지 않습니다.')
    decision=json.loads((a.decision_dir/'decision.json').read_text(encoding='utf-8'))
    assert decision['features']==list(FEATURES)
    paths=[run/'features/features_ts.npz',run/'s4_events.csv',a.split_dir/'split_manifest_v1.csv',
           a.decision_dir/'tables/analysis_cohort.csv',a.decision_dir/'decision.json',
           a.analysis_dir/'compare_event_dba.py',a.analysis_dir/'summarize_reference_sensitivity.py']
    source_hashes={str(p.resolve()):sha(p) for p in paths}
    split=pd.read_csv(a.split_dir/'split_manifest_v1.csv',dtype=str)
    assert split.video_id.is_unique and split.pitch_uid.is_unique
    assert split.groupby('game_pk').split.nunique().eq(1).all()
    train=split.loc[split.split.eq('train')].set_index('video_id')
    cohort=pd.read_csv(a.decision_dir/'tables/analysis_cohort.csv',dtype={'video_id':str,'game_pk':str})
    assert cohort.video_id.is_unique and set(cohort.video_id)==set(train.index)
    yes=lambda s:s.astype(str).str.lower().eq('true')
    ids=sorted(cohort.loc[yes(cohort.rq1_primary_cohort),'video_id'])
    common=set(cohort.loc[yes(cohort.dba_sensitivity_common_cohort),'video_id'])
    assert len(ids)==decision['primary_pitches']==970 and len(common)==960 and common<=set(ids)
    events=pd.read_csv(run/'s4_events.csv',dtype={'game_id':str}).set_index('video_id')
    assert events.index.is_unique
    games=train.loc[ids,'game_pk'].to_numpy(dtype=str)
    assert np.array_equal(games,events.loc[ids,'game_id'].to_numpy(dtype=str))
    assert np.array_equal(train.loc[ids,'pitch_uid'].to_numpy(),events.loc[ids,'pitch_uid'].to_numpy())
    assert len(set(games))==43
    flags=['use_phase_norm','ok_onset_pkh','ok_pkh_fs','ok_fs_br','ok_pkh_br','ok_fs']
    assert all(yes(events.loc[ids,f]).all() for f in flags)
    bins=decision['bins_per_phase'];grid=np.linspace(0,3,3*bins+1)
    values=[];valids=[];interps=[];maps=[];duration=[];anchors=[]
    with np.load(run/'features/features_ts.npz',allow_pickle=False) as f:
        assert len(set(f['video_id'].tolist()))==len(f['video_id'])
        lookup={str(v):i for i,v in enumerate(f['video_id'])};offset=np.r_[0,np.cumsum(f['length'])]
        cols=[f['feature_names'].tolist().index(n) for n in FEATURES]
        X=f['X'][:,cols];V=f['valid_mask'][:,cols]&np.isfinite(X);I=f['interp_mask'][:,cols]
        ts=f['timestamps_sec']
        assert offset[-1]==len(ts)==len(X)
        for vid in ids:
            i=lookup[vid];lo,hi=map(int,offset[i:i+2]);t=ts[lo:hi];e=events.loc[vid]
            raw=np.array([e[n+'_idx'] for n in EVENTS],float)
            assert np.isfinite(raw).all() and np.array_equal(raw,raw.astype(int))
            ix=raw.astype(int)
            assert 0<=ix[0]<ix[1]<ix[2]<ix[3]<len(t)
            assert np.isfinite(t).all() and (np.diff(t)>0).all()
            et=t[ix];q=np.interp(grid,np.arange(4),et)
            y,v,im=sample_without_bridging(t,X[lo:hi],V[lo:hi],I[lo:hi],q)
            assert np.allclose(q[::bins],et,atol=1e-12,rtol=0) and (np.diff(q)>0).all()
            assert np.allclose(y[::bins],np.where(V[lo+ix],X[lo+ix],np.nan),equal_nan=True)
            assert np.array_equal(np.isfinite(y),v) and not (im&~v).any()
            values.append(y);valids.append(v);interps.append(im);maps.append(q);anchors.append(ix)
            for k in range(3):
                duration.append(dict(video_id=vid,game_pk=e.game_id,phase=f'{EVENTS[k]}->{EVENTS[k+1]}',
                    duration_ms=float(1000*(et[k+1]-et[k])),sampled_row_intervals=int(ix[k+1]-ix[k])))
    Y=np.stack(values);V=np.stack(valids);I=np.stack(interps);T=np.stack(maps)
    subsets={'primary_970':np.ones(len(ids),bool),'common_960':np.array([v in common for v in ids])}
    profiles={name:equal_game_profile(Y[sel],games[sel]) for name,sel in subsets.items()}
    out.mkdir(parents=True);(out/'tables').mkdir();(out/'figures').mkdir()
    profile_rows=[];phase_rows=[];game_rows=[];verification={}
    for name,sel in subsets.items():
        Z=Y[sel];g=games[sel];p=profiles[name];ip=I[sel];vv=V[sel]
        # 기존 집계 함수와 별도로 각 시점의 유효 투구 가중치를 직접 구성해 검산한다.
        weights=np.zeros_like(Z)
        for game in sorted(set(g)):
            m=g==game;n=np.isfinite(Z[m]).sum(axis=0)
            weights[m]=np.divide(np.isfinite(Z[m]),n*p['n_game'],out=np.zeros_like(Z[m]),where=(n*p['n_game'])>0)
        mu=np.nansum(weights*Z,axis=0);variance=np.nansum(weights*(Z-mu)**2,axis=0)
        assert np.allclose(weights.sum(axis=0)[p['n_game']>0],1)
        assert np.allclose(mu,p['mean'],equal_nan=True,atol=1e-10)
        assert np.allclose(variance,p['total_sd']**2,equal_nan=True,atol=1e-9)
        assert np.allclose(variance,p['within_variance']+p['between_variance'],equal_nan=True)
        pm=np.nanmean(Z,axis=0);ps=np.nanstd(Z,axis=0,ddof=0)
        iprate=np.divide(100*ip.sum(axis=0),vv.sum(axis=0),out=np.full(vv.shape[1:],np.nan),where=vv.sum(axis=0)>0)
        for j,feature in enumerate(FEATURES):
            for k,x in enumerate(grid):
                profile_rows.append(dict(cohort=name,feature=feature,phase_axis=float(x),
                    **{key:float(arr[k,j]) for key,arr in p.items()},
                    pitch_equal_mean=float(pm[k,j]),pitch_equal_SD=float(ps[k,j]),
                    interpolation_percent_of_valid=float(iprate[k,j]),
                    game_equal_interpolation_percent=float(100*np.sum(weights[:,k,j]*ip[:,k,j]))))
            for ph in range(3):
                sl=slice(ph*bins,(ph+1)*bins)
                phase_rows.append(dict(cohort=name,feature=feature,phase=f'{EVENTS[ph]}->{EVENTS[ph+1]}',
                    n_pitch_min=int(p['n_pitch'][sl,j].min()),n_game_min=int(p['n_game'][sl,j].min()),
                    game_equal_RMS_total_SD=float(np.sqrt(np.nanmean(p['total_sd'][sl,j]**2))),
                    within_game_RMS_SD=float(np.sqrt(np.nanmean(p['within_variance'][sl,j]))),
                    between_game_RMS_SD=float(np.sqrt(np.nanmean(p['between_variance'][sl,j]))),
                    mean_abs_game_vs_pitch_mean_difference=float(np.nanmean(np.abs(p['mean'][sl,j]-pm[sl,j]))),
                    exploratory=ph==2,grid_rule='30 left-endpoint samples; right boundary excluded'))
        if name=='primary_970':
            for game in sorted(set(g)):
                z=Z[g==game]
                for j,feature in enumerate(FEATURES):
                    for k,x in enumerate(grid):
                        f=z[:,k,j];f=f[np.isfinite(f)]
                        game_rows.append(dict(game_pk=game,feature=feature,phase_axis=float(x),n_pitch=len(f),
                            mean=float(f.mean()) if len(f) else np.nan,
                            population_variance=float(f.var(ddof=0)) if len(f) else np.nan))
        verification[name+'_direct_weighted_moment_check']=True
    df=pd.DataFrame(profile_rows);phases=pd.DataFrame(phase_rows)
    df.to_csv(out/'tables/feature_profiles.csv',index=False,encoding='utf-8-sig')
    phases.to_csv(out/'tables/phase_variation_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(game_rows).to_csv(out/'tables/game_feature_profiles.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(duration).to_csv(out/'tables/primary_cohort_actual_durations.csv',index=False,encoding='utf-8-sig')
    used=cohort.set_index('video_id').loc[ids].reset_index()
    used.to_csv(out/'tables/primary_sample.csv',index=False,encoding='utf-8-sig')
    diffs=[]
    for j,f in enumerate(FEATURES):
        for k,x in enumerate(grid):
            diffs.append(dict(feature=f,phase_axis=float(x),
                mean_970_minus_960=float(profiles['primary_970']['mean'][k,j]-profiles['common_960']['mean'][k,j]),
                SD_970_minus_960=float(profiles['primary_970']['total_sd'][k,j]-profiles['common_960']['total_sd'][k,j])))
    pd.DataFrame(diffs).to_csv(out/'tables/cohort_sensitivity.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(out/'event_aligned_features.npz',video_id=np.asarray(ids,dtype=str),game_id=games.astype(str),
        feature_names=np.asarray(FEATURES,dtype=str),phase_axis=grid,X=Y,valid_mask=V,interpolation_involved=I,
        source_time=T,source_event_indices=np.stack(anchors),common_960=subsets['common_960'])
    # 저장한 배열의 모든 키를 pickle 없이 다시 읽어 확인한다.
    with np.load(out/'event_aligned_features.npz',allow_pickle=False) as f:
        for k in f.files: _=f[k]
        assert np.allclose(f['X'],Y,equal_nan=True) and np.array_equal(f['game_id'],games)
    colors=['#147e9b','#c06424','#6153a3'];titles=['Right elbow angle','Left knee angle','Right wrist–pelvis distance']
    phase_titles=['Onset → PKH','PKH → FS','FS → BR* | exploratory']
    P=profiles['primary_970']
    for kind in ['mean_sd','variance_components']:
        fig,axes=plt.subplots(3,3,figsize=(15,10),sharex=True,sharey='row',layout='constrained')
        for j in range(3):
            for ph in range(3):
                ax=axes[j,ph];sl=slice(ph*bins,ph*bins+bins+1);x=np.linspace(0,100,bins+1)
                if ph==2:ax.set_facecolor('#fff5e9')
                if kind=='mean_sd':
                    mu=P['mean'][sl,j];sd=P['total_sd'][sl,j]
                    ax.fill_between(x,mu-sd,mu+sd,color=colors[j],alpha=.19,label='Game-equal mean ± total SD')
                    ax.plot(x,mu,color=colors[j],lw=2)
                    d=df.loc[df.cohort.eq('primary_970')&df.feature.eq(FEATURES[j])]
                    ax.plot(x,d.pitch_equal_mean.to_numpy()[sl],ls='--',color='#555555',lw=1,label='Pitch-equal mean')
                else:
                    ax.plot(x,np.sqrt(P['within_variance'][sl,j]),color='#147e9b',label='Within-game RMS SD')
                    ax.plot(x,np.sqrt(P['between_variance'][sl,j]),color='#b86c34',label='SD of game means')
                ax.set_title(titles[j]+'\n'+phase_titles[ph],fontsize=11);ax.grid(alpha=.15)
                ax.text(.98,.04,f'Valid pitches: {int(P["n_pitch"][sl,j].min())}–{int(P["n_pitch"][sl,j].max())}\nValid games: {int(P["n_game"][sl,j].min())}–{int(P["n_game"][sl,j].max())}',ha='right',transform=ax.transAxes,fontsize=8)
            axes[j,0].set_ylabel(('2D angle (degrees)' if j<2 else 'Fixed torso-length units') if kind=='mean_sd' else ('SD (degrees)' if j<2 else 'SD (torso units)'))
        axes[0,0].legend(fontsize=8,frameon=False,loc='upper left')
        for ax in axes[-1]:ax.set_xlabel('Within-phase progress (%); not actual seconds')
        fig.suptitle('RQ1 | 970 train pitches / 43 games | detected-event piecewise linear alignment\n'+
            ('Game-equal mean ± population SD (not CI) | no affine | received smoothing' if kind=='mean_sd' else 'Total variance = within-game + between-game components; SDs do not add'),fontsize=13)
        fig.savefig(out/f'figures/full_event_{kind}.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(12,9),sharex=True,layout='constrained')
    for j,f in enumerate(FEATURES):
        for col,metric in enumerate(['mean','total_sd']):
            for name,ls,color in [('primary_970','- ',colors[j]),('common_960','--','#333333')]:
                axes[j,col].plot(grid,profiles[name][metric][:,j],ls=ls.strip(),color=color,label=name.replace('_',' '))
            axes[j,col].axvspan(2,3,color='#ffdbb1',alpha=.3)
            axes[j,col].set_title(titles[j]+' | '+('Mean' if col==0 else 'Total SD'));axes[j,col].grid(alpha=.15)
            axes[j,col].set_ylabel('Degrees' if j<2 else 'Torso units')
    axes[0,0].legend(frameon=False)
    for ax in axes[-1]:ax.set_xticks([0,1,2,3],EVENTS);ax.set_xlabel('Equal-width phase axis; not actual seconds')
    fig.suptitle('Cohort sensitivity only | same EVENT alignment, 970 vs 960 train pitches\nThis is not a DBA-versus-event comparison; shaded FS→BR* is exploratory',fontsize=12)
    fig.savefig(out/'figures/event_cohort_sensitivity.png',dpi=160);plt.close(fig)
    for p in paths: assert sha(p)==source_hashes[str(p.resolve())]
    verification.update(source_hashes_unchanged=True,train_ids_and_game_split_checked=True,
        event_order_and_anchor_values_checked=True,no_missing_row_bridging=True,all_npz_keys_loaded_without_pickle=True)
    (out/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    report=dict(primary_pitches=len(ids),primary_games=len(set(games)),common_pitches=len(common),
        features=list(FEATURES),phase_points=len(grid),weighting='equal_game_population_moments',
        n_pitch_min=P['n_pitch'].min(axis=0).astype(int).tolist(),n_pitch_max=P['n_pitch'].max(axis=0).astype(int).tolist(),
        bootstrap_or_phase_tests_performed=False,RQ2_performed=False,events_modified=False,
        source_sha256=source_hashes,script_sha256=sha(Path(__file__)))
    (out/'run_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(phases.loc[phases.cohort.eq('primary_970')].to_string(index=False))
    print('Saved:',str(out))


if __name__=='__main__':main()
