"""기존 RQ1 정렬 결과와 평활화 전 특징을 동일 표본에서 비교한다."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['analysis-dir','run-dir','profile-dir','reference-dir','output-dir']:
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();sys.path.insert(0,str(a.analysis_dir.resolve()))
    from compare_event_dba import sample_without_bridging,FEATURES
    from summarize_reference_sensitivity import equal_game_profile
    from summarize_rq1_profiles import sha
    out=a.output_dir.resolve()
    if out.exists() or out==a.run_dir.resolve() or a.run_dir.resolve() in out.parents:
        raise ValueError('전달본 밖의 새 출력 폴더를 지정하세요.')
    inputs=[a.profile_dir/'event_aligned_features.npz',a.reference_dir/'comparison_arrays.npz',
        a.run_dir/'features/features_ts.npz',a.run_dir/'features/features_ts_nosmooth.npz',
        a.run_dir/'s4_events.csv',a.analysis_dir/'compare_event_dba.py',
        a.analysis_dir/'summarize_reference_sensitivity.py',a.analysis_dir/'summarize_rq1_profiles.py',
        a.run_dir.parents[2]/'preprocessing/s8_features.py']
    hashes={str(f.resolve()):sha(f) for f in inputs}
    with np.load(inputs[0],allow_pickle=False) as f:
        ids=f['video_id'];games=f['game_id'];grid=f['phase_axis'];smooth=f['X'];valid=f['valid_mask']
        q=f['source_time'];ix=f['source_event_indices'];common=f['common_960']
        assert f['feature_names'].tolist()==list(FEATURES)
        assert np.array_equal(np.isfinite(smooth),valid)
    assert len(ids)==970 and common.sum()==960 and len(set(games))==43
    with np.load(inputs[1],allow_pickle=False) as f:
        # 구형 NPZ의 object형 game_id는 읽지 않고 검증한 주 표본에서 경기 ID를 연결한다.
        rid=f['video_id'];lookup={v:i for i,v in enumerate(rid)}
        assert set(rid)==set(ids[common]) and f['feature_names'].tolist()==list(FEATURES)
        order=np.array([lookup[v] for v in ids[common]])
        shortest=f['shortest_X'][order];typical=f['typical_X'][order]
        assert np.allclose(grid,f['phase_axis'])
    with np.load(inputs[2],allow_pickle=False) as s,np.load(inputs[3],allow_pickle=False) as n:
        assert np.array_equal(s['video_id'],n['video_id']) and np.array_equal(s['length'],n['length'])
        assert np.array_equal(s['feature_names'],n['feature_names'])
        offsets=np.r_[0,np.cumsum(s['length'])];lookup={v:i for i,v in enumerate(s['video_id'])}
        cols=[n['feature_names'].tolist().index(f) for f in FEATURES]
        X=n['X'][:,cols];times=s['timestamps_sec'];nv=np.isfinite(X)
        # 전달 코드 feature_masks는 isfinite(X)를 유효 규칙으로 사용한다.
        assert np.array_equal(s['valid_mask'][:,cols],np.isfinite(s['X'][:,cols]))
        res=[]
        for i,v in enumerate(ids):
            row=lookup[v];lo,hi=map(int,offsets[row:row+2]);t=times[lo:hi]
            assert (np.diff(t)>0).all() and np.allclose(q[i,::30],t[ix[i]],atol=1e-12,rtol=0)
            y,vv,_=sample_without_bridging(t,X[lo:hi],nv[lo:hi],np.zeros_like(nv[lo:hi]),q[i])
            assert np.array_equal(np.isfinite(y),vv)
            assert np.allclose(y[::30],X[lo+ix[i]],equal_nan=True)
            res.append(y)
        nosmooth=np.stack(res)
    groups={
        'alignment':({'Event':smooth[common],'DBA_shortest':shortest,'DBA_typical':typical},games[common]),
        'smoothing':({'Smoothed':smooth,'No_smoothing':nosmooth},games),
    }
    out.mkdir(parents=True);(out/'tables').mkdir();(out/'figures').mkdir()
    profiles=[];phases=[];deltas=[];coverage=[];rankrows=[];checks={}
    matched={};cached={}
    for experiment,(arrays,g) in groups.items():
        shared=np.logical_and.reduce([np.isfinite(y) for y in arrays.values()])
        matched[experiment]=shared
        P={m:equal_game_profile(np.where(shared,y,np.nan),g) for m,y in arrays.items()}
        cached[experiment]=P
        baseline='Event' if experiment=='alignment' else 'Smoothed'
        for method,y in arrays.items():
            pp=P[method]
            # 함수와 별도로 유효 투구 수에서 명시적 가중치를 만들어 검산한다.
            w=np.zeros_like(y)
            for game in sorted(set(g)):
                mask=g==game;c=shared[mask].sum(axis=0);den=c*pp['n_game']
                w[mask]=np.divide(shared[mask],den,out=np.zeros_like(y[mask]),where=den>0)
            z=np.where(shared,y,np.nan);mu=np.nansum(w*z,axis=0);var=np.nansum(w*(z-mu)**2,axis=0)
            assert np.allclose(mu,pp['mean'],atol=1e-10,equal_nan=True)
            assert np.allclose(var,pp['total_sd']**2,atol=1e-9,equal_nan=True)
            for j,f in enumerate(FEATURES):
                coverage.append(dict(experiment=experiment,method=method,feature=f,pitches=len(y),
                    original_valid_percent=float(100*np.isfinite(y[:,:,j]).mean()),
                    paired_valid_percent=float(100*shared[:,:,j].mean()),
                    paired_n_pitch_min=int(pp['n_pitch'][:,j].min()),paired_n_game_min=int(pp['n_game'][:,j].min())))
                for k,x in enumerate(grid):
                    profiles.append(dict(experiment=experiment,method=method,feature=f,phase_axis=x,
                        **{key:float(arr[k,j]) for key,arr in pp.items()}))
                for ph,label in enumerate(['onset->pkh','pkh->fs','fs->br']):
                    sl=slice(ph*30,(ph+1)*30);rms=float(np.sqrt(np.mean(pp['total_sd'][sl,j]**2)))
                    phases.append(dict(experiment=experiment,method=method,feature=f,phase=label,
                        RMS_total_SD=rms,within_RMS_SD=float(np.sqrt(np.mean(pp['within_variance'][sl,j]))),
                        between_RMS_SD=float(np.sqrt(np.mean(pp['between_variance'][sl,j]))),
                        n_pitch_min=int(pp['n_pitch'][sl,j].min()),n_game_min=int(pp['n_game'][sl,j].min()),exploratory=ph==2))
                    if method!=baseline:
                        diff=np.where(shared[:,sl,j],y[:,sl,j]-arrays[baseline][:,sl,j],np.nan)
                        count=np.isfinite(diff).sum(axis=1)
                        rmse=np.sqrt(np.divide(np.nansum(diff**2,axis=1),count,out=np.full(len(count),np.nan),where=count>0))
                        base=P[baseline];base_rms=float(np.sqrt(np.mean(base['total_sd'][sl,j]**2)))
                        deltas.append(dict(experiment=experiment,baseline=baseline,alternative=method,feature=f,phase=label,
                            RMS_SD_baseline=base_rms,RMS_SD_alternative=rms,
                            RMS_SD_percent_change=100*(rms/base_rms-1) if base_rms else np.nan,
                            max_abs_mean_difference=float(np.max(np.abs(pp['mean'][sl,j]-base['mean'][sl,j]))),
                            median_paired_pitch_RMSE=float(np.nanmedian(rmse)),p95_paired_pitch_RMSE=float(np.nanquantile(rmse,.95)),
                            rmse_pitches=int(np.isfinite(rmse).sum()),exploratory=ph==2))
            checks[experiment+'_'+method+'_weighted_moments_verified']=True
        for f in FEATURES:
            for method in arrays:
                rr=[r for r in phases if r['experiment']==experiment and r['method']==method and r['feature']==f]
                rankrows.append(dict(experiment=experiment,method=method,feature=f,
                    descriptive_phase_order_including_exploratory=' > '.join(r['phase'] for r in sorted(rr,key=lambda z:z['RMS_total_SD'],reverse=True))))
    for name,data in [('profiles',profiles),('phase_variation',phases),('method_changes',deltas),('coverage',coverage),('phase_order',rankrows)]:
        pd.DataFrame(data).to_csv(out/f'tables/{name}.csv',index=False,encoding='utf-8-sig')
    titles=['Right elbow angle','Left knee angle','Right wrist–pelvis distance']
    for experiment,P in cached.items():
        fig,axes=plt.subplots(3,2,figsize=(13,9),sharex=True,layout='constrained')
        for j in range(3):
            for col,key in enumerate(['mean','total_sd']):
                ax=axes[j,col]
                for (method,pp),color in zip(P.items(),['#147e9b','#c06424','#6153a3']):
                    ax.plot(grid,pp[key][:,j],label=method.replace('_',' '),color=color,lw=1.8)
                ax.axvspan(2,3,color='#ffdbb1',alpha=.3);ax.grid(alpha=.15)
                ax.set_title(titles[j]+' | '+('Game-equal mean' if col==0 else 'Total population SD'))
                ax.set_ylabel('Degrees' if j<2 else 'Fixed torso units')
                ax.text(.98,.04,f'Paired valid n: {int(pp["n_pitch"][:,j].min())}–{int(pp["n_pitch"][:,j].max())}',transform=ax.transAxes,ha='right',fontsize=8)
        axes[0,0].legend(frameon=False,fontsize=9)
        for ax in axes[-1]:
            ax.set_xticks([0,1,2,3],['Onset','PKH','FS','BR*']);ax.set_xlabel('Equal-width phase display; not actual seconds')
        title=('Alignment sensitivity | same 960 pitches / 43 games, received smoothed features\nDBA labels are template events; Event labels are individual detected anchors' if experiment=='alignment' else
               'Smoothing sensitivity | same 970 pitches / 43 games, same detected events and time maps\nFeature values only changed; events were NOT redetected')
        fig.suptitle(title+'\nPointwise joint-valid pitch sets; shaded FS→BR* is exploratory',fontsize=12)
        fig.savefig(out/f'figures/{experiment}_sensitivity.png',dpi=160);plt.close(fig)
    np.savez_compressed(out/'sensitivity_arrays.npz',video_id=ids.astype(str),game_id=games.astype(str),
        feature_names=np.asarray(FEATURES,dtype=str),phase_axis=grid,common_960=common,
        smoothed_X=smooth,nosmooth_X=nosmooth,shortest_X=shortest,typical_X=typical,
        alignment_paired_mask=matched['alignment'],smoothing_paired_mask=matched['smoothing'])
    with np.load(out/'sensitivity_arrays.npz',allow_pickle=False) as f:
        for k in f.files: _=f[k]
        assert np.allclose(f['nosmooth_X'],nosmooth,equal_nan=True)
    for f in inputs: assert sha(f)==hashes[str(f.resolve())]
    checks.update(source_hashes_unchanged=True,no_new_DTW=True,events_fixed_not_redetected=True,
                  no_pickle_object_arrays_read=True,nosmooth_ids_lengths_names_match=True,
                  fixed_time_maps_and_anchor_values_verified=True)
    (out/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    (out/'run_summary.json').write_text(json.dumps(dict(primary_pitches=970,alignment_pitches=960,games=43,
        event_redetection=False,source_hashes=hashes,script_sha256=sha(Path(__file__)),
        uses_pointwise_joint_valid_masks=True,bootstrap_or_RQ2_performed=False),ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(deltas).to_string(index=False))


if __name__=='__main__':main()
