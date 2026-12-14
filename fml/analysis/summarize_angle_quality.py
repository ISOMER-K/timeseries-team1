"""설정한 분석 세트·구종·시즌의 각도 구성 가능성을 집계합니다. 기존 최고점~추정 릴리스 및 시작~추정 릴리스 구간과 집계 방식을 유지합니다.

입력은 --data-dir, 분석 조건은 --config로 지정합니다. 저장은 --output-dir의 figures/·tables/에 하며 기존 결과는 덮어쓰지 않습니다.
"""
from pathlib import Path
from analysis_input import (prepare_analysis_output, save_png, write_analysis_csv, write_json_new, run_analysis_main, load_saved_dtw, parse_analysis_inputs, filter_analysis_rows, cohort_label, require_analysis_count)
import csv
import hashlib
import importlib.util
import json
import sys
sys.dont_write_bytecode=True
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_single_pitch_angles import interior_angle

HERE=Path(__file__).resolve().parent
FEATURES=['right_elbow','left_knee']
JOINTS=[(1,3,5),(6,8,10)]


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(path,rows):
    assert rows
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main():
    args, inputs = parse_analysis_inputs(__doc__)
    output = prepare_analysis_output(args,inputs,['quality'])
    DATA = inputs.data_dir
    src=[inputs.pose,inputs.events,inputs.selection,inputs.reader,inputs.reader.with_name('s2_clean.py')]
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    before={(str(p.relative_to(DATA)) if p.is_relative_to(DATA) else str(p)):digest(p) for p in src}
    events=filter_analysis_rows(read(src[1]),args.settings)
    require_analysis_count('전체 품질 점검의 조건 일치 투구',len(events),1)
    meta={e['video_id']:e for e in read(src[2])}
    spec=importlib.util.spec_from_file_location('team_loader',src[3]);loader=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader);pose=loader.load_pose(src[0])
    assert len({e['video_id'] for e in events})==len(events)
    require_analysis_count('전체 품질 점검의 좌표 확보 투구',sum(e['video_id'] in pose for e in events),1)
    audit=[];quality=[];review=[];time_stats={};window_counts={}
    for e in sorted(events,key=lambda x:x['video_id']):
        v=e['video_id'];has=v in pose
        audit.append(dict(video_id=v,season=e['season'],has_pose=has,
            has_onset=bool(e['onset_idx'].strip()),existing_step3_target=e['step3_target'],
            existing_detection_failure=e['fail'],existing_dtw_required=False))
        if not has:
            continue
        r=pose[v];A=r['A'];ts=r['timestamps_sec']
        assert list(r['joint_names'][[1,3,5,6,8,10]])==['r_shoulder','r_elbow','r_wrist','l_hip','l_knee','l_ankle']
        X=np.stack([interior_angle(A[:,a],A[:,b],A[:,c]) for a,b,c in JOINTS],axis=-1)
        X[~r['frame_keep']]=np.nan
        for window,start in [('pkh_br','pkh'),('onset_br','onset')]:
            if not e[start+'_idx'].strip():
                continue
            lo,hi=int(float(e[start+'_idx'])),int(float(e['br_idx']))
            assert 0<=lo<hi<len(A)
            sl=slice(lo,hi+1);t=ts[sl];dt=np.diff(t);assert np.all(dt>0)
            time_ok=np.abs(dt-1/30)<=.002
            window_counts[window]=window_counts.get(window,0)+1
            time_stats.setdefault(window,[]).extend(dt.tolist())
            for k,(feature,joints) in enumerate(zip(FEATURES,JOINTS)):
                y=X[sl,k];valid=np.isfinite(y)
                xyz_finite=np.isfinite(A[sl][:,joints,:]).all(axis=(1,2))
                interpolated=r['interpolated'][sl][:,joints].any(axis=1)&valid
                keep=r['frame_keep'][sl]
                pairs=valid[:-1]&valid[1:]&time_ok
                delta=np.abs(np.diff(y));pdiff=delta[pairs]
                # Marked interpolation is a flag, not a guarantee of raw observation elsewhere.
                quality.append(dict(window=window,video_id=v,season=e['season'],feature=feature,
                    n_frames=len(y),n_valid=int(valid.sum()),n_missing_or_undefined=int((~valid).sum()),
                    n_joint_coordinates_missing=int((~xyz_finite).sum()),
                    n_degenerate_angle=int((xyz_finite&keep&~valid).sum()),
                    n_outside_frame_keep=int((~keep).sum()),
                    n_flagged_interpolated_valid=int(interpolated.sum()),
                    coverage_pct=100*float(valid.mean()),
                    interpolation_pct_among_valid=100*float(interpolated.sum())/max(1,int(valid.sum())),
                    complete_trace=bool(valid.all()),n_comparable_pairs=int(pairs.sum()),
                    n_irregular_time_pairs=int((~time_ok).sum()),
                    median_adjacent_abs_change_deg=float(np.median(pdiff)) if len(pdiff) else '',
                    max_adjacent_abs_change_deg=float(np.max(pdiff)) if len(pdiff) else ''))
                if window=='pkh_br' and pairs.any():
                    p=int(np.argmax(np.where(pairs,delta,-np.inf)))
                    ii=lo+p
                    review.append(dict(feature=feature,video_id=v,date=meta[v]['date'],
                        max_adjacent_change_deg=float(delta[p]),
                        timestamp_a_sec=float(ts[ii]),timestamp_b_sec=float(ts[ii+1]),
                        frame_index_a=int(r['frame_indices'][ii]),frame_index_b=int(r['frame_indices'][ii+1]),
                        angle_a_deg=float(y[p]),angle_b_deg=float(y[p+1]),
                        either_endpoint_flagged_interpolation=bool(interpolated[p] or interpolated[p+1]),
                        video_link=meta[v]['video_link']))
    summaries=[]
    for window in ['pkh_br','onset_br']:
        for f in FEATURES:
            q=[r for r in quality if r['window']==window and r['feature']==f]
            total=sum(r['n_frames'] for r in q);n=sum(r['n_valid'] for r in q)
            ni=sum(r['n_flagged_interpolated_valid'] for r in q)
            changes=[r['max_adjacent_abs_change_deg'] for r in q if r['max_adjacent_abs_change_deg']!='']
            require_analysis_count(f'{window} / {f}의 집계 프레임',total,1,'프레임')
            require_analysis_count(f'{window} / {f}의 계산 가능 각도',n,1,'값')
            require_analysis_count(f'{window} / {f}의 인접 프레임 변화 통계',len(changes),1)
            summaries.append(dict(window=window,feature=f,n_pitches=len(q),n_frames=total,n_valid=n,
                n_missing_or_undefined=total-n,available_pct=100*n/total,
                complete_trace_pitches=sum(r['complete_trace'] for r in q),
                pitches_with_any_missing=sum(not r['complete_trace'] for r in q),
                flagged_interpolated_valid_samples=ni,flagged_interpolation_pct=100*ni/n,
                pitches_with_any_flagged_interpolation=sum(r['n_flagged_interpolated_valid']>0 for r in q),
                degenerate_angle_samples=sum(r['n_degenerate_angle'] for r in q),
                coverage_pct_p05=float(np.percentile([r['coverage_pct'] for r in q],5)),
                coverage_pct_min=float(min(r['coverage_pct'] for r in q)),
                median_of_pitch_max_adjacent_change_deg=float(np.median(changes)),
                p95_of_pitch_max_adjacent_change_deg=float(np.percentile(changes,95))))
    shortlist=[]
    for f in FEATURES:
        ranked=sorted((r for r in review if r['feature']==f),key=lambda r:(-r['max_adjacent_change_deg'],r['video_id']))[:10]
        shortlist.extend([dict(rank_within_feature=i+1,**r) for i,r in enumerate(ranked)])
    timing=[]
    for window,dt in time_stats.items():
        dt=np.array(dt)*1000
        timing.append(dict(window=window,n_pitches=window_counts[window],n_intervals=len(dt),
            median_interval_ms=float(np.median(dt)),min_interval_ms=float(dt.min()),max_interval_ms=float(dt.max()),
            n_outside_30fps_plusminus_2ms=int((np.abs(dt-1000/30)>2).sum())))
    tables=output/'tables'
    write(tables/'angle_quality_cohort.csv',audit)
    write(tables/'angle_quality_by_pitch.csv',quality)
    write(tables/'angle_quality_summary.csv',summaries)
    write(tables/'angle_quality_sampling.csv',timing)
    write(tables/'angle_quality_review_candidates.csv',shortlist)
    main_summary=[r for r in summaries if r['window']=='pkh_br']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15})
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    ax=axes[0,0]
    counts=[len(events),sum(r['has_pose'] for r in audit),window_counts['pkh_br'],window_counts['onset_br']]
    bars=ax.barh(['Main set','Pose available','PKH-BR* window','Onset-BR* available'],counts,color=['#ABB7C0','#5896A5','#147D92','#5896A5'])
    ax.bar_label(bars,padding=4);ax.set_xlim(0,max(counts)*1.15);ax.invert_yaxis()
    ax.set_title('A | Scope and window availability',fontweight='bold');ax.set_xlabel('Pitches')
    ax=axes[0,1];names=['Right elbow','Left knee']
    ax.bar(names,[r['available_pct'] for r in main_summary],color=['#147D92','#B55A28'],width=.5)
    ax.set_ylim(0,115);ax.set_ylabel('Available angle samples (%)');ax.set_title('B | Angle availability: PKH-BR*',fontweight='bold')
    for i,r in enumerate(main_summary):
        ax.text(i,r['available_pct']+2,f'{r["available_pct"]:.3f}%\nMissing/undefined: {r["n_missing_or_undefined"]:,}',ha='center',fontsize=9)
    ax=axes[1,0];p=[r['flagged_interpolation_pct'] for r in main_summary]
    ax.bar(names,p,color=['#147D92','#B55A28'],width=.5);ax.set_ylim(0,max(p)*1.35+.3)
    ax.set_title('C | Flagged interpolation among valid values',fontweight='bold',fontsize=11)
    ax.set_ylabel('Angle samples with >=1 interpolated joint (%)')
    for i,v in enumerate(p):ax.text(i,v+.04,f'{v:.3f}%',ha='center')
    ax=axes[1,1]
    arr=[[q['max_adjacent_abs_change_deg'] for q in quality if q['window']=='pkh_br' and q['feature']==f and q['max_adjacent_abs_change_deg']!=''] for f in FEATURES]
    ax.boxplot(arr,tick_labels=names,showfliers=True,flierprops=dict(marker='.',markersize=3,alpha=.3))
    ax.set_title('D | Largest adjacent change in each pitch',fontweight='bold',fontsize=11)
    ax.set_ylabel('Absolute 2D angle change (degrees)')
    ax.text(.98,.96,'Descriptive ranking only; no error cutoff.\nOnly original adjacent pairs near 30 fps.',
        transform=ax.transAxes,ha='right',va='top',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
    fig.suptitle(f'All available pitches | Two-angle data-quality summary\n{cohort_label(inputs,events)}',fontsize=16,y=.98)
    fig.text(.08,.025,'Main summaries use saved PKH-to-estimated-release windows in all provided poses; no DTW filter.\n'
        'Availability is not measurement accuracy. Existing interpolation and smoothing retained; no new processing.\n'
        'No population consistency comparison, time-warped average, or RMSE is computed.',fontsize=9)
    fig.subplots_adjust(left=.18,right=.97,top=.84,bottom=.15,hspace=.48,wspace=.4)
    target=output/'figures'/'all_pitch_angle_quality.png'
    assert not target.exists(),'Inspect existing output before overwriting.'
    save_png(fig,target);plt.close(fig)
    # Aggregate consistency and coordinate preservation checks.
    for r in summaries:
        assert r['n_valid']+r['n_missing_or_undefined']==r['n_frames']
        assert 0<=r['flagged_interpolated_valid_samples']<=r['n_valid']<=r['n_frames']
    assert len(audit)==len(events) and window_counts['pkh_br']==sum(r['has_pose'] for r in audit)
    assert before=={(str(p.relative_to(DATA)) if p.is_relative_to(DATA) else str(p)):digest(p) for p in src}
    metadata=dict(main_set=args.settings['analysis_set'],analysis_settings=args.settings,n_main=len(events),n_pose=sum(r['has_pose'] for r in audit),
        windows=window_counts,no_new_exclusions=True,dtw_filter=False,
        definition='2D interior angles; feature is flagged interpolated if any of its three joints is flagged.',
        review_definition='Top 10 per feature by within-pitch maximum original adjacent-frame change; 30 fps +/-2ms only. No exclusion threshold or error label.',
        caveat='Preprocessed 2D coordinates; high availability and repeated trajectories do not establish biomechanical accuracy. Unflagged interpolation does not mean unsmoothed.',
        sources_sha256=before,validation='PASS: monotone timestamps, joint indexing, angle bounds, aggregate counts, source hashes unchanged')
    write_json_new(output/'tables/angle_quality_metadata.json',metadata)
    print(json.dumps(metadata,ensure_ascii=False,indent=2))
    print(json.dumps(summaries,ensure_ascii=False,indent=2));print(json.dumps(timing,ensure_ascii=False,indent=2))
    print('PNG',target)


if __name__=='__main__':
    run_analysis_main(main)
