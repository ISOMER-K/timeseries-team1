"""설정한 같은 투구들의 기존 DTW 정렬 전후를 비교합니다. 새 DTW·평균·RMSE는 계산하지 않습니다. 기준 길이는 저장된 DTW 결과에서 읽습니다.

입력은 --data-dir, 분석 조건은 --config로 지정합니다. 저장은 --output-dir의 figures/·tables/에 하며 기존 결과는 덮어쓰지 않습니다.
"""
from pathlib import Path
from analysis_input import (prepare_analysis_output, save_png, write_analysis_csv, write_json_new, run_analysis_main, load_saved_dtw, parse_analysis_inputs, select_dtw_pitches, cohort_label)
import csv
import hashlib
import importlib.util
import sys
sys.dont_write_bytecode=True
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_single_pitch_angles import interior_angle

HERE=Path(__file__).resolve().parent


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def main():
    args, inputs = parse_analysis_inputs(__doc__, require_dtw=True)
    output = prepare_analysis_output(args,inputs,['dtw'])
    sources=[inputs.pose,inputs.dtw_path,inputs.dtw_summary,inputs.selection,inputs.events,inputs.reader]
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    before=[digest(p) for p in sources]
    summ=read(sources[2]);meta={r['video_id']:r for r in read(sources[3])}
    events={r['video_id']:r for r in read(sources[4])}
    SEED=args.settings['seed'];PER_SEASON=args.settings['dtw']['per_season']
    eligible,selected=select_dtw_pitches(summ,args.settings)
    paths,ref_id,ref_events,nref=load_saved_dtw(sources[1])
    spec=importlib.util.spec_from_file_location('team_pose_reader',sources[5])
    loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
    pose=loader.load_pose(sources[0])
    joint_sets=[(1,3,5),(6,8,10)]
    if ref_id not in pose or ref_id not in events:
        raise ValueError('기준 투구의 좌표 또는 이벤트 메타정보가 없습니다.')
    if any(r['video_id'] not in paths or r['video_id'] not in pose or r['video_id'] not in meta for r in selected):
        raise ValueError('선정한 투구의 DTW 경로·좌표·선별 정보가 일치하지 않습니다.')
    fig,axes=plt.subplots(2,2,figsize=(14,9),sharey=True)
    colors=['#2166AC','#C66B24']
    audit=[];cut_durations=[];warped_missing=np.zeros(2,int)
    for r in selected:
        v=r['video_id'];p=paths[v];item=pose[v];A=item['A'];ts=item['timestamps_sec']
        assert len(p)==nref and np.all(np.diff(p)>=0) and p.min()>=0 and p.max()<len(A)
        assert p[0]==int(float(r['cut_start_idx'])) and p[-1]==int(float(r['cut_end_idx']))
        assert item['frame_keep'][p].all()
        X=np.stack([interior_angle(A[:,a],A[:,b],A[:,c]) for a,b,c in joint_sets],axis=-1)
        X[~item['frame_keep']]=np.nan
        sl=slice(p[0],p[-1]+1);time=ts[sl]-ts[p[0]]
        assert np.all(np.diff(time)>0)
        W=X[p]  # Re-index previously computed angles, not angles of an averaged skeleton.
        warped_missing+=np.isnan(W).sum(axis=0)
        for k in range(2):
            axes[k,0].plot(time,X[sl,k],color=colors[k],lw=.85,alpha=.35)
            axes[k,1].plot(np.arange(nref),W[:,k],color=colors[k],lw=.85,alpha=.35)
        cut_durations.append(float(time[-1]))
        audit.append(dict(video_id=v,season=r['season'],date=meta[v]['date'],seed=SEED,
            dtw_ok=r['dtw_ok'],dtw_cost=r['dtw_cost'],cut_start_idx=int(p[0]),cut_end_idx=int(p[-1]),
            original_cut_duration_sec=float(time[-1]),reference_id=ref_id,reference_n_frames=nref,
            video_link=meta[v]['video_link']))
        # Verify direct saved-path indexing agrees with computing on the indexed coordinates.
        check=np.stack([interior_angle(A[p,a],A[p,b],A[p,c]) for a,b,c in joint_sets],axis=-1)
        assert np.allclose(W,check,equal_nan=True)
    for k,name in enumerate(['Right elbow','Left knee']):
        axes[k,0].set_title(f'{name} | Before: original cut time',fontweight='bold',fontsize=12)
        axes[k,1].set_title(f'{name} | After: saved DTW reference',fontweight='bold',fontsize=12,pad=32)
        axes[k,0].set_xlabel('Actual seconds since each saved cut start')
        axes[k,1].set_xlabel(f'Reference frame index (0-{nref-1}); not actual elapsed time')
        axes[k,0].set_ylabel('2D interior angle (degrees)')
        for j in range(2):
            ax=axes[k,j]
            ax.set_ylim(-5,185);ax.set_yticks([0,45,90,135,180]);ax.grid(alpha=.17)
            ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        axes[k,0].set_xlim(0,max(cut_durations))
        axes[k,1].set_xlim(0,nref-1)
        for event,label in zip(['onset','pkh','fs','br'],['Onset','PKH','FS','BR*']):
            pos=ref_events[event];axes[k,1].axvline(pos,color='#495864',lw=.9,ls=':',zorder=0)
            axes[k,1].text(pos,1.015,label,transform=axes[k,1].get_xaxis_transform(),ha='center',fontsize=8)
    fig.suptitle(f'Same pitches (n={len(selected)}) | 2D angles before and after saved DTW alignment\n{cohort_label(inputs,selected)} ({PER_SEASON} per season)',fontsize=16,y=.98)
    fig.text(.08,.035,f'Each line is one pitch. Blue = right elbow; orange = left knee. Identical selected pitches before and after (n={len(selected)}). No mean or band.\n'
        'Saved cut windows include post-release frames. Dotted lines indicate REFERENCE events, not exact events of every pitch.\n'
        'DTW paths were computed from 12-joint x/y coordinates, not these angles. Existing preprocessing retained. BR* = wrist-speed proxy.\n'
        f'Reference: {events[ref_id]["season"]} {events[ref_id]["pitch"]}, {nref} frames. Sample seed: {SEED}. Alignment is not proof of biomechanical consistency.',fontsize=9)
    fig.subplots_adjust(left=.08,right=.97,top=.82,bottom=.18,wspace=.18,hspace=.48)
    target=output/'figures'/'angle_dtw_before_after.png'
    save_png(fig,target);plt.close(fig)
    table=output/'tables'/'angle_dtw_comparison_sample.csv'
    with table.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(audit[0]));w.writeheader();w.writerows(audit)
    assert before==[digest(p) for p in sources]
    print('Eligible main dtw_ok pitches:',len(eligible))
    print('Selected:',len(selected),f'{PER_SEASON} per season; seed:',SEED)
    print('Actual cut durations min/max seconds:',min(cut_durations),max(cut_durations))
    print('Reference:',ref_id,events[ref_id]['season'],ref_events)
    print('Missing values after path application [elbow,knee]:',warped_missing.tolist())
    print('Saved:',target)
    print('PASS: unchanged sources, path bounds/order/cut endpoints, identical pitches before/after, feature indexing equivalence.')


if __name__=='__main__':
    run_analysis_main(main)
