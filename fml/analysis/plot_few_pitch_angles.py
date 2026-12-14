"""설정한 시즌별 예시 투구의 2D 각도를 비교합니다. 기존 이벤트 품질 기준을 사용하고 궤적 모양으로 표본을 고르지 않습니다.

입력은 --data-dir, 분석 조건은 --config로 지정합니다. 저장은 --output-dir의 figures/·tables/에 하며 기존 결과는 덮어쓰지 않습니다.
"""
from pathlib import Path
from analysis_input import (prepare_analysis_output, save_png, write_analysis_csv, write_json_new, run_analysis_main, load_saved_dtw, parse_analysis_inputs, select_example_pitches, cohort_label)
import csv
import hashlib
import importlib.util
import sys
sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_single_pitch_angles import interior_angle

HERE = Path(__file__).resolve().parent


def main():
    args, inputs = parse_analysis_inputs(__doc__)
    output = prepare_analysis_output(args,inputs,['examples'])
    source = [inputs.pose,inputs.events,inputs.selection,inputs.reader]
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    before=[digest(p) for p in source]
    def read(p):
        with p.open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    events=read(source[1]); metadata={r['video_id']:r for r in read(source[2])}
    with np.load(source[0]) as z:
        pose_ids=set(z['video_id'].astype(str))
    names=['onset','pkh','fs','br']; labels=['Onset','PKH','FS','BR*']
    selected=select_example_pitches(events,metadata,pose_ids,args.settings)
    spec=importlib.util.spec_from_file_location('team_pose_reader',source[3])
    loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
    pose=loader.load_pose(source[0])
    joints=[(1,3,5),(6,8,10)]
    records=[]
    for e in selected:
        v=e['video_id'];r=pose[v]
        ix=[int(float(e[n+'_idx'])) for n in names];lo,hi=ix[0],ix[-1]
        t=r['timestamps_sec'][lo:hi+1]-r['timestamps_sec'][lo]
        assert np.all(np.diff(t)>0)
        A=r['A'][lo:hi+1]
        y=np.stack([interior_angle(A[:,a],A[:,b],A[:,c]) for a,b,c in joints],axis=-1)
        y[~r['frame_keep'][lo:hi+1]]=np.nan
        ip=np.stack([r['interpolated'][lo:hi+1][:,j].any(axis=1) for j in joints],axis=-1)
        et=[float(r['timestamps_sec'][i]-r['timestamps_sec'][lo]) for i in ix]
        records.append((e,t,y,ip,et))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17})
    fig,axes=plt.subplots(len(records),2,figsize=(13,max(6.5,3.25*len(records))),sharex=True,sharey=True,squeeze=False)
    colors=['#147D92','#B55A28'];types=['Right elbow','Left knee']
    max_t=max(float(r[1][-1]) for r in records)
    for row,(e,t,y,ip,et) in enumerate(records):
        letter=chr(65+row);date=metadata[e['video_id']]['date']
        for k,ax in enumerate(axes[row]):
            ax.plot(t,y[:,k],'.-',color=colors[k],lw=1.8,ms=3.5,label='Preprocessed sample')
            flagged=ip[:,k]&np.isfinite(y[:,k])
            ax.scatter(t[flagged],y[flagged,k],s=38,facecolors='none',edgecolors='#8B4BA0',lw=1.3,
                label='Includes flagged interpolation',zorder=4)
            for tx,label in zip(et,labels):
                ax.axvline(tx,color='#7D8790',ls=':',lw=.8)
                ax.text(tx,1.01,label,transform=ax.get_xaxis_transform(),rotation=90,ha='center',va='bottom',fontsize=7.5)
            ax.set_title(f'{letter} | {date} | {types[k]}',fontsize=11,pad=34,fontweight='bold')
            ax.set_ylim(-5,185);ax.set_yticks([0,45,90,135,180]);ax.set_xlim(-.025,max_t+.04)
            if k==0:ax.set_ylabel('2D interior angle (degrees)')
            ax.text(.02,.04,f'Valid {np.isfinite(y[:,k]).sum()}/{len(t)} | interp {flagged.sum()}',
                transform=ax.transAxes,ha='left',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
            if row==len(records)-1:ax.set_xlabel('Actual seconds since this pitch onset (no DTW)')
        print(letter,date,e['video_id'])
        print('  duration_sec',round(float(t[-1]),4),'frames',len(t),'NaNs',np.isnan(y).sum(axis=0).tolist(),
            'interpolated_feature_counts',((ip)&np.isfinite(y)).sum(axis=0).tolist())
        for k,name in enumerate(types):
            idx=int(np.nanargmin(y[:,k]))
            print(' ',name,'min',round(float(y[idx,k]),2),'at sec',round(float(t[idx]),3))
    fig.suptitle(f'Example pitches (n={len(records)}) | {cohort_label(inputs,selected)}',fontsize=17,y=.985)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.96),ncol=2,frameon=False,fontsize=9)
    fig.text(.09,.025,f"Requested per season: {args.settings['examples']['per_season']}; distinct dates: {args.settings['examples']['distinct_dates']}; seed: {args.settings['seed']}. Existing event-QC flags applied.\n"
        'Actual onset-to-BR* windows; no DTW, averaging or RMSE. 2D interior angles, not anatomical 3D flexion.\n'
        'Existing smoothing/interpolation retained. BR* = wrist-speed proxy. These examples do not establish population validity.',fontsize=9)
    fig.subplots_adjust(left=.09,right=.97,top=(.78 if len(records)<3 else .86),bottom=(.20 if len(records)<3 else .12),hspace=.95,wspace=.18)
    target=output/'figures'/'example_pitch_angles.png'
    save_png(fig,target);plt.close(fig)
    assert before==[digest(p) for p in source]
    for _,_,y,_,_ in records:
        assert ((y[np.isfinite(y)]>=0)&(y[np.isfinite(y)]<=180)).all()
    samples=[];angle_rows=[]
    for e,t,y,ip,et in records:
        v=e['video_id'];item=pose[v];lo=int(float(e['onset_idx']))
        samples.append(dict(video_id=v,season=e['season'],pitch=e['pitch'],date=metadata[v]['date'],
            seed=args.settings['seed'],n_frames=len(t),duration_sec=float(t[-1])))
        for index in range(len(t)):
            angle_rows.append(dict(video_id=v,season=e['season'],pitch=e['pitch'],
                frame_index=int(item['frame_indices'][lo+index]),timestamp_sec=float(item['timestamps_sec'][lo+index]),
                seconds_since_onset=float(t[index]),right_elbow_deg=float(y[index,0]),left_knee_deg=float(y[index,1]),
                elbow_interpolated=bool(ip[index,0]),knee_interpolated=bool(ip[index,1])))
    write_analysis_csv(output,'example_pitch_sample.csv',samples)
    write_analysis_csv(output,'example_pitch_angles.csv',angle_rows)
    print('Saved',target)
    print('PASS: monotone timestamps, angle bounds, unchanged source hashes.')


if __name__=='__main__':
    run_analysis_main(main)
