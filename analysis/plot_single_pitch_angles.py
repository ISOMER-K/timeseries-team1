"""설정한 투구 한 개의 2D 관절 각도를 확인합니다. 추가 전처리·DTW·평균·RMSE는 계산하지 않습니다.

입력은 --data-dir, 분석 조건은 --config로 지정합니다. 저장은 --output-dir의 figures/·tables/에 하며 기존 결과는 덮어쓰지 않습니다.
"""
from pathlib import Path
from analysis_input import (prepare_analysis_output, save_png, write_analysis_csv, write_json_new, run_analysis_main, load_saved_dtw, parse_analysis_inputs, read_rows, select_single_pitch, cohort_label)
import csv
import hashlib
import importlib.util
import sys

sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def interior_angle(a, b, c):
    """Angle at b, in degrees; NaN for missing or zero-length segments."""
    u, v = a - b, c - b
    norm = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    cosine = np.divide(np.sum(u*v, axis=-1), norm,
        out=np.full(norm.shape, np.nan), where=norm > 1e-10)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def main():
    args, inputs = parse_analysis_inputs(__doc__)
    output = prepare_analysis_output(args,inputs,['single'])
    data = inputs.data_dir
    sources = [inputs.pose, inputs.events, inputs.reader]
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    before = [digest(p) for p in sources]
    with np.load(sources[0]) as stored:
        pose_ids = set(stored['video_id'].astype(str))
    e = select_single_pitch(read_rows(sources[1]),pose_ids,args.settings)
    PITCH = e['video_id']
    spec = importlib.util.spec_from_file_location('team_pose_loader', sources[2])
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    r = loader.load_pose(sources[0])[PITCH]
    # Saved coordinates have 12 joints (COCO 5-16), NOT the original 17-joint indices.
    assert list(r['joint_names'][[1,3,5,6,8,10]]) == ['r_shoulder','r_elbow','r_wrist','l_hip','l_knee','l_ankle']
    joint_sets = [(1,3,5), (6,8,10)]
    event_names = ['onset','pkh','fs','br']
    event_labels = ['Onset','PKH','FS','BR*']
    ix = [int(float(e[k+'_idx'])) for k in event_names]
    assert all(a < b for a,b in zip(ix[:-1],ix[1:]))
    lo, hi = ix[0], ix[-1]
    ts = r['timestamps_sec']
    t = ts[lo:hi+1]-ts[lo]
    assert np.all(np.diff(t)>0)
    A = r['A'][lo:hi+1]
    angles = np.stack([interior_angle(A[:,a],A[:,b],A[:,c]) for a,b,c in joint_sets],axis=-1)
    angles[~r['frame_keep'][lo:hi+1]] = np.nan
    interp = np.stack([r['interpolated'][lo:hi+1][:,j].any(axis=1) for j in joint_sets],axis=-1)
    # Minimal independent calculation checks.
    assert np.isclose(interior_angle(np.array([[1.,0.]]),np.array([[0.,0.]]),np.array([[0.,1.]]))[0],90)
    assert np.isclose(interior_angle(np.array([[-1.,0.]]),np.array([[0.,0.]]),np.array([[1.,0.]]))[0],180)
    assert np.isnan(interior_angle(np.zeros((1,2)),np.zeros((1,2)),np.ones((1,2)))).all()
    finite=angles[np.isfinite(angles)]
    assert ((finite>=0)&(finite<=180)).all()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18})
    fig, axes = plt.subplots(2,1,figsize=(11,8),sharex=True,sharey=True)
    colors=['#147D92','#B55A28']
    titles=['Right elbow | shoulder - elbow - wrist','Left knee | hip - knee - ankle']
    for k,ax in enumerate(axes):
        ax.plot(t,angles[:,k],'.-',color=colors[k],lw=2,ms=5,label='Preprocessed sample')
        flagged=interp[:,k]&np.isfinite(angles[:,k])
        ax.scatter(t[flagged],angles[flagged,k],s=60,facecolors='none',edgecolors='#8B4BA0',
            lw=1.5,label='Includes flagged interpolation',zorder=4)
        for q,label in zip(ix,event_labels):
            x=float(ts[q]-ts[lo])
            ax.axvline(x,color='#7D8790',lw=1,ls=':')
            if k==0:
                ax.text(x,1.02,label,ha='center',transform=ax.get_xaxis_transform(),fontsize=9)
        ax.set_title(titles[k],pad=30 if k==0 else 14,fontsize=12,fontweight='bold')
        ax.set_ylabel('2D interior angle (degrees)')
        ax.set_ylim(-5,185)
        ax.set_yticks([0,45,90,135,180])
        ax.text(.02,.04,f'Valid: {np.isfinite(angles[:,k]).sum()}/{len(t)} samples | flagged interpolation: {flagged.sum()}',
            transform=ax.transAxes,fontsize=9,bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
    axes[0].legend(loc='lower center',bbox_to_anchor=(.5,-.32),ncol=2,fontsize=9,frameon=False)
    axes[-1].set_xlabel('Actual seconds since this pitch onset (no time warping)')
    axes[-1].set_xlim(-.02,float(t[-1])+.02)
    fig.suptitle(f'One-pitch calculation check | {cohort_label(inputs,[e])}',fontsize=16,y=.975)
    fig.text(.10,.065,'180 degrees = straight projected segments. These are 2D angles, not anatomical 3D flexion.\n'
        'Existing smoothing/interpolation retained; no new processing. BR* = existing wrist-speed release proxy.\n'
        f'Pitch: {PITCH} | displayed window: detected onset to BR*',fontsize=9)
    fig.subplots_adjust(left=.11,right=.96,top=.82,bottom=.20,hspace=.72)
    folder=output/'figures'
    target=folder/'single_pitch_2d_angles.png'
    save_png(fig,target)
    plt.close(fig)
    assert before == [digest(p) for p in sources], 'Source file changed'
    angle_rows=[]
    for index in range(len(t)):
        angle_rows.append(dict(video_id=PITCH,season=e['season'],pitch=e['pitch'],
            frame_index=int(r['frame_indices'][lo+index]),timestamp_sec=float(ts[lo+index]),
            seconds_since_onset=float(t[index]),right_elbow_deg=float(angles[index,0]),left_knee_deg=float(angles[index,1]),
            elbow_interpolated=bool(interp[index,0]),knee_interpolated=bool(interp[index,1])))
    write_analysis_csv(output,'single_pitch_angles.csv',angle_rows)
    print('PNG:',target)
    print('Window:',len(t),'samples;',float(t[-1]),'seconds')
    print('Median sample interval (ms):',float(np.median(np.diff(t)))*1000)
    print('Event | seconds since onset | elbow deg | knee deg')
    for q,label in zip(ix,event_labels):
        print(label,round(float(ts[q]-ts[lo]),4),*(round(float(v),2) for v in angles[q-lo]))
    print('Source hashes unchanged; known geometry and range checks passed.')


if __name__=='__main__':
    run_analysis_main(main)
