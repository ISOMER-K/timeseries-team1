"""원래 시간축에서 이벤트와 새 DBA 경로 범위를 비교한다. 정렬은 재계산하지 않는다."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alignment-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args(); base=a.alignment_dir.resolve(); out=a.output_dir.resolve()
    if out.exists(): raise FileExistsError(out)
    meta=json.loads((base/'run_summary.json').read_text(encoding='utf-8'))
    run=Path(meta['source_delivery'])/'data/runs/gerrit_cole_v2'
    ev=pd.read_csv(run/'s4_events.csv').set_index('video_id')
    qc=pd.read_csv(base/'tables/dba_summary.csv').set_index('video_id')
    with np.load(base/'dba_path.npz',allow_pickle=False) as z:
        ids=z['video_id'].astype(str); paths=z['path'].reshape(len(ids),-1)
    with np.load(run/'pose.npz',allow_pickle=False) as z:
        lookup={str(v):i for i,v in enumerate(z['video_id'])}
        offsets=np.r_[0,np.cumsum(z['length'])]
        times=z['timestamps_sec']; coords=z['A']; keep=z['frame_keep']
        records=[]
        for vid,path in zip(ids,paths):
            i=lookup[vid]; lo=int(offsets[i]); hi=int(offsets[i+1]); r=ev.loc[vid]
            onset=r.onset_idx
            status='missing_onset' if not np.isfinite(onset) else ('onset_before_cut' if onset<path[0] else 'onset_after_cut' if onset>path[-1] else 'onset_inside_cut')
            t_onset=float(times[lo+int(onset)]) if np.isfinite(onset) else np.nan
            records.append({'video_id':vid,'game_id':r.game_id,'status':status,
                            'cut_start_sec':float(times[lo+path[0]]),'cut_end_sec':float(times[lo+path[-1]]),
                            'onset_sec':t_onset,'start_minus_onset_sec':float(times[lo+path[0]]-t_onset),
                            'dtw_ok':bool(qc.loc[vid,'dtw_ok'])})
        tab=pd.DataFrame(records)
        # 그림을 보기 전 결정한 규칙: 포함/잘림 중앙 사례와 잘림 상위 95% 사례, 역순 이벤트 첫 ID.
        def quantile_pick(status,q):
            g=tab.loc[tab.status.eq(status)].sort_values(['start_minus_onset_sec','video_id'])
            if g.empty: raise ValueError(f'해당 사례 없음: {status}')
            return g.iloc[int(np.floor((len(g)-1)*q))]
        picks=[quantile_pick('onset_inside_cut',.5),quantile_pick('onset_before_cut',.5),
               quantile_pick('onset_before_cut',.95),tab.loc[tab.status.eq('onset_after_cut')].sort_values('video_id').iloc[0]]
        titles=['A | Onset retained (median case)','B | Onset cut off (median case)',
                'C | Onset cut off (95th percentile delay)','D | Onset after aligned interval (QC exception)']
        fig,axs=plt.subplots(4,1,figsize=(12,13),layout='constrained')
        jp=['glove_shoulder','throw_shoulder','glove_elbow','throw_elbow','glove_wrist','throw_wrist','lead_hip','back_hip','lead_knee','back_knee','lead_ankle','back_ankle']
        selected=[]
        for ax,title,r in zip(axs,titles,picks):
            vid=r.video_id;i=lookup[vid];lo,hi=int(offsets[i]),int(offsets[i+1]); e=ev.loc[vid]
            ts=times[lo:hi]; A=coords[lo:hi]; kk=np.flatnonzero(keep[lo:hi]); anchor=ts[int(e.pkh_idx)]
            path=paths[np.flatnonzero(ids==vid)[0]]
            ax.axvspan(ts[path[0]]-anchor,ts[path[-1]]-anchor,color='#b6dec9',alpha=.55,zorder=0)
            for joint,color in [('lead_knee','#ba571f'),('throw_wrist','#087f99')]:
                # DTW 입력으로 사용한 frame_keep의 양 끝 사이를 표시. 좌표 자체는 변경하지 않는다.
                ss=slice(kk[0],kk[-1]+1)
                ax.plot(ts[ss]-anchor,A[ss,jp.index(joint),1],color=color,lw=1.5)
            for event,color in [('onset','#8a3293'),('pkh','#444444'),('fs','#777777'),('br','#444444')]:
                ix=e[event+'_idx']
                if np.isfinite(ix):
                    x=ts[int(ix)]-anchor
                    ax.axvline(x,color=color,ls='--',lw=1.2)
                    ax.text(x,.98,{'onset':'Onset','pkh':'PKH','fs':'FS','br':'BR*'}[event],
                            transform=ax.get_xaxis_transform(),rotation=90,va='top',ha='right',fontsize=9,color=color)
            for ix in [path[0],path[-1]]:
                ax.axvline(ts[ix]-anchor,color='#228655',lw=1)
            ax.set_xlim(min(ts[kk[0]],r.onset_sec,ts[int(e.pkh_idx)])-anchor-.08,
                        max(ts[kk[-1]],r.onset_sec,ts[int(e.br_idx)])-anchor+.08)
            ax.set_title(title+f" | start - onset = {r.start_minus_onset_sec:+.3f} s | DTW QC: {'pass' if r.dtw_ok else 'fail'}",fontsize=11,loc='left')
            ax.set_ylabel('Normalized y\n(torso-length units)')
            ax.set_xlabel('Actual seconds relative to PKH (PKH = 0; before DTW)')
            ax.grid(alpha=.15)
            ax.text(.99,.04,vid,transform=ax.transAxes,ha='right',fontsize=8,color='#555555')
            selected.append({**r.to_dict(),'panel':title[:1],'selection_rule':title.split('|',1)[1].strip()})
        fig.suptitle('Where does the train-only DBA alignment start?\nOriginal coordinates and event times; green = span covered by the saved DTW path',fontsize=14)
        fig.legend(handles=[Line2D([],[],color='#ba571f',label='Lead knee y'),Line2D([],[],color='#087f99',label='Throwing wrist y'),
                            Patch(facecolor='#b6dec9',label='DTW-covered span'),Line2D([],[],color='#8a3293',ls='--',label='Detected onset')],
                   loc='outside lower center',ncol=4,frameon=False)
        out.mkdir(parents=True);(out/'figures').mkdir();(out/'tables').mkdir()
        fig.savefig(out/'figures/onset_alignment_examples.png',dpi=160);plt.close(fig)
    tab.to_csv(out/'tables/all_train_onset_coverage.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(selected).to_csv(out/'tables/selected_examples.csv',index=False,encoding='utf-8-sig')
    counts=tab.status.value_counts().to_dict()
    cut=tab.loc[tab.status.eq('onset_before_cut'),'start_minus_onset_sec']
    stats={'status_counts':counts,'cut_delay_median_sec':float(cut.median()),
           'cut_delay_p95_sec':float(cut.quantile(.95)),'cut_delay_max_sec':float(cut.max()),
           'cut_delay_within_0_10010001_sec_count':int(cut.le(.10010001).sum()),
           'qc_by_status':pd.crosstab(tab.status,tab.dtw_ok).to_dict(),
           'alignment_dir':str(base),'source_run_dir':str(run),
           'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'plot_run.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    note=f'''# Onset와 DBA 구간 시각 점검

원본 좌표와 실제 시간에 기존 이벤트·새 train DBA 경로의 양 끝을 표시했다. 정렬이나 전처리를 새로 계산하지 않았다.

## 그림 읽기

- 가로축: PKH를 0초로 둔 **실제 시간**. DTW 기준 인덱스가 아니다.
- 세로축: PKH 골반 원점 및 고정 몸통 길이로 정규화한 y좌표. 각도·실제 3D 높이가 아니다.
- 주황색: 왼무릎(lead knee), 파란색: 오른손목(throw wrist).
- 초록 영역: 경로 첫 행~마지막 행의 실제 시간 범위. 영역 안 모든 프레임이 경로에 사용됐다는 뜻은 아니다. DTW는 프레임을 반복·건너뛸 수 있다.
- 보라 점선: 기존 검출 onset, 회색 점선: PKH·FS·BR*. BR*는 손목 속도 기반 proxy.
- start - onset > 0이면 onset 이후부터 정렬 경로가 시작한다.
- 패널 간 y축 범위는 자동이며, 서로의 절대 높이 차이를 비교하기 위한 그림은 아니다.

## 사례 선택

전체 1040개를 기존 onset index와 저장 경로 범위로 분류한 뒤, 그림 확인 전에 고정한 규칙으로 A: 포함군 start-onset 중앙 순위, B: 앞에서 잘린 군 중앙 순위, C: 앞에서 잘린 군 95백분위 순위, D: onset이 경로 끝 뒤에 있는 군의 ID 순 첫 사례를 골랐다. D는 일반 사례가 아니라 QC 예외 확인용이다. 예시 선택에 zone label을 사용하지 않았다. 전체 분류와 선택 ID는 tables 참조.

분류: {json.dumps(counts,ensure_ascii=False)}

앞에서 잘린 695개의 start-onset 중앙값은 {cut.median():.6f}초, 95백분위는 {cut.quantile(.95):.6f}초다. 이 중 {int(cut.le(.10010001).sum())}개는 0.1001초 이내(부동소수점 오차 허용)로 약 30fps의 3프레임 이내다. 최대값은 {cut.max():.6f}초로 큰 예외도 있다. 따라서 onset 포함 비율만으로 대부분의 초기 동작이 크게 사라졌다고 해석하지 않는다. QC 교차 집계와 조건은 plot_run.json 참조. 약 2~3프레임 잘림이 연구에 허용 가능한지는 별도로 판단해야 한다.

## 해석 범위

잘린 구간의 원본 좌표가 사라진 것이 아니라, 현재 subsequence DTW 경로에 들어가지 않은 것이다. 이 그림은 **잘린 위치**를 보여준다. 왜 그 대응이 최소비용으로 선택됐는지나 검출 onset이 실제 시작과 맞는지까지 입증하지 않는다. D와 결측 onset은 이벤트 QC를 별도로 봐야 한다. onset부터의 평균을 바로 계산하지 않고, 필요한 분석 구간·정렬의 이벤트 보존 여부를 먼저 결정한다.

## 재현

프로젝트 루트에서 numpy·pandas·matplotlib이 있는 환경으로 실행한다. 출력은 새 폴더여야 한다.

```powershell
python -B analysis/plot_dba_onset_check.py --alignment-dir analysis/GerritCole_RQ1_train_dba_20261108 --output-dir analysis/GerritCole_RQ1_onset_check_repeat
```
'''
    (out/'README.md').write_text(note,encoding='utf-8')
    print(pd.DataFrame(selected).to_json(orient='records',indent=2),flush=True)


if __name__=='__main__': main()
