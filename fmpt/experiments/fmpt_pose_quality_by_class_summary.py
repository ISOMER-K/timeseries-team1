"""발표 Appendix A08 표: 구종별 자세 추출 품질 요약 (2026-12-11).

각 납품 폴더의 qc/pose_quality_joint_phase_by_class.csv (fmpt_contract_extras_v11.py 가 만듦)에서
PKH→FS 구간(phase 가 pkh_fs 로 시작) · C9 에 쓰는 관절만 골라 구종별 평균을 낸다.
  low_conf_raw : 원래 신뢰도가 낮았던 keypoint-frame 비율
  interp       : 보간으로 채운 비율
  valid        : 정리 후 값이 있는 비율
  largest gap  : 관절별 low_conf_raw 의 두 구종 차이 중 가장 큰 값 (%p)
사용법: python experiments/fmpt_pose_quality_by_class_summary.py "<표시 이름>=<납품 폴더>[:<A class>,<B class>]" ... [--out out.csv]
  예) "Darvish FF vs ST=data/delivery/yu_darvish_fmpt_v9_final/ff_vs_st:FF,SL"   (v9 FF-ST 는 ST 를 SL class 로 저장)
"""
import sys
from pathlib import Path
import pandas as pd

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
if out in args: args.remove(out)
rows = []
for a in args:
    label, rest = a.split("=", 1)
    d, _, cls = rest.partition(":")
    q = pd.read_csv(Path(d) / "qc/pose_quality_joint_phase_by_class.csv")
    q = q[q.phase.astype(str).str.startswith("pkh_fs")]
    order = cls.split(",") if cls else sorted(q.pitch_class.unique())
    g = q.groupby("pitch_class")[["low_conf_raw", "interp", "valid"]].mean()
    j = q.groupby(["pitch_class", "joint"]).low_conf_raw.mean().unstack(0)
    gap = (j[order[0]] - j[order[1]]).abs()
    r = {"pair": label, "class_A": order[0], "class_B": order[1]}
    for k in ["low_conf_raw", "interp", "valid"]:
        r[f"{k}_pct_A"] = round(100 * g.loc[order[0], k], 2); r[f"{k}_pct_B"] = round(100 * g.loc[order[1], k], 2)
    r["largest_gap_pp"] = round(100 * gap.max(), 1); r["largest_gap_joint"] = gap.idxmax()
    rows.append(r)
t = pd.DataFrame(rows)
print(t.to_string(index=False))
if out: t.to_csv(out, index=False)
