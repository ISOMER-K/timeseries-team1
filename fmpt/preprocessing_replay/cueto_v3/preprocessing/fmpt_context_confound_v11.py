"""FMPT M0b 경기 상황 · Notion 설계 §2 혼재 점검 (2026-11-26).

M0b 입력 (Notion §8 "실제 관측 가능한 pre-pitch context"): PickleBot 원천 행(source_row_id 로 이미 연결)의
  count → balls, strikes | inning → inning_num, inning_half (Top=원정 공격) | batter → batter_side (L/R)
  금지: pitch_result (투구 결과, 사후 정보), mph · spin_rate (투구 자체 측정), pitch (= label).
  없는 것: 아웃 수 · 주자 (PickleBot 에 없음; 필요하면 statsapi play-by-play 로 추가).
혼재 점검 (Notion §2 "Camera/delivery/count 가 class 와 섞여 있는지"): 구종 비율을 아래 요인별로 집계.
  delivery = s3 style (onset→PKH 길이로 quick/slow, 미검증 근사) · count · batter_side · inning · season(=fps) · camera(unknown)
  집계만 한다 (모델 성능 없음). 메인 세트 + 코호트 전체.

사용법: python preprocessing/fmpt_context_confound.py <pitch_table.csv> <picklebot_rows.csv> <s3_summary.csv> <out_dir>
"""
"""[v11 복사본 2026-12-07] 위 v10/v9 와 같은 로직. 다른 점: 환경변수 FMPT_CLASSES="class0,class1" (기본 "FF,SL") 로 class 이름을 받음
  (Cueto FF vs SI · SL vs SI 용). 기본값이면 원본과 결과가 같다.
"""
import os as _os
_CL = _os.environ.get("FMPT_CLASSES", "FF,SL").split(","); C0, C1 = _CL[0], _CL[1]   # v11: class0 = 0, class1 = 1

import sys
from pathlib import Path
import numpy as np, pandas as pd

ptf, pbf, s3f, out = map(Path, sys.argv[1:5]); out.mkdir(parents=True, exist_ok=True)
PT = pd.read_csv(ptf); PB = pd.read_csv(pbf); S3 = pd.read_csv(s3f)[["video_id", "style"]]

C = PB[["video_id", "source_row_id", "count", "inning", "batter"]].drop_duplicates("video_id")
bs = C["count"].str.extract(r"^(\d)-(\d)$").astype(float)
C["balls"], C["strikes"] = bs[0], bs[1]
inn = C["inning"].str.extract(r"^(Top|Bot)\s+(\d+)$")
C["inning_half"], C["inning_num"] = inn[0].str.lower(), inn[1].astype(float)
C["batter_side"] = C["batter"].str.extract(r"\(([LRS])\)\s*$")[0]
ctx = PT[["video_id", "game_pk", "split", "pitch_class", "include_main"]].merge(
    C[["video_id", "source_row_id", "balls", "strikes", "inning_num", "inning_half", "batter_side"]], on="video_id", how="left")
ctx = ctx.merge(S3.rename(columns={"style": "delivery_style_proxy"}), on="video_id", how="left")
ctx["delivery_style_proxy"] = ctx["delivery_style_proxy"].fillna("not_normalized")
miss = ctx[["balls", "strikes", "inning_num", "batter_side"]].isna().mean().round(4).to_dict()
ctx.drop(columns=["split", "pitch_class", "include_main"]).to_csv(out / "pitch_context_M0b.csv", index=False)

d = ctx[PT.split.ne("excluded_prior_test").values].copy()
d["count_state"] = np.where(d.strikes == 2, "two_strike", np.where(d.balls > d.strikes, "behind", np.where(d.balls < d.strikes, "ahead", "even")))
d.loc[d.balls.isna(), "count_state"] = "missing"
d["inning_grp"] = pd.cut(d.inning_num, [0, 3, 6, 20], labels=["1-3", "4-6", "7+"]).astype(str)
d["season"] = PT.loc[d.index, "season"].values
rows = []
for scope, D in [("cohort", d), ("main", d[d.include_main])]:
    for fac in ["delivery_style_proxy", "count_state", "strikes", "batter_side", "inning_grp", "inning_half", "season"]:
        g = D.groupby(fac).pitch_class.agg(n="size", C1_share=lambda x: (x == C1).mean())
        for lvl, r in g.iterrows():
            rows.append(dict(scope=scope, factor=fac, level=lvl, n=int(r.n), **{f"{C1}_share": round(r.C1_share, 3)}))
    rows.append(dict(scope=scope, factor="ALL", level="-", n=len(D), **{f"{C1}_share": round((D.pitch_class == C1).mean(), 3)}))
    rows.append(dict(scope=scope, factor="camera_view", level="unknown (원천 값 전부 unknown)", n=len(D), **{f"{C1}_share": np.nan}))
R = pd.DataFrame(rows); R.to_csv(out / "class_mix_by_factor.csv", index=False)
# train 메인: delivery 별 구종 (분석 담당이 층/공변량 판단에 쓰도록)
tm = d[d.include_main & PT.loc[d.index, "split"].eq("train").values]
X = pd.crosstab(tm.delivery_style_proxy, tm.pitch_class)
with open(out / "confound_report.txt", "w") as f:
    f.write(f"M0b context 결측 비율: {miss}\n\n")
    f.write(R.to_string(index=False) + "\n\n[train 메인 delivery × class]\n" + X.to_string() + "\n")
print(open(out / "confound_report.txt").read()[:6000])
