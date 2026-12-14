"""같은 시즌 · 같은 경기 분석 세트 (2026-12-07, Cole 용) — fmpt_v11_assemble_darvish.py 3번 블록과 같은 정의, 시즌 범위만 인자로.
include_main_same_season = include_main & season in [start, end] / include_main_same_game = include_main & 두 구종이 모두 메인에 있는 경기.
qc_counts_by_season_class.csv 도 씀. 사용법: python preprocessing/fmpt_v11_season_sets.py <delivery> <start> <end>
"""
import os, sys
from pathlib import Path
import pandas as pd
C0, C1 = os.environ.get("FMPT_CLASSES", "FF,SL").split(",")
D, a, b = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
PT = pd.read_csv(D / "pitch_table.csv")
g = pd.read_csv(D / "game_class_support_main.csv")
PT["include_main_same_season"] = PT.include_main & PT.season.between(a, b)
PT["include_main_same_game"] = PT.include_main & PT.game_pk.isin(set(g[g.both].game_pk))
PT.to_csv(D / "pitch_table.csv", index=False)
ss = PT[PT.include_main].groupby(["season", "pitch_class"]).size().unstack(fill_value=0)
ss[f"{C1}_share"] = (ss.get(C1, 0) / ss.sum(axis=1)).round(3); ss.to_csv(D / "qc_counts_by_season_class.csv")
print(PT.groupby(["split", "pitch_class"])[["include_main", "include_main_same_season", "include_main_same_game"]].sum().to_string())
