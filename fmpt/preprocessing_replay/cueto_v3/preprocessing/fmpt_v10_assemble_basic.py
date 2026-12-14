"""다른 투수용 보조 파일 (2026-11-30, Cueto) — fmpt_v9_assemble.py 의 공통 부분만 (Darvish SL 전용 시즌 세트 · 추출 비교는 뺌).
features/pitch_context_M0b_full.csv (M0b + PBP 투구 전 아웃 · 주자 · 점수 · 타석/투구 번호), game_class_support_main.csv, qc_counts_by_game.csv.
사용법: python preprocessing/fmpt_v10_assemble_basic.py <delivery> <pitch_feed.csv>
"""
import sys
import numpy as np, pandas as pd
D, feed = sys.argv[1], sys.argv[2]
PT = pd.read_csv(f"{D}/pitch_table.csv"); F = pd.read_csv(feed)
M = pd.read_csv(f"{D}/features/pitch_context_M0b.csv").merge(PT[["video_id", "play_id"]], on="video_id", how="left")
M = M.merge(F[["play_id", "outs_pre", "on_1b_pre", "on_2b_pre", "on_3b_pre", "away_score_pre", "home_score_pre", "half_inning", "at_bat_number", "pitch_number"]], on="play_id", how="left")
M["runners_on"] = M[["on_1b_pre", "on_2b_pre", "on_3b_pre"]].sum(axis=1, min_count=1)
M["score_diff_pitcher_team"] = np.where(M.half_inning.eq("top"), M.home_score_pre - M.away_score_pre, M.away_score_pre - M.home_score_pre)
cols = ["video_id", "source_row_id", "play_id", "balls", "strikes", "inning_num", "inning_half", "batter_side", "outs_pre", "on_1b_pre", "on_2b_pre", "on_3b_pre",
        "runners_on", "score_diff_pitcher_team", "at_bat_number", "pitch_number", "delivery_style_proxy"]
M[cols].to_csv(f"{D}/features/pitch_context_M0b_full.csv", index=False)
mm = PT[PT.include_main]
g = mm.pivot_table(index=["split", "game_pk"], columns="pitch_class", values="video_id", aggfunc="count", fill_value=0).reset_index()
g["both"] = (g.FF > 0) & (g.SL > 0); g["min_class_n"] = g[["FF", "SL"]].min(axis=1); g.to_csv(f"{D}/game_class_support_main.csv", index=False)
st = PT.pivot_table(index="game_pk", columns="final_stage", values="video_id", aggfunc="count", fill_value=0).add_prefix("n_").reset_index()
q = PT.groupby(["game_pk", "game_date", "season", "split"]).agg(raw_FF=("pitch_class", lambda x: (x == "FF").sum()), raw_SL=("pitch_class", lambda x: (x == "SL").sum())).reset_index()
q.merge(st, on="game_pk").to_csv(f"{D}/qc_counts_by_game.csv", index=False)
print("M0b_full", len(M), "| games both", int(g.both.sum()), "/", len(g))
