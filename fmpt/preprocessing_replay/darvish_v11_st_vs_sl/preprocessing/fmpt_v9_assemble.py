"""v9 FF vs SL(slider) 전달 묶음 보조 파일 (2026-11-27) — v7/v8 때 손으로 만들었던 파일들을 같은 형식으로 다시 만들고, SL 위험 점검 표를 추가.

1. features/pitch_context_M0b_full.csv : M0b (count · 이닝 · 타자 좌우) + statsapi 투구 전 아웃 · 주자 · 점수 · 타석/투구 번호 (play_id 정확 연결)
   → v8 의 같은 파일과 FF 행이 같은지 확인
2. game_class_support_main.csv · qc_counts_by_game.csv (v8 형식), development_games.csv · excluded_prior_test_games.csv (복사)
3. 위험 1 (시즌 혼재) 대응 분석 세트 열 → pitch_table.csv
     include_main_same_season : include_main & 시즌 2019–2023 (SL 이 있는 시즌. FF vs SL 의 메인 권장)
     include_main_same_game   : include_main & 그 경기 메인에 FF 와 SL 이 둘 다 있음 (민감도)
     qc_counts_by_season_class.csv : 시즌 × class 메인 수 · SL 비율
4. 위험 2 (SL 만 따로 추출) 점검 표 → qc/sl_vs_ff_extraction_compare.csv · .txt
     같은 시즌(2019–2023) · 60 fps 의 FF 와 SL 비교: 단계별 탈락률, 추출 품질 지표(manifest), PKH→FS 보간 · 저신뢰 비율, 이벤트 간격.
     (구종별 품질 보고일 뿐 모델 성능 아님)

사용법: python preprocessing/fmpt_v9_assemble.py <ffsl_delivery> <v8_delivery> <statsapi_feed.csv> <manifest_v9.csv> <split_check_dir>
"""
import sys, shutil
from pathlib import Path
import numpy as np, pandas as pd

D, V8, feedf, manf, scd = map(Path, sys.argv[1:6])
PT = pd.read_csv(D / "pitch_table.csv")
F = pd.read_csv(feedf)

# 1. M0b_full
M = pd.read_csv(D / "features/pitch_context_M0b.csv").merge(PT[["video_id", "play_id"]], on="video_id", how="left")
G = F[["play_id", "outs_pre", "on_1b_pre", "on_2b_pre", "on_3b_pre", "away_score_pre", "home_score_pre", "half_inning", "at_bat_number", "pitch_number"]]
M = M.merge(G, on="play_id", how="left")
M["runners_on"] = M[["on_1b_pre", "on_2b_pre", "on_3b_pre"]].sum(axis=1, min_count=1)
top = M.half_inning.eq("top")                       # 원정 공격 = Darvish 팀이 홈 수비
M["score_diff_pitcher_team"] = np.where(top, M.home_score_pre - M.away_score_pre, M.away_score_pre - M.home_score_pre)
M.loc[M.half_inning.isna(), "score_diff_pitcher_team"] = np.nan
cols = ["video_id", "source_row_id", "play_id", "balls", "strikes", "inning_num", "inning_half", "batter_side", "outs_pre", "on_1b_pre", "on_2b_pre",
        "on_3b_pre", "runners_on", "score_diff_pitcher_team", "at_bat_number", "pitch_number", "delivery_style_proxy"]
M = M[cols]
M.to_csv(D / "features/pitch_context_M0b_full.csv", index=False)
old = pd.read_csv(V8 / "features/pitch_context_M0b_full.csv").set_index("video_id")
ff = PT[PT.pitch_type_raw.eq("FF")].video_id
a, b = M.set_index("video_id").loc[ff], old.loc[ff]
def _eq(x, y):
    xn, yn = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
    if xn.notna().any(): return bool(((xn == yn) | (xn.isna() & yn.isna())).all())
    return bool(((x.astype(str) == y.astype(str)) | (x.isna() & y.isna())).all())
same = {c: _eq(a[c], b[c]) for c in cols[1:]}
print("[M0b_full] FF 행 v8 와 같음:", all(same.values()), {k: v for k, v in same.items() if not v})

# 2. 경기 표 · 목록
mm = PT[PT.include_main]
g = mm.pivot_table(index=["split", "game_pk"], columns="pitch_class", values="video_id", aggfunc="count", fill_value=0).reset_index()
for c in ["FF", "SL"]:
    if c not in g: g[c] = 0
g["both"] = (g.FF > 0) & (g.SL > 0); g["min_class_n"] = g[["FF", "SL"]].min(axis=1)
g[["split", "game_pk", "FF", "SL", "both", "min_class_n"]].sort_values(["split", "game_pk"]).to_csv(D / "game_class_support_main.csv", index=False)
q = PT.groupby(["game_pk", "game_date", "season", "split"]).apply(lambda d: pd.Series({
    "raw_FF": (d.pitch_class == "FF").sum(), "raw_SL": (d.pitch_class == "SL").sum(),
    "bank_FF": (d.bank_included & d.pitch_class.eq("FF")).sum(), "bank_SL": (d.bank_included & d.pitch_class.eq("SL")).sum(),
    "main_FF": (d.include_main & d.pitch_class.eq("FF")).sum(), "main_SL": (d.include_main & d.pitch_class.eq("SL")).sum()})).reset_index()
st = PT.pivot_table(index="game_pk", columns="final_stage", values="video_id", aggfunc="count", fill_value=0).add_prefix("n_").reset_index()
q.merge(st, on="game_pk", how="left").fillna(0).to_csv(D / "qc_counts_by_game.csv", index=False)
for f in ["development_games.csv", "excluded_prior_test_games.csv"]:
    shutil.copy(scd / f, D / f)

# 3. 위험 1 대응 세트
SEAS = list(range(2019, 2024))
PT["include_main_same_season"] = PT.include_main & PT.season.isin(SEAS)
both = set(g[g.both].game_pk)
PT["include_main_same_game"] = PT.include_main & PT.game_pk.isin(both)
PT.to_csv(D / "pitch_table.csv", index=False)
ss = PT[PT.include_main].groupby(["season", "pitch_class"]).size().unstack(fill_value=0)
ss["SL_share"] = (ss.SL / ss.sum(axis=1)).round(3); ss.to_csv(D / "qc_counts_by_season_class.csv")
sets = ["include_main", "include_main_same_season", "include_main_same_game"]
cnt = PT.groupby(["split", "pitch_class"])[sets].sum()
print("[분석 세트]\n" + cnt.to_string())

# 4. 위험 2 점검
man = pd.read_csv(manf, low_memory=False).set_index("video_id")
pf = pd.read_csv(D / "qc/pose_quality_pitch_flags.csv").set_index("video_id")
ev = None
Z = PT[PT.season.isin(SEAS) & PT.fps_class.eq("60fps") & PT.split.ne("excluded_prior_test")].copy()
for c in ["mean_keypoint_confidence", "pose_valid_ratio", "pose_confident_joint_ratio", "throwing_arm_confident_ratio",
          "throwing_arm_contiguous_valid_ratio", "pitcher_detection_success_rate", "detector_miss_ratio", "raw_frame_count", "segment_duration_seconds"]:
    Z[c] = Z.video_id.map(man[c]) if c in man else np.nan
num_pf = [c for c in pf.columns if pf[c].dtype.kind in "fi" and c not in ("game_pk",)]
for c in num_pf:
    Z["pf_" + c] = Z.video_id.map(pf[c])
rows = []
for c, d in Z.groupby("pitch_class"):
    r = dict(pitch_class=c, n=len(d))
    for stg in ["no_keypoint", "s1_drop", "s4_detect_fail", "fs_missing", "pkh_fs_out_of_range", "kp_nan", "coverage_fail", "rescued_br_fail",
                "fs_early", "fs_late", "fs_ankle_high", "label_conflict", "main"]:
        r[f"rate_{stg}"] = round(float((d.final_stage == stg).mean()), 4)
    for col in [x for x in Z.columns if x in man.columns or x.startswith("pf_")] + ["d_fs_br_ms", "fs_ankle_height"]:
        if col in d and d[col].dtype.kind in "fi":
            r[f"median_{col}"] = round(float(d[col].median()), 4)
    rows.append(r)
C = pd.DataFrame(rows).set_index("pitch_class").T
C["SL_minus_FF"] = pd.to_numeric(C.get("SL"), errors="coerce") - pd.to_numeric(C.get("FF"), errors="coerce")
C.to_csv(D / "qc/sl_vs_ff_extraction_compare.csv")
with open(D / "qc/sl_vs_ff_extraction_compare.txt", "w") as f:
    f.write("위험 2 점검: 같은 시즌(2019–2023) · 60 fps · 과거 FML test 경기 제외 FF vs SL. 구종별 품질 보고 (모델 성능 아님)\n"
            "SL 은 11/26 따로 추출 (pose-qc-v2, optimized mode), FF 는 11/23 추출 (pose-qc-v1). pose · detector 모델 revision 은 같음.\n\n")
    f.write(C.to_string() + "\n")
print(C.to_string())
