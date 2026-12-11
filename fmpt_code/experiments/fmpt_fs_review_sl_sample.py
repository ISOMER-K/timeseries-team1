"""SL(slider) FS 영상 판독 표본 + 판독 도구 (2026-11-27) — 11/26 FF/ST 판독과 같은 도구 · 같은 기준.

표본 (train 경기 SL 만, seed 20261127, 결과 보기 전 고정): 메인 20 + QC 로 뺀 투구 20 (fs_early 7 · fs_late 6 · fs_ankle_high 7).
  → "메인 자동 FS 가 사람 판독과 맞나" 와 "QC 가 틀린 FS 를 제대로 거르나" 를 SL 에서도 확인.
판독자에게는 순서를 섞고 QC 상태 · 자동 FS 시각을 숨김 (도구 시작 위치 = 자동 FS 0.6 s 전, v7 과 같음).
출력: <out>/fs_review_tool_sl.html (판독 도구), review_blind_sl.json, review_sample_key_sl.csv (판독 끝나기 전에 열지 말 것)
사용법: python preprocessing/fmpt_fs_review_sl_sample.py <ff_vs_sl_delivery> <run_dir> <manifest_v9.csv> <v7_tool.html> <out_dir>
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

D, R, manf, tool, out = map(Path, sys.argv[1:6]); out.mkdir(parents=True, exist_ok=True)
PT = pd.read_csv(D / "pitch_table.csv"); ev = pd.read_csv(R / "s4_events.csv")[["video_id", "t_fs", "fs_idx"]]
man = pd.read_csv(manf, low_memory=False)[["video_id", "resolved_video_url"]]
T = PT[PT.pitch_type_raw.eq("SL") & PT.split.eq("train")].merge(ev, on="video_id").merge(man, on="video_id")
T = T[T.t_fs.notna() & T.resolved_video_url.notna()]
rng = np.random.default_rng(20261127)
plan = {"main": 20, "fs_early": 7, "fs_late": 6, "fs_ankle_high": 7}
parts = []
for stg, n in plan.items():
    c = T[T.final_stage.eq(stg)]
    parts.append(c.iloc[rng.choice(len(c), size=min(n, len(c)), replace=False)].assign(sample="main" if stg == "main" else "qc_excluded"))
K = pd.concat(parts).iloc[rng.permutation(sum(len(p) for p in parts))].reset_index(drop=True)
K["review_id"] = [f"S{i + 1:02d}" for i in range(len(K))]
K["t0"] = (K.t_fs - 0.6).clip(lower=0).round(3)
L = [dict(id=r.review_id, url=r.resolved_video_url, t0=float(r.t0)) for r in K.itertuples()]
json.dump(L, open(out / "review_blind_sl.json", "w"), indent=1)
K[["review_id", "video_id", "play_id", "game_pk", "season", "split", "pitch_type_raw", "final_stage", "stage_detail", "sample",
   "fs_idx", "t_fs", "d_fs_br_ms", "fs_ankle_height", "fs_method", "resolved_video_url"]].to_csv(out / "review_sample_key_sl.csv", index=False)
h = tool.read_text(encoding="utf-8")
i0 = h.index("const L="); i1 = h.index(";const FPS")
h = h[:i0] + "const L=" + json.dumps(L) + h[i1:]
h = h.replace("localStorage.getItem('fmpt_fs_review')", "localStorage.getItem('fmpt_fs_review_sl')").replace(
    "localStorage.setItem('fmpt_fs_review',", "localStorage.setItem('fmpt_fs_review_sl',").replace(
    "a.download='fs_video_review_result.csv'", "a.download='fs_video_review_result_sl.csv'").replace(
    "<title>FMPT FS 영상 판독 (구종 가림)</title>", "<title>FMPT FS 영상 판독 — SL(slider) 40개</title>").replace(
    "FMPT · Darvish FS(앞발 착지) 영상 판독 — 구종 · 자동 결과는 숨김", "FMPT · Darvish SL(slider) FS(앞발 착지) 영상 판독 — QC 상태 · 자동 결과는 숨김")
assert "fmpt_fs_review_sl" in h and "result_sl.csv" in h
(out / "fs_review_tool_sl.html").write_text(h, encoding="utf-8")
print(K.groupby(["sample", "final_stage"]).size().to_string(), "\n총", len(K))
