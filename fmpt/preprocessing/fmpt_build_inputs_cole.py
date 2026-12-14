"""Gerrit Cole FMPT 입력 만들기 (2026-12-07) — Cueto 때 손으로 만든 manifest_ids · context rows 와 같은 열로 만든다.

입력 (data/raw_cole/)
  manifest.csv                         추출본 raw/manifest.csv (132열, game_pk · at_bat · pitch_number 채워져 있음)
  meta/cole_statsapi_pitch_feed.csv    fmpt_pbp_to_pitch_feed.py 결과 (추출본에 보존된 MLB 경기 기록)
  keypoints/*.npz                      (있으면 raw_sha256 계산, 없으면 빈 값)
출력
  manifest_ids_cole_v1.csv   파이프라인 입력 (manifest + game_id · group_source · pitch_manifest · raw_sha256 · raw_version · keypoint_file_source · source_dataset)
  meta/cole_context_rows.csv context_confound 입력 (Cueto cueto_context_rows.csv 와 같은 열)
  meta/identity_check.txt    play_id → MLB 경기 기록 대조 결과 (game_pk · 타석 · 투구 번호 · 구종)
사용법: python preprocessing/fmpt_build_inputs_cole.py
"""
import hashlib
from pathlib import Path
import pandas as pd

R = Path("data/raw_cole")
DS = "mlb_pitch_dataset_v2_gerrit_cole_ff_si_20261104_gpu (user PC 게릿 콜 folder; FF·SI only)"
RAWV = "gerrit_cole ff_si v2 (2026-11-04, rtdetr_vitpose_picklebot2m_source_pts_v2, optimized)"

m = pd.read_csv(R / "manifest.csv", low_memory=False)
f = pd.read_csv(R / "meta/cole_statsapi_pitch_feed.csv")
j = m[["play_id", "game_pk", "at_bat_number", "pitch_number", "pitch"]].merge(f, on="play_id", how="left", suffixes=("", "_f"))
lines = [f"pitches {len(m)} | linked to MLB feed {int(j.game_pk_f.notna().sum())}",
         f"game_pk match {int((j.game_pk == j.game_pk_f).sum())} | at_bat match {int((j.at_bat_number == j.at_bat_number_f).sum())} | pitch_number match {int((j.pitch_number == j.pitch_number_f).sum())}",
         f"pitch type match {int((j.pitch == j.pitch_type_statsapi).sum())} (manifest vs MLB feed)",
         "crosstab manifest pitch × MLB pitch type:", pd.crosstab(j.pitch, j.pitch_type_statsapi.fillna("NA")).to_string()]
(R / "meta/identity_check.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
assert (j.game_pk == j.game_pk_f).all() and (j.pitch == j.pitch_type_statsapi).all()

out = m.copy()
out["keypoint_file_source"] = out["keypoint_file"]
name = out["keypoint_file"].astype(str).str.split("/").str[-1]
out["keypoint_file"] = ("keypoints/" + name).where(out["keypoint_file"].notna())
out["game_id"] = out["game_pk"].astype("int64").astype(str)
out["group_source"] = "game_pk"
out["pitch_manifest"] = out["pitch"]
def sha(p):
    if pd.isna(p): return None
    q = R / p
    return hashlib.sha256(q.read_bytes()).hexdigest() if q.exists() else None
out["raw_sha256"] = out["keypoint_file"].map(sha)
out["raw_version"] = RAWV
out["source_dataset"] = DS
miss = int((out.keypoint_file.notna() & out.raw_sha256.isna()).sum())
out.to_csv(R / "manifest_ids_cole_v1.csv", index=False)
print(f"manifest_ids_cole_v1.csv {len(out)} rows | keypoint listed {int(out.keypoint_file.notna().sum())} | file missing {miss}")

# context rows (Cueto 형식)
c = m[["play_id", "video_id", "date", "pitcher", "pitch", "video_link"]].merge(f, on="play_id", how="left")
half = c.half_inning.astype(str).str.lower().map({"top": "Top", "bottom": "Bot", "bot": "Bot"})
ctx = pd.DataFrame({
    "play_id": c.play_id, "game_date": c.date, "source_row_id": "statsapi_pbp_snapshot:" + c.play_id,
    "video_id": c.video_id, "shard": "statsapi", "row": -1, "date": c.date, "pitcher": c.pitcher, "pitch": c.pitch,
    "count": c.balls_pre.astype("Int64").astype(str) + "-" + c.strikes_pre.astype("Int64").astype(str),
    "inning": half + " " + c.inning.astype("Int64").astype(str),
    "batter": "statsapi batter " + c.batter_id.astype("Int64").astype(str) + "(" + c.batter_side.astype(str) + ")",
    "video_link": c.video_link, "pitch_result": c.pitch_desc_statsapi})
ctx.to_csv(R / "meta/cole_context_rows.csv", index=False)
print("cole_context_rows.csv", len(ctx), "| count NA", int(ctx["count"].str.contains("NA").sum()), "| inning NA", int(ctx.inning.isna().sum()))
