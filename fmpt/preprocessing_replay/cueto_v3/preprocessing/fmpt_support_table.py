"""
FMPT T01: FF / ST(→SL) 수량표 + 구종과 섞인 요인(confound) 점검 + FS 검출 진단  (읽기 전용, 2026-11-25)

입력: data/raw/manifest_ids.csv, data/runs/<run>/s1_selection.csv, s4_events.csv, s3_summary.csv,
      data/features_fmpt/<run>/<bank>/fmpt_c9_scalar.csv, fmpt_c9_eligibility.csv
출력: data/cohort/fmpt_ff_st_20261125/<run>/
  funnel_by_class_fps.csv     단계별 남은 수 (class × fps)
  support_by_season.csv       시즌 × class (bank 포함 / 임시 메인)
  support_by_game.csv         경기별 FF·SL 수 (game_id = date proxy, 임시)
  game_summary.txt            경기 수 · 두 구종 경기 · 경기당 투구
  confound_by_class.csv       QC · 촬영 요인 비율을 class(× fps) 별로
  fs_detection_diag.csv       FS 검출 방식 · 실패 원인 진단 (class × fps)
  support_log.txt
임시 메인 = bank 포함 & FS 조기 의심 아님(임시 250 ms) & BR 실패 구제 아님 & key pose NaN 없음.
  (FS 기준은 split 후 fmpt_fs_rule.py 로 학습 경기만 보고 고정 → 이 수는 바뀔 수 있다)
구종별 동작 feature 값은 보지 않는다 (QC · 수량 · 촬영 조건만).
사용법: python preprocessing/fmpt_support_table.py [run_name] [bank_version]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "yu_darvish_fmpt_v1"
BANK = sys.argv[2] if len(sys.argv) > 2 else "fmpt_c9_v1"
OUT = ROOT / "data" / "cohort" / "fmpt_ff_st_20261125" / RUN
CMAP = {"FF": "FF", "ST": "SL"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = []; say = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))
    R = ROOT / "data" / "runs" / RUN; B = ROOT / "data" / "features_fmpt" / RUN / BANK
    m = pd.read_csv(ROOT / "data" / "raw" / "manifest_ids.csv", low_memory=False)
    m = m[m.pitch.isin(CMAP)].copy()
    m["pitch_class"] = m.pitch.map(CMAP); m["fps_class"] = np.select([m.fps > 45, m.fps > 0], ["60fps", "30fps"], "fps_unknown")   # 추출 실패 클립은 fps 없음
    s1 = pd.read_csv(R / "s1_selection.csv", low_memory=False)[["video_id", "keep", "exclude_reasons"]]
    ev = pd.read_csv(R / "s4_events.csv")
    S = pd.read_csv(B / "fmpt_c9_scalar.csv", low_memory=False)
    d = m.merge(s1, on="video_id", how="left").merge(
        ev[["video_id", "fail", "pkh_idx", "fs_idx", "br_idx", "fs_method", "ok_pkh_fs", "ok_pkh_br", "ok_fs_br", "d_fs_br_ms",
            "step3_target", "rescued_br_fail"]], on="video_id", how="left")
    d = d.merge(S[["video_id", "qc_fs_early_suspect", "qc_upstream_post_fs", "qc_any_nan_kp", "L_source"]], on="video_id", how="left")
    d["in_bank"] = d.video_id.isin(S.video_id)

    # ------------------------------------------------ 1. 단계별 수량
    st = {
        "raw_manifest": pd.Series(True, index=d.index),
        "keypoint_file": d.keypoint_file.notna(),
        "s1_keep": d.keep.fillna(False).astype(bool),
        "s4_detect": d.keep.fillna(False).astype(bool) & d.pkh_idx.notna() & d.fail.fillna("").eq(""),
    }
    st["fs_found"] = st["s4_detect"] & d.fs_idx.notna()
    st["pkh_fs_ok"] = st["fs_found"] & d.ok_pkh_fs.fillna(False).astype(bool)
    st["bank_included"] = d.in_bank
    st["not_fs_early"] = d.in_bank & ~d.qc_fs_early_suspect.fillna(False).astype(bool)
    st["main_provisional"] = st["not_fs_early"] & ~d.rescued_br_fail.fillna(False).astype(bool) & ~d.qc_any_nan_kp.fillna(False).astype(bool)
    st["main_causal_sens"] = st["main_provisional"] & ~d.qc_upstream_post_fs.fillna(False).astype(bool)
    rows = []
    for (c, f), g in d.groupby(["pitch_class", "fps_class"]):
        rows.append({"pitch_class": c, "fps_class": f, **{k: int(v[g.index].sum()) for k, v in st.items()}})
    F = pd.DataFrame(rows)
    tot = F.groupby("pitch_class").sum(numeric_only=True).reset_index(); tot["fps_class"] = "all"
    F = pd.concat([F, tot]).sort_values(["pitch_class", "fps_class"])
    F.to_csv(OUT / "funnel_by_class_fps.csv", index=False)
    say("[1. 단계별 남은 수 (class × fps)]\n" + F.to_string(index=False))

    # ------------------------------------------------ 2. 시즌
    d["main_provisional"] = st["main_provisional"]
    Sz = d.groupby(["season", "fps_class", "pitch_class"]).agg(raw=("video_id", "size"), bank=("in_bank", "sum"),
                                                               main=("main_provisional", "sum")).unstack("pitch_class")
    Sz.columns = [f"{a}_{b}" for a, b in Sz.columns]; Sz = Sz.reset_index()
    Sz.to_csv(OUT / "support_by_season.csv", index=False)
    say("\n[2. 시즌 × class]\n" + Sz.to_string(index=False))

    # ------------------------------------------------ 3. 경기
    mm = d[d.main_provisional]
    G = mm.groupby(["game_id", "season", "fps_class", "pitch_class"]).size().unstack("pitch_class", fill_value=0).reset_index()
    for c in ["FF", "SL"]:
        G[c] = G.get(c, 0)
    G["both"] = (G.FF > 0) & (G.SL > 0); G.to_csv(OUT / "support_by_game.csv", index=False)
    txt = [f"game_id 출처: {d.group_source.unique().tolist()} (date_proxy 면 임시 — 검증된 game_pk 로 바꾼 뒤 다시 계산)",
           f"임시 메인 경기 수 {len(G)} | 두 구종 모두 있는 경기 {int(G.both.sum())} | FF 만 {int(((G.FF > 0) & (G.SL == 0)).sum())} "
           f"| SL 만 {int(((G.SL > 0) & (G.FF == 0)).sum())}"]
    for f, g in G.groupby("fps_class"):
        txt.append(f"  {f}: 경기 {len(g)}, 두 구종 {int(g.both.sum())}, 경기당 FF 중앙값 {g.FF.median():.0f} (범위 {g.FF.min()}–{g.FF.max()}), "
                   f"SL 중앙값 {g.SL.median():.0f} (범위 {g.SL.min()}–{g.SL.max()}), 두 구종 경기 투구 {int(g[g.both][['FF', 'SL']].sum().sum())}")
    for k in (3, 5):
        txt.append(f"  두 구종 각각 ≥{k}개 경기: {int(((G.FF >= k) & (G.SL >= k)).sum())}")
    (OUT / "game_summary.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    say("\n[3. 경기]\n" + "\n".join(txt))

    # ------------------------------------------------ 4. confound (QC · 촬영 요인 비율 by class × fps)
    d["no_keypoint"] = d.keypoint_file.isna()
    reasons = ["view_outlier", "no_motion", "lower_body_out", "tiny_box", "manifest_rule"]
    for r_ in reasons:
        d[f"s1_{r_}"] = d.exclude_reasons.fillna("").astype(str).str.contains(r_)
    det = st["s4_detect"]
    d["fs_missing_given_detect"] = np.where(det, d.fs_idx.isna(), np.nan)
    d["fs_fallback_given_found"] = np.where(st["fs_found"], d.fs_method.eq("ankle_speed"), np.nan)
    d["rescued_given_bank"] = np.where(d.in_bank, d.rescued_br_fail.fillna(False), np.nan)
    d["fs_early_given_bank"] = np.where(d.in_bank, d.qc_fs_early_suspect, np.nan)
    d["upstream_given_bank"] = np.where(d.in_bank, d.qc_upstream_post_fs, np.nan)
    d["L_game_median_given_bank"] = np.where(d.in_bank, d.L_source.eq("game_median"), np.nan)
    d["camera_view_review"] = d.camera_view_review_required.astype(str).str.lower().eq("true") if "camera_view_review_required" in d else np.nan
    flags = ["no_keypoint"] + [f"s1_{r}" for r in reasons] + ["fs_missing_given_detect", "fs_fallback_given_found", "fs_early_given_bank",
                                                               "rescued_given_bank", "upstream_given_bank", "L_game_median_given_bank",
                                                               "camera_view_review"]
    C = d.groupby(["fps_class", "pitch_class"])[flags].mean().T.round(3)
    C.columns = [f"{a}_{b}" for a, b in C.columns]
    for f in ["30fps", "60fps"]:
        if f"{f}_FF" in C and f"{f}_SL" in C:
            C[f"{f}_diff_SL_minus_FF"] = (C[f"{f}_SL"] - C[f"{f}_FF"]).round(3)
    C.index.name = "rate"; C.reset_index().to_csv(OUT / "confound_by_class.csv", index=False)
    say("\n[4. 구종과 섞인 요인: 비율 (class × fps)]\n" + C.to_string())
    cv = pd.crosstab([d.fps_class, d.camera_view.fillna("NA")], d.pitch_class)
    say("\n[4b. camera_view × class]\n" + cv.to_string())

    # ------------------------------------------------ 5. FS 검출 진단
    det_d = d[det].copy()
    clean = R / "clean"
    post_br = []
    for v, b in zip(det_d.video_id, det_d.br_idx):
        if not np.isfinite(b):
            post_br.append(np.nan); continue
        with np.load(clean / f"{v}.npz") as z:
            post_br.append(len(z["timestamps_sec"]) - 1 - int(b))
    det_d["frames_after_br"] = post_br
    det_d["fs_method"] = det_d.fs_method.fillna("none")
    D = det_d.groupby(["fps_class", "pitch_class", "fs_method"]).agg(
        n=("video_id", "size"), median_frames_after_br=("frames_after_br", "median"),
        share_lt_ground_win=("frames_after_br", lambda x: float((x < 9).mean())),   # 0.3 s × 30 fps = 9 frame
        fs_early_rate=("qc_fs_early_suspect", lambda x: float(x.dropna().astype(bool).mean()) if x.notna().any() else np.nan)).reset_index()
    D.to_csv(OUT / "fs_detection_diag.csv", index=False)
    say("\n[5. FS 검출 방식 진단 (frames_after_br: BR* 이후 남은 frame, 착지 위치 계산에 9 frame 필요)]\n" + D.round(3).to_string(index=False))
    (OUT / "support_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    say(f"\n저장: {OUT}")


if __name__ == "__main__":
    main()
