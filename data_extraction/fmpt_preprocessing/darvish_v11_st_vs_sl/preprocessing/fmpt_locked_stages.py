"""v9 (FF + ST + SL) 용 단계 1 · 4 실행기 — 기존 s1_select.py · s4_events.py 는 고치지 않고 불러서 쓴다 (2026-11-27).

목적: SL(slider, 11/26 따로 추출) 을 넣어도 FF · ST 의 선별 · 이벤트 판정이 v6 와 똑같도록, 투구 집단에서 계산하던 기준을
      v6 에서 고정한 값으로 쓴다 (SL 을 보고 기준을 다시 맞추지 않음).
  단계 1: no_motion 기준 (투수 × fps 그룹 1% 분위수), view_outlier 기준 (경기별 박스 위치 · 높이 중앙값, 경기 클립 수)
          → v6 s1_selection.csv 의 값. v6 에 있던 투구는 판정이 v6 와 같은지 확인 (지표 값도 비교).
  단계 4: 구간 정상 범위 (투수 × 시즌, train 경기) → v6 s4_interval_ranges.csv 의 lower/upper 그대로.
사용법: python preprocessing/fmpt_locked_stages.py <config_v9.yaml> <v6_run_dir> s1|s4
"""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from config import load_config
import ts_common as tc

cfg = load_config(sys.argv[1]); V6 = Path(sys.argv[2]); stage = sys.argv[3]
P = tc.run_paths(cfg)

if stage == "s1":
    import s1_select
    s = s1_select.run(cfg)                                    # 지표 계산 (판정은 아래에서 고정 기준으로 다시)
    st = cfg["stage1"]; o = pd.read_csv(V6 / "s1_selection.csv")
    old = s.video_id.isin(o.video_id)
    # 1) v6 에 있던 투구: 지표 동일 확인 후 v6 판정 그대로
    oi = o.set_index("video_id"); si = s.set_index("video_id")
    chk = {}
    for c in ["knee_range", "wrist_peak_speed", "box_cy", "box_h", "both_ankles_low", "box_bottom_cut"]:
        a, b = si.loc[oi.index, c].to_numpy(float), oi[c].to_numpy(float)
        chk[c] = bool(np.allclose(a, b, equal_nan=True, rtol=1e-6, atol=1e-9))
    print("[v6 투구 지표 동일]", chk); assert all(chk.values())
    # 2) 고정 기준
    thr = o.dropna(subset=["thr_knee"]).groupby(["pitcher_id", "fps_group"])[["thr_knee", "thr_wrist"]].first()
    o["game_id"] = o.game_id.astype(str); s["game_id"] = s.game_id.astype(str)
    v = o[o.exclude_reasons.fillna("").str.contains("no_file") == False]
    gmed = v.groupby(["pitcher_id", "game_id"]).agg(cy_med=("box_cy", "median"), logh_med=("box_h", lambda x: np.log(x).median()),
                                                     n_game_v6=("video_id", "size"))
    n = s[~old].copy()
    n = n.drop(columns=["thr_knee", "thr_wrist"]).join(thr, on=["pitcher_id", "fps_group"]).join(gmed, on=["pitcher_id", "game_id"])
    H = n.image_height.astype(float)
    nofile = n.read_error.fillna("").ne("") | n.file.isna()
    R = pd.DataFrame(index=n.index)
    R["no_file"] = nofile
    rule = pd.Series(False, index=n.index)
    for col, vals in (st.get("manifest_exclude") or {}).items():
        if col in n: rule |= n[col].isin(vals)
    R["manifest_rule"] = rule
    R["no_motion"] = ((n.knee_range < n.thr_knee) | (n.wrist_peak_speed < n.thr_wrist) | (n.wrist_peak_speed.isna() & ~nofile))
    R["lower_body_out"] = (n.both_ankles_low > st["ankles_low"]) | (n.box_bottom_cut > st["bottom_cut"])
    R["tiny_box"] = n.box_h < st["tiny_box_frac"] * H
    n["box_cy_dev"] = n.box_cy - n.cy_med; n["logh_dev"] = np.log(n.box_h) - n.logh_med
    n["n_game"] = n.n_game_v6                                  # 경기 기준값 = v6 (새 투구는 기준에 안 들어감)
    ok_game = n.n_game >= st["min_game_n"]
    R["view_outlier"] = ok_game & ((n.box_cy_dev.abs() > st["view_cy_frac"] * H) | (n.logh_dev.abs() > st["view_logh"]))
    R = R.fillna(False).astype(bool)
    n["exclude_reasons"] = R.apply(lambda r: "|".join(r.index[r.values]), axis=1)
    n["keep"] = n.exclude_reasons.eq(""); n["view_unverified"] = n.keep & ~ok_game.fillna(False)
    n["analysis_set"] = np.where(n.keep, "other", "excluded")
    assigned = pd.Series(False, index=n.index)
    for spec in st.get("analysis_sets") or []:
        hit = n.index.isin(n[n.keep].query(spec["query"]).index) & ~assigned
        n.loc[hit, "analysis_set"] = spec["name"]; assigned |= hit
    n = n.drop(columns=["cy_med", "logh_med", "n_game_v6"])
    keepcols = ["keep", "analysis_set", "exclude_reasons", "view_unverified", "thr_knee", "thr_wrist", "box_cy_dev", "logh_dev", "n_game"]
    s_old = s[old].drop(columns=keepcols).merge(o[["video_id"] + keepcols], on="video_id", how="left")
    # v6 의 analysis_set 이름을 v9 이름으로 (FF/ST 는 v9 세트에 그대로 들어감)
    names = [x["name"] for x in st["analysis_sets"]]
    s_old.loc[s_old.analysis_set.str.startswith("main_"), "analysis_set"] = names[0]
    out = pd.concat([s_old, n[s_old.columns]], ignore_index=True)
    out["s1_threshold_source"] = np.where(out.video_id.isin(o.video_id), "v6 decision (identical metrics)", "v6 locked thresholds")
    out.to_csv(P["s1_selection"], index=False)
    print("[SL 등 새 투구 판정]\n" + n.groupby("pitch_type").exclude_reasons.value_counts().to_string())
    print("[v9 분석 세트]\n" + out.analysis_set.value_counts().to_string())

elif stage == "s4":
    import s4_events
    L = pd.read_csv(V6 / "s4_interval_ranges.csv")
    def apply_locked(ev, p):
        det_mask = ev.fail.fillna("") == ""
        ev["range_fit_scope"] = f"locked from {V6.name}/s4_interval_ranges.csv (train games, v6)"
        key = ev[p["range_group_by"]].astype(str).agg("|".join, axis=1)
        for col in ["d_onset_pkh_ms", "d_pkh_fs_ms", "d_fs_br_ms", "d_pkh_br_ms"]:
            r = L[L.interval == col].set_index("group")
            miss = set(key[det_mask]) - set(r.index)
            assert not miss, f"v6 범위에 없는 그룹 {miss}"
            ev["ok_" + col.replace("d_", "").replace("_ms", "")] = (ev[col] >= key.map(r.lower)) & (ev[col] <= key.map(r.upper))
        ev["ok_fs"] = ev.ok_pkh_fs & ev.ok_fs_br
        ev["use_release_align"] = det_mask & ev.ok_pkh_br & (ev.pre_release_sec.fillna(0) >= p["release_align_min_sec"]) & \
                                  (ev.wrist_nan_near_br.fillna(99) == 0)
        ev["use_phase_norm"] = ev.use_release_align & ev.onset_idx.notna() & ev.ok_onset_pkh
        ev["use_stance_norm"] = det_mask & ev.stance_ok.fillna(False).astype(bool)
        rescue = bool(p.get("fmpt_rescue_br_fail", True))
        ok_pkh_br = ev.ok_pkh_br.fillna(False).astype(bool)
        ok_pkh_fs = ev.ok_pkh_fs.fillna(False).astype(bool) & ev.fs_idx.notna()
        ev["step3_target"] = det_mask & (ok_pkh_br | (ok_pkh_fs if rescue else False))
        ev["rescued_br_fail"] = ev.step3_target & ~ok_pkh_br
        return ev, L.copy()
    s4_events.apply_ranges = apply_locked
    ev = s4_events.run(cfg)
    o = pd.read_csv(V6 / "s4_events.csv").set_index("video_id")
    e = ev.set_index("video_id").loc[o.index]
    cols = [c for c in o.columns if c not in ("range_fit_scope", "analysis_set")]
    diff = {c: int((~((e[c] == o[c]) | (e[c].isna() & o[c].isna()))).sum()) for c in cols}
    bad = {k: v for k, v in diff.items() if v}
    print("[v6 투구 s4 결과 차이 열]", bad or "없음 (완전히 같음)")
