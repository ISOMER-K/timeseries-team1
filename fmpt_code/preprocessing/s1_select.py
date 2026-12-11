"""
단계 1: 클립 단위 선별

입력: 설정의 manifest + keypoint 파일 (io_adapters 로 읽음, 원본 fps 그대로)
출력: data/runs/<name>/s1_selection.csv  (manifest 전체 행 + 지표 + keep/analysis_set/exclude_reasons)

제외 규칙 (설정 stage1)
  no_file         keypoint 파일 없음 / 읽기 실패
  manifest_rule   manifest 열 값으로 제외 (manifest_exclude)
  no_motion       다리 들기 폭(lead knee) 또는 던지는 손목 최대 속도가 기준 분포의 no_motion_quantile 미만,
                  또는 손목 데이터 없음. 기준 분포 = (투수, fps 그룹)별 reference_filter 클립 (없으면 전체).
                  reference_exempt=True 이면 기준 클립 자신은 이 규칙에서 제외
  lower_body_out  양 발목 저신뢰 프레임 비율 > ankles_low 또는 박스 아래가 화면 끝에 닿은 비율 > bottom_cut
  tiny_box        박스 높이 중앙값 < tiny_box_frac × 이미지 높이
  view_outlier    같은 (투수, 경기) 중앙값 대비 박스 세로 위치 차이 > view_cy_frac × 이미지 높이
                  또는 박스 높이 log 차이 > view_logh (경기당 클립 ≥ min_game_n 일 때만)
  ※ 예전 버전의 slow_motion 규칙은 이벤트가 필요해서 단계 4 로 옮겼다 (fail = slow_motion)
사용법: python s1_select.py <config.yaml>
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from config import load_config, resolve
from io_adapters import load_manifest, read_clip
from skeletons import RJ
import ts_common as tc

_CFG = {}


def _init(cfg):
    _CFG["cfg"] = cfg


def metrics(row):
    """클립 1개의 선별 지표 (원본 fps, 정제 전 좌표)"""
    cfg = _CFG["cfg"]; thr = cfg["stage1"]["conf_thr"]
    try:
        c = read_clip(cfg, row)
    except Exception as e:                                   # 파일 없음·형식 오류
        return dict(video_id=row["video_id"], read_error=str(e)[:200])
    kp, sc, t, box = c["kp"], c["sc"], c["t"], c["box"]
    H = float(row["image_height"])
    cx = (box[:, 0] + box[:, 2]) / 2; cy = (box[:, 1] + box[:, 3]) / 2; h = box[:, 3] - box[:, 1]
    sh = kp[:, tc.SHOULDERS].mean(1); hp = kp[:, tc.HIPS].mean(1)
    torso = np.nanmedian(np.linalg.norm(sh - hp, axis=1))
    # 다리 들기 폭: (lead knee y − 골반 y) 의 98–2 백분위 범위 / torso
    knee_rel = kp[:, RJ["lead_knee"], 1] - hp[:, 1]
    knee_range = (np.nanpercentile(knee_rel, 98) - np.nanpercentile(knee_rel, 2)) / torso
    # 던지는 손목 속도 (torso/s), 저신뢰 제외, 3프레임 이동 중앙값
    w = kp[:, RJ["throw_wrist"]].copy(); w[sc[:, RJ["throw_wrist"]] < thr] = np.nan
    dt = np.diff(t).astype(float); dt[dt <= 0] = np.nan
    v = np.linalg.norm(np.diff(w, axis=0), axis=1) / dt / torso
    v_s = pd.Series(v).rolling(3, center=True, min_periods=2).median().to_numpy()
    peak_v = float(np.nanmax(v_s)) if np.isfinite(v_s).any() else np.nan
    ank_low = ((sc[:, RJ["lead_ankle"]] < thr) & (sc[:, RJ["back_ankle"]] < thr)).mean()
    return dict(video_id=row["video_id"], read_error="", n_frames=len(t), fps_native=c["fps"],
                box_from_keypoints=c["box_from_keypoints"],
                box_cx=np.nanmedian(cx), box_cy=np.nanmedian(cy), box_h=np.nanmedian(h),
                knee_range=knee_range, wrist_peak_speed=peak_v, both_ankles_low=ank_low,
                box_bottom_cut=np.mean(box[:, 3] > H - 3), torso_px_raw=torso, t_first=float(t[0]))


def run(cfg):
    P = tc.run_paths(cfg); st = cfg["stage1"]; log = []
    say = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))
    m = load_manifest(cfg)
    if st.get("include_query"):                              # 처리 대상 자체를 좁힘 (예: native 60fps 보조 run)
        n0 = len(m); m = m.query(st["include_query"]).reset_index(drop=True)
        say(f"include_query '{st['include_query']}': {n0} → {len(m)}")
    n_uid = m.pitch_uid.nunique()
    if n_uid < len(m):
        say(f"[주의] pitch_uid {n_uid}개 < 클립 {len(m)}개: 한 투구에 영상이 여러 개 → 집계·split 은 pitch_uid 단위로")
    has_file = m.file.notna()
    rows = [r for _, r in m[has_file].iterrows()]
    met = pd.DataFrame(tc.pmap(metrics, rows, chunksize=40, initializer=_init, initargs=(cfg,)))
    s = m.merge(met, on="video_id", how="left")
    s["fps_native"] = s["fps_native"].fillna(s["fps_manifest"])
    s["fps_group"] = (np.round(s.fps_native / 10) * 10)

    R = {}
    R["no_file"] = ~has_file.values | s.read_error.fillna("").ne("").values
    rule = pd.Series(False, index=s.index)
    for col, vals in (st.get("manifest_exclude") or {}).items():
        if col in s.columns:
            rule |= s[col].isin(vals)
    R["manifest_rule"] = rule.values
    # no_motion: (투수, fps 그룹)별 기준 분포
    ref = s.query(st["reference_filter"]) if st.get("reference_filter") else s
    ref = ref[~pd.Series(R["no_file"], index=s.index).loc[ref.index]]
    q = st["no_motion_quantile"]
    key = ["pitcher_id", "fps_group"]
    qk = ref.groupby(key).knee_range.quantile(q).rename("thr_knee")
    qv = ref.groupby(key).wrist_peak_speed.quantile(q).rename("thr_wrist")
    s = s.join(qk, on=key).join(qv, on=key)
    no_motion = (s.knee_range < s.thr_knee) | (s.wrist_peak_speed < s.thr_wrist) | (s.wrist_peak_speed.isna() & ~R["no_file"])
    if st.get("reference_filter") and st.get("reference_exempt", True):
        no_motion &= ~s.index.isin(ref.index)
    R["no_motion"] = no_motion.values
    H = s.image_height.astype(float)
    R["lower_body_out"] = ((s.both_ankles_low > st["ankles_low"]) | (s.box_bottom_cut > st["bottom_cut"])).values
    R["tiny_box"] = (s.box_h < st["tiny_box_frac"] * H).values
    gk = ["pitcher_id", "game_id"]
    valid = ~pd.Series(R["no_file"], index=s.index)
    g = s[valid].groupby(gk)
    s.loc[valid, "box_cy_dev"] = s.box_cy - g.box_cy.transform("median")
    s.loc[valid, "logh_dev"] = np.log(s.box_h) - g.box_h.transform(lambda x: np.log(x).median())
    s.loc[valid, "n_game"] = g.video_id.transform("size")
    ok_game = s.n_game >= st["min_game_n"]
    R["view_outlier"] = (ok_game & ((s.box_cy_dev.abs() > st["view_cy_frac"] * H) | (s.logh_dev.abs() > st["view_logh"]))).values
    R = pd.DataFrame(R, index=s.index).fillna(False).astype(bool)
    s["exclude_reasons"] = R.apply(lambda r: "|".join(r.index[r.values]), axis=1)
    s["keep"] = s.exclude_reasons.eq("")
    s["view_unverified"] = s.keep & ~ok_game.fillna(False)
    s["analysis_set"] = np.where(s.keep, "other", "excluded")
    assigned = pd.Series(False, index=s.index)
    for spec in st.get("analysis_sets") or []:
        hit = s.index.isin(s[s.keep].query(spec["query"]).index) & ~assigned
        s.loc[hit, "analysis_set"] = spec["name"]; assigned |= hit

    front = ["video_id", "pitch_uid", "pitcher_id", "throws", "pitch_type", "game_id", "group_source", "date", "season", "fps_native", "file",
             "keep", "analysis_set", "exclude_reasons", "view_unverified"]
    s = s[front + [c for c in s.columns if c not in front]]
    s.to_csv(P["s1_selection"], index=False)
    say(f"전체 {len(s)} | 유지 {int(s.keep.sum())} | 제외 {int((~s.keep).sum())}")
    say("[제외 사유별 (중복 포함)]\n" + R.sum().to_string())
    say("[분석 세트]\n" + s.analysis_set.value_counts().to_string())
    say("[투수별 유지]\n" + s[s.keep].groupby(["pitcher_id", "throws"]).size().to_string())
    tc.write_log(P["base"] / "s1_log.txt", log)
    return s


if __name__ == "__main__":
    run(load_config(sys.argv[1]))
