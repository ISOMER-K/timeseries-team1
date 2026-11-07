"""
단계 4: 이벤트 검출 (정제 좌표, role 관절 기준 → 좌투수·우투수 공통)

  PKH   다리 최고점 : 골반 기준 lead knee 높이 최대
  onset 동작 시작   : PKH 이전, 무릎이 '정지 높이 + 진폭 onset_frac' 를 마지막으로 넘는 순간 (없을 수 있음)
  BR    release proxy (BR*): PKH + br_window_sec 안에서 throw wrist 속도 최대. 실제 ball release 측정값이 아님.
        열 이름은 br_idx, t_br 등 br 로 두되 s4_events.csv 의 br_definition 열과 문서에 proxy 임을 명시한다.
        (전체 클립을 보고 찾으므로 미래 frame 을 쓴다 → RQ3 에서는 '회고적' cutoff 로만 사용)
  FS    앞발 착지   : PKH + fs_min_after_pkh_sec ~ BR, lead ankle 이 착지 위치(BR ~ BR+fs_ground_window_sec 중앙값)
                      fs_ground_dist 안에 들어오고 속도 < 최대 × fs_speed_frac 인 첫 순간 (보조: 속도 급감)
  slow_motion: onset→BR 이 slowmo_total_sec 보다 길면 실패 처리 (예전 단계 1 규칙을 이벤트 기반으로 옮김)
  구간 타당성: range_group_by 그룹(기본 투수 × 시즌)별 중앙값 ± range_k × robust SD (1.4826·MAD, 하한 range_min_sd_sec)
높이 = (골반 y − 관절 y) / torso (이미지 y 아래쪽 +)

입력: clean/*.npz, s1_selection.csv, s2_summary.csv
출력: s4_events.csv, s4_interval_ranges.csv
사용법: python s4_events.py <config.yaml>
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from config import load_config, frames
from skeletons import RJ
import ts_common as tc

LH, BH, LK, LA, TW = RJ["lead_hip"], RJ["back_hip"], RJ["lead_knee"], RJ["lead_ankle"], RJ["throw_wrist"]
_CFG = {}


def _init(cfg):
    _CFG["cfg"] = cfg


def first_true(m):
    i = np.flatnonzero(m)
    return int(i[0]) if len(i) else None


def detect(xy, t, L, valid_frames, p):
    fps = 1 / np.median(np.diff(t))
    n = lambda s: frames(s, fps)
    hip = (xy[:, LH] + xy[:, BH]) / 2
    knee_h = (hip[:, 1] - xy[:, LK, 1]) / L
    ank_v = np.linalg.norm(np.gradient(xy[:, LA], t, axis=0), axis=1) / L
    wr_v = np.linalg.norm(np.gradient(xy[:, TW], t, axis=0), axis=1) / L
    out = dict(fps=fps)
    if np.all(np.isnan(knee_h)):
        return {**out, "fail": "no_knee"}
    pkh = int(np.nanargmax(knee_h))
    post = knee_h[pkh: pkh + n(p["post_pkh_base_sec"])]
    base_post = np.nanpercentile(post, 10) if np.sum(~np.isnan(post)) > 3 else np.nan
    amp = knee_h[pkh] - base_post
    if not np.isfinite(amp) or amp < p["min_leg_lift"]:
        return {**out, "fail": "no_leg_lift"}
    if pkh < n(p["pkh_start_margin_sec"]):
        return {**out, "fail": "pkh_at_clip_start"}
    out.update(pkh=pkh, leg_lift_amp=float(amp))
    pre = knee_h[:pkh]; onset = None
    if np.sum(~np.isnan(pre)) >= n(p["onset_min_pre_sec"]):
        base_pre = np.nanpercentile(pre, 10); amp_pre = knee_h[pkh] - base_pre
        below = np.flatnonzero(pre < base_pre + p["onset_frac"] * amp_pre)
        if len(below) and (t[pkh] - t[below[-1]]) <= p["onset_max_sec"] and amp_pre >= p["min_leg_lift"]:
            onset = int(below[-1])
    out["onset"] = onset
    a, b = p["br_window_sec"]
    w = slice(pkh + n(a), min(len(t), pkh + n(b) + 1))
    if np.sum(~np.isnan(wr_v[w])) < 3:
        return {**out, "fail": "no_wrist_at_release"}
    br = w.start + int(np.nanargmax(wr_v[w]))
    if br >= len(t) - 2:
        return {**out, "fail": "release_at_clip_end"}
    out.update(br=br, br_method="pkh_window", wrist_peak_speed=float(wr_v[br]))
    fs = None; fs_method = None
    ank = xy[:, LA] / L
    lo, hi = pkh + n(p["fs_min_after_pkh_sec"]), br
    gwin = slice(br, min(len(t), br + n(p["fs_ground_window_sec"]) + 1))
    vmax = np.nanmax(ank_v[pkh:hi]) if hi - pkh > 3 and np.sum(~np.isnan(ank_v[pkh:hi])) > 3 else np.nan
    if hi > lo and np.sum(~np.isnan(ank[gwin, 0])) >= 3 and np.isfinite(vmax):
        ground = np.nanmedian(ank[gwin], axis=0)
        for i in range(lo, hi):
            if np.linalg.norm(ank[i] - ground) < p["fs_ground_dist"] and ank_v[i] < p["fs_speed_frac"] * vmax:
                fs = i; fs_method = "ankle_plant"; break
    if fs is None and hi > pkh + 3:
        av = ank_v[pkh:hi]
        if np.sum(~np.isnan(av)) > 3:
            amax = int(np.nanargmax(av))
            slow = first_true(av[amax:] < p["fs_fallback_speed_frac"] * av[amax])
            if slow is not None:
                fs = pkh + amax + slow; fs_method = "ankle_speed"
    out.update(fs=fs, fs_method=fs_method)
    first_valid = first_true(valid_frames)
    out["pre_release_sec"] = float(t[br] - t[first_valid]) if first_valid is not None else np.nan
    if onset is not None:
        s0 = onset - n(p["stance_sec"])
        out["stance_ok"] = bool(s0 >= 0 and valid_frames[max(s0, 0):onset + 1].mean() > p["stance_valid_frac"])
        if t[br] - t[onset] > p["slowmo_total_sec"]:
            return {**out, "fail": "slow_motion"}
    else:
        out["stance_ok"] = False
    return {**out, "fail": ""}


def run_one(vid):
    cfg = _CFG["cfg"]; p = cfg["stage4"]; P = tc.run_paths(cfg)
    c = np.load(P["clean_dir"] / f"{vid}.npz")
    xy = c["xy"].astype(float); t = c["timestamps_sec"]; L = float(c["torso_px"])
    valid = c["frame_keep"] & ~np.isnan(xy[:, [LH, BH, LK, LA], 0]).any(axis=1)
    e = detect(xy, t, L, valid, p)
    r = dict(video_id=vid, fps=round(e["fps"], 2), fail=e["fail"])
    for k in tc.EVENTS:
        v = e.get(k)
        r[f"{k}_idx"] = v
        r[f"t_{k}"] = round(float(t[v]), 4) if v is not None else np.nan
        r[f"{k}_frame"] = int(c["frame_indices"][v]) if v is not None else np.nan
    for k in ("fs_method", "br_method", "leg_lift_amp", "wrist_peak_speed", "pre_release_sec", "stance_ok"):
        r[k] = e.get(k)
    d = lambda a, b: (r[f"t_{b}"] - r[f"t_{a}"]) * 1000
    r["d_onset_pkh_ms"] = d("onset", "pkh"); r["d_pkh_fs_ms"] = d("pkh", "fs")
    r["d_fs_br_ms"] = d("fs", "br"); r["d_pkh_br_ms"] = d("pkh", "br"); r["d_onset_br_ms"] = d("onset", "br")
    if e.get("br") is not None:
        w = np.abs(t - t[e["br"]]) <= p["wrist_check_sec"]
        r["wrist_interp_near_br"] = int(c["interpolated"][w, TW].sum())
        r["wrist_nan_near_br"] = int(np.isnan(xy[w, TW, 0]).sum())
    return r


def apply_ranges(ev, p):
    det_mask = ev.fail.fillna("") == ""
    det = ev[det_mask]
    gb = p["range_group_by"]
    key = ev[gb].astype(str).agg("|".join, axis=1)
    dkey = key[det_mask]
    rows = []
    for col in ["d_onset_pkh_ms", "d_pkh_fs_ms", "d_fs_br_ms", "d_pkh_br_ms"]:
        g = det.groupby(dkey)[col]
        med = g.median()
        mad = (g.apply(lambda x: (x - x.median()).abs().median()) * 1.4826).clip(lower=p["range_min_sd_sec"] * 1000)
        lo, hi = med - p["range_k"] * mad, med + p["range_k"] * mad
        rows.append(pd.DataFrame({"interval": col, "median": med, "robust_sd": mad, "lower": lo, "upper": hi,
                                  "n": g.count()}).rename_axis("group").reset_index())
        ev["ok_" + col.replace("d_", "").replace("_ms", "")] = (ev[col] >= key.map(lo)) & (ev[col] <= key.map(hi))
    ev["ok_fs"] = ev.ok_pkh_fs & ev.ok_fs_br
    ev["use_release_align"] = det_mask & ev.ok_pkh_br & (ev.pre_release_sec.fillna(0) >= p["release_align_min_sec"]) & \
                              (ev.wrist_nan_near_br.fillna(99) == 0)
    ev["use_phase_norm"] = ev.use_release_align & ev.onset_idx.notna() & ev.ok_onset_pkh
    ev["use_stance_norm"] = det_mask & ev.stance_ok.fillna(False).astype(bool)
    ev["step3_target"] = det_mask & ev.ok_pkh_br
    return ev, pd.concat(rows)


def run(cfg):
    P = tc.run_paths(cfg)
    ids = pd.read_csv(P["s2_summary"]).video_id.tolist()
    ev = pd.DataFrame(tc.pmap(run_one, ids, chunksize=30, initializer=_init, initargs=(cfg,)))
    meta = pd.read_csv(P["s1_selection"])[["video_id", "pitch_uid", "pitcher_id", "throws", "game_id", "group_source",
                                            "season", "pitch_type", "analysis_set"]]
    ev = meta.merge(ev, on="video_id")
    # BR 은 실제 ball release 가 아니라 throw wrist 속도 최대로 잡은 proxy (BR*). 열 이름은 호환을 위해 br_* 유지
    ev["br_definition"] = "throw_wrist_speed_peak_proxy"
    ev, ranges = apply_ranges(ev, cfg["stage4"])
    ev.to_csv(P["s4_events"], index=False)
    ranges.round(1).to_csv(P["s4_ranges"], index=False)
    msg = [f"이벤트 검출 대상 {len(ev)} | 성공 {int((ev.fail.fillna('') == '').sum())} | 단계 3 대상 {int(ev.step3_target.sum())}",
           "[실패 사유]\n" + ev.fail.value_counts().to_string(),
           "[세트별 단계 3 대상]\n" + ev.groupby("analysis_set").step3_target.sum().to_string()]
    print("\n".join(msg)); tc.write_log(P["base"] / "s4_log.txt", msg)
    return ev


if __name__ == "__main__":
    run(load_config(sys.argv[1]))
