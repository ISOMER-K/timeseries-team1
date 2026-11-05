"""
단계 3: 이벤트 검출 (정제된 좌표 사용, 우투수 중견수 시점)
  PKH  다리 최고점   : 골반 기준 왼무릎 높이 최대 (투구 동작의 가장 안정적인 기준점)
  ONS  동작 시작     : PKH 이전, 무릎이 '정지 높이 + 진폭 10%'를 마지막으로 넘는 순간 (없으면 결측)
  BR   릴리스(근사)  : PKH+0.5~1.3초 안 오른손목 속도 최대 (착지와 독립적으로 먼저 검출)
  FS   앞발 착지     : PKH+0.2초~BR 사이, 왼발목이 착지 위치(BR~BR+0.3초 발목 위치)에 도달하고
                        속도가 최고 속도의 10% 아래로 떨어진 첫 순간 (보조: 발목 속도 급감)
이미지 y는 아래로 증가 → 높이 = (골반 y − 관절 y) / 몸통길이
사용법: python s3_events.py <정제 폴더(clean)> <s2_summary.csv> <출력 폴더>
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor

L_SH, R_SH, R_EL, R_WR, L_HIP, R_HIP, L_KNEE, L_ANK = 5, 6, 8, 10, 11, 12, 13, 15
STANCE_S = 0.25


def first_true(m):
    i = np.flatnonzero(m)
    return int(i[0]) if len(i) else None


def detect(xy, t, L, valid_frames):
    fps = 1 / np.median(np.diff(t))
    hip = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    knee_h = (hip[:, 1] - xy[:, L_KNEE, 1]) / L
    ank_y = xy[:, L_ANK, 1] / L
    ank_v = np.linalg.norm(np.gradient(xy[:, L_ANK], t, axis=0), axis=1) / L
    wr_v = np.linalg.norm(np.gradient(xy[:, R_WR], t, axis=0), axis=1) / L
    out = dict(fps=fps)
    n = lambda s: int(round(s * fps))

    # --- PKH
    if np.all(np.isnan(knee_h)):
        return {**out, "fail": "no_knee"}
    pkh = int(np.nanargmax(knee_h))
    post = knee_h[pkh: pkh + n(1.2)]
    base_post = np.nanpercentile(post, 10) if np.sum(~np.isnan(post)) > 3 else np.nan
    amp = knee_h[pkh] - base_post
    if not np.isfinite(amp) or amp < 0.5:
        return {**out, "fail": "no_leg_lift"}
    if pkh < n(0.05):                       # 영상이 이미 최고점 이후에서 시작 → 최고점 미확인
        return {**out, "fail": "pkh_at_clip_start"}
    out.update(pkh=pkh, leg_lift_amp=float(amp))

    # --- ONSET (선택)
    pre = knee_h[:pkh]
    onset = None
    if np.sum(~np.isnan(pre)) >= n(0.2):
        base_pre = np.nanpercentile(pre, 10)
        amp_pre = knee_h[pkh] - base_pre
        below = np.flatnonzero(pre < base_pre + 0.1 * amp_pre)
        if len(below) and (t[pkh] - t[below[-1]]) <= 1.0 and amp_pre >= 0.5:
            onset = int(below[-1])
    out["onset"] = onset

    # --- BR: 착지와 독립적으로, PKH+0.5~1.3초 안의 오른손목 속도 최대
    #     (0.3~1.8초로 넓혀 시험한 결과 팔로스루 이후 손목 움직임을 잘못 잡는 경우가 늘어 원복.
    #      60fps에서 이 구간 경계 근처에 걸린 투구는 0.2~0.4%로, 구간이 실제 릴리스를 자르지 않음)
    w = slice(pkh + n(0.5), min(len(t), pkh + n(1.3) + 1))
    if np.sum(~np.isnan(wr_v[w])) < 3:
        return {**out, "fail": "no_wrist_at_release"}
    br = w.start + int(np.nanargmax(wr_v[w]))
    if br >= len(t) - 2:
        return {**out, "fail": "release_at_clip_end"}
    out.update(br=br, br_method="pkh_window", wrist_peak_speed=float(wr_v[br]))

    # --- FS: PKH+0.2초 ~ 릴리스 직전 사이에서, 발목이 '착지 위치'
    #          (릴리스 ~ 릴리스+0.3초의 발목 좌표 중앙값) 근처에 도달하고
    #          속도가 이 구간 최고 속도의 10% 아래로 떨어진 첫 순간
    fs = None; fs_method = None
    ank = xy[:, L_ANK] / L
    lo, hi = pkh + n(0.2), br                     # FS는 반드시 릴리스 이전
    gwin = slice(br, min(len(t), br + n(0.3) + 1))
    vmax = np.nanmax(ank_v[pkh:hi]) if hi - pkh > 3 and np.sum(~np.isnan(ank_v[pkh:hi])) > 3 else np.nan
    if hi > lo and np.sum(~np.isnan(ank[gwin, 0])) >= 3 and np.isfinite(vmax):
        ground = np.nanmedian(ank[gwin], axis=0)
        for i in range(lo, hi):
            if np.linalg.norm(ank[i] - ground) < 0.08 and ank_v[i] < 0.1 * vmax:
                fs = i; fs_method = "ankle_plant"; break
    if fs is None and hi > pkh + 3:               # 보조: 발목 속도 급감만
        av = ank_v[pkh:hi]
        if np.sum(~np.isnan(av)) > 3:
            amax = int(np.nanargmax(av))
            slow = first_true(av[amax:] < 0.15 * av[amax])
            if slow is not None:
                fs = pkh + amax + slow; fs_method = "ankle_speed"
    out.update(fs=fs, fs_method=fs_method)

    # --- 구간 포함 정보
    first_valid = first_true(valid_frames)
    out["pre_release_sec"] = float(t[br] - t[first_valid]) if first_valid is not None else np.nan
    if onset is not None:
        s0 = onset - n(STANCE_S)
        out["stance_ok"] = bool(s0 >= 0 and valid_frames[max(s0, 0):onset + 1].mean() > 0.8)
    else:
        out["stance_ok"] = False
    return {**out, "fail": ""}


def run_one(args):
    vid, cdir = args
    c = np.load(f"{cdir}/{vid}.npz")
    xy = c["xy"].astype(float); t = c["timestamps_sec"]; L = float(c["torso_px"])
    valid = c["frame_keep"] & ~np.isnan(xy[:, [11, 12, 13, 15], 0]).any(axis=1)
    e = detect(xy, t, L, valid)
    r = dict(video_id=vid, fps=round(e["fps"], 2), fail=e["fail"])
    for k in ("onset", "pkh", "fs", "br"):
        v = e.get(k)
        r[f"{k}_idx"] = v
        r[f"t_{k}"] = round(float(t[v]), 4) if v is not None else np.nan
        r[f"{k}_frame"] = int(c["frame_indices"][v]) if v is not None else np.nan
    for k in ("fs_method", "br_method", "leg_lift_amp", "wrist_peak_speed", "pre_release_sec", "stance_ok"):
        r[k] = e.get(k)
    # 구간 시간 (ms)
    d = lambda a, b: (r[f"t_{b}"] - r[f"t_{a}"]) * 1000
    r["d_onset_pkh_ms"] = d("onset", "pkh"); r["d_pkh_fs_ms"] = d("pkh", "fs")
    r["d_fs_br_ms"] = d("fs", "br"); r["d_pkh_br_ms"] = d("pkh", "br")
    r["d_onset_br_ms"] = d("onset", "br")
    # 릴리스 ±0.1초 손목 보간 프레임 수
    if e.get("br") is not None:
        w = np.abs(t - t[e["br"]]) <= 0.1
        r["wrist_interp_near_br"] = int(c["interpolated"][w, R_WR].sum())
        r["wrist_nan_near_br"] = int(np.isnan(xy[w, R_WR, 0]).sum())
    return r


def apply_ranges(ev, k=4.0):
    """시즌별 중앙값 ± k·(1.4826·MAD) 밖이면 이상치. 범위표도 반환"""
    det = ev[ev.fail.fillna("") == ""]
    rows = []
    for col in ["d_onset_pkh_ms", "d_pkh_fs_ms", "d_fs_br_ms", "d_pkh_br_ms"]:
        g = det.groupby("season")[col]
        med = g.median(); mad = g.apply(lambda x: (x - x.median()).abs().median()) * 1.4826
        mad = mad.clip(lower=1000 / 60)              # 최소 1프레임 폭
        lo, hi = med - k * mad, med + k * mad
        rows.append(pd.DataFrame({"interval": col, "median": med, "robust_sd": mad, "lower": lo, "upper": hi,
                                  "n": g.count()}).reset_index())
        ok = (ev[col] >= ev.season.map(lo)) & (ev[col] <= ev.season.map(hi))
        ev["ok_" + col.replace("d_", "").replace("_ms", "")] = ok
    ranges = pd.concat(rows)
    det_mask = ev.fail.fillna("") == ""
    ev["ok_fs"] = ev.ok_pkh_fs & ev.ok_fs_br
    ev["use_release_align"] = det_mask & ev.ok_pkh_br & (ev.pre_release_sec.fillna(0) >= 1.2) & \
                              (ev.wrist_nan_near_br.fillna(99) == 0)
    ev["use_phase_norm"] = ev.use_release_align & ev.onset_idx.notna() & ev.ok_onset_pkh
    ev["use_stance_norm"] = det_mask & ev.stance_ok.fillna(False).astype(bool)
    ev["step3_target"] = det_mask & ev.ok_pkh_br          # 정규화 대상: 검출 성공 + 최고점→릴리스 범위 안
    return ev, ranges


if __name__ == "__main__":
    cdir, s2, out = sys.argv[1:4]
    ids = pd.read_csv(s2).video_id.tolist()
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(run_one, [(v, cdir) for v in ids], chunksize=30))
    ev = pd.DataFrame(rows)
    meta = pd.read_csv(s2)[["video_id", "analysis_set", "season", "pitch"]]
    ev = meta.merge(ev, on="video_id")
    ev, ranges = apply_ranges(ev)
    ev.to_csv(f"{out}/s3_events.csv", index=False)
    ranges.round(1).to_csv(f"{out}/s3_interval_ranges.csv", index=False)
