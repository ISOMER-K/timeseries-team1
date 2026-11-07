"""
단계 2: 프레임 단위 정제

  2-0 프레임률 통일: 원본 fps / target_fps 가 정수 k(±integer_ratio_tol)이면 k 프레임마다 1개 남김
      (scene cut score 는 버린 프레임 것까지 k 개 중 최댓값). 정수가 아니면 target_fps 격자로 선형 보간 재표집.
  2-1 추적 끊김·장면 전환 → 투구가 담긴 연속 구간(frame_keep)만 남김
  2-2 저신뢰 관절(score < conf_thr) 결측
  2-3 spike 이상치: 앞뒤 프레임 모두와 torso × outlier_torso 넘게 떨어지고, 앞뒤끼리는 그 절반 미만 → 결측
  2-4 interp_max_gap_sec 이하 내부 공백만 선형 보간
  2-5 Savitzky–Golay 2차 평활화 (팔 sg_arm_sec, 나머지 sg_body_sec)
모든 길이 파라미터는 초 단위 → 클립 fps 로 환산.

입력: s1_selection.csv (keep), keypoint 파일
출력: clean/<video_id>.npz, s2_summary.csv
  clean npz: xy (T,12,2) 정제 좌표 px·y 아래 +, xy_raw (재표집만 한 원본 좌표),
             xy_unsmoothed (2-1~2-4 까지 적용, 평활화 전), sc (T,12) score,
             valid, interpolated, removed_reason (0 ok,1 tracking,2 low_conf,3 outlier,4 orig_nan), frame_keep,
             timestamps_sec, frame_indices, fps, fps_native, resample_method, torso_px, throws, joint_names
사용법: python s2_clean.py <config.yaml>
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.signal import savgol_filter
from config import load_config, frames, odd_window
from io_adapters import load_manifest, read_clip
from skeletons import ROLE_JOINTS, RJ
import ts_common as tc

R_OK, R_TRACK, R_LOWCONF, R_OUTLIER, R_ORIG_NAN = 0, 1, 2, 3, 4
ARM = [RJ[n] for n in ("glove_elbow", "throw_elbow", "glove_wrist", "throw_wrist")]
_CFG = {}


def _init(cfg):
    _CFG["cfg"] = cfg


def runs_of(mask):
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def resample(c, target, tol):
    """canonical clip → target fps. 반환: (kp, sc, t, fi, box, cut, method)"""
    kp, sc, t, fi, box, cut = c["kp"], c["sc"], c["t"], c["fi"], c["box"], c["cut"]
    ratio = c["fps"] / target
    k = int(round(ratio))
    if k >= 1 and abs(ratio - k) <= tol * k:
        if k == 1:
            return kp, sc, t, fi, box, cut, "none"
        cutk = np.max(np.stack([np.r_[cut[i:], np.zeros(i)] for i in range(k)]), axis=0)
        return kp[0::k], sc[0::k], t[0::k], fi[0::k], box[0::k], cutk[0::k], f"decimate_{k}"
    # 정수비가 아니면 선형 보간 (이웃 중 하나라도 NaN 이면 NaN)
    n = int(np.floor((t[-1] - t[0]) * target)) + 1
    tn = t[0] + np.arange(n) / target
    i = np.clip(np.searchsorted(t, tn, side="right") - 1, 0, len(t) - 2)
    w = ((tn - t[i]) / (t[i + 1] - t[i]))
    lerp = lambda x: x[i] * (1 - w).reshape((-1,) + (1,) * (x.ndim - 1)) + x[i + 1] * w.reshape((-1,) + (1,) * (x.ndim - 1))
    fi_n = np.where(w < 0.5, fi[i], fi[i + 1])
    return lerp(kp), lerp(sc), tn, fi_n, lerp(box), np.maximum(cut[i], cut[i + 1]), "interpolate"


def tracking_segment(box, cut, fps, kp, sc, p):
    """투구가 담긴 연속 구간 마스크와 정보"""
    T = len(box)
    c = (box[:, :2] + box[:, 2:]) / 2
    h = np.clip(box[:, 3] - box[:, 1], 1, None)
    H = np.nanmedian(h)
    step = np.r_[0, np.linalg.norm(np.diff(c, axis=0), axis=1)]
    ratio = np.r_[1, h[1:] / h[:-1]]
    size_jump = (ratio > p["size_ratio"]) | (ratio < 1 / p["size_ratio"])
    brk = (step > p["jump_frac"] * H) | (size_jump & (step > p["size_jump_center_frac"] * H)) | (cut > p["cut_thr"])
    brk[0] = False
    starts = np.r_[0, np.where(brk)[0]]; ends = np.r_[np.where(brk)[0], T]
    runs = [(s, e) for s, e in zip(starts, ends) if e > s]
    is_cut_start = {s: bool(cut[s] > p["cut_thr"]) for s, _ in runs}
    exc_max = max(2, frames(p["excursion_max_sec"], fps))
    long_runs = [r for r in runs if r[1] - r[0] > exc_max] or [max(runs, key=lambda r: r[1] - r[0])]
    groups = [[long_runs[0]]]
    for r in long_runs[1:]:
        q = groups[-1][-1]
        connected = (r[0] - q[1] <= exc_max and not is_cut_start.get(r[0], False) and
                     np.linalg.norm(c[r[0]] - c[q[1] - 1]) < p["jump_frac"] * H and
                     1 / p["size_ratio"] < h[r[0]] / h[q[1] - 1] < p["size_ratio"])
        groups[-1].append(r) if connected else groups.append([r])
    kwin = odd_window(p["knee_median_sec"], fps, minimum=3)

    def motion(g):
        """동작 점수: 매끄러운 lead knee 들기 폭 × 길이 가중 ÷ 거칠기"""
        idx = np.concatenate([np.arange(s, e) for s, e in g])
        if len(idx) < 5:
            return -1
        k = kp[idx].astype(float); k[sc[idx] < p["conf_thr"]] = np.nan
        hip = k[:, tc.HIPS].mean(1); sh = k[:, tc.SHOULDERS].mean(1)
        L = np.nanmedian(np.linalg.norm(sh - hip, axis=1))
        if not np.isfinite(L) or L <= 0:
            return -1
        knee = pd.Series((hip[:, 1] - k[:, RJ["lead_knee"], 1]) / L)
        ks = knee.rolling(kwin, center=True, min_periods=3).median()
        if ks.notna().sum() < 5:
            return -1
        amp = ks.quantile(.95) - ks.quantile(.05)
        rough = np.nanmedian(np.abs(np.diff(knee.to_numpy())))
        return amp * min(1.0, len(idx) / fps / p["segment_full_dur_sec"]) / (1 + 20 * rough)

    best = max(groups, key=motion)
    keep = np.zeros(T, bool)
    for s, e in best:
        keep[s:e] = True
    g0 = best[0][0]; drop = 0
    if g0 > 0:
        drop = frames(p["post_cut_drop_sec"], fps)
        keep[g0:g0 + drop] = False
    span = best[-1][1] - best[0][0]
    return keep, dict(n_breaks=int(brk.sum()), n_groups=len(groups), seg_start=int(g0), seg_end=int(best[-1][1]),
                      excursion_frames=int(span - sum(e - s for s, e in best)), dropped_post_cut=drop)


def fill_short(x, max_gap):
    s = pd.Series(x); isn = s.isna().to_numpy()
    filled = s.interpolate(limit_area="inside").to_numpy()
    out = x.copy(); interp = np.zeros_like(isn)
    for a, b in runs_of(isn):
        if a > 0 and b < len(x) and (b - a) <= max_gap:
            out[a:b] = filled[a:b]; interp[a:b] = True
    return out, interp


def smooth(x, win):
    y = x.copy()
    for a, b in runs_of(~np.isnan(x)):
        if b - a >= win:
            y[a:b] = savgol_filter(x[a:b], win, 2)
    return y


def clean_one(row):
    cfg = _CFG["cfg"]; p = cfg["stage2"]; P = tc.run_paths(cfg)
    c = read_clip(cfg, row)
    kp, sc, t, fi, box, cut, method = resample(c, p["target_fps"], p["integer_ratio_tol"])
    kp_raw = kp.copy()
    fps = 1 / np.median(np.diff(t))
    T, J = kp.shape[:2]
    removed = np.zeros((T, J), np.int8)
    removed[np.isnan(kp).any(axis=2)] = R_ORIG_NAN
    keep, info = tracking_segment(box, cut, fps, kp, sc, p)
    removed[~keep] = np.where(removed[~keep] == 0, R_TRACK, removed[~keep])
    X = kp.copy(); X[~keep] = np.nan
    low = (sc < p["conf_thr"]) & keep[:, None] & (removed == 0)
    removed[low] = R_LOWCONF; X[low] = np.nan
    hip = X[:, tc.HIPS].mean(1); sh = X[:, tc.SHOULDERS].mean(1)
    L = np.nanmedian(np.linalg.norm(sh - hip, axis=1))
    for j in range(J):
        x = X[:, j]
        a_ = np.linalg.norm(x[1:-1] - x[:-2], axis=1); b_ = np.linalg.norm(x[1:-1] - x[2:], axis=1)
        c_ = np.linalg.norm(x[2:] - x[:-2], axis=1)
        mn = np.minimum(a_, b_)
        out = np.zeros(T, bool)
        with np.errstate(invalid="ignore"):
            out[1:-1] = (mn > p["outlier_torso"] * L) & (c_ < 0.5 * mn)
        removed[out, j] = R_OUTLIER; X[out, j] = np.nan
    max_gap = frames(p["interp_max_gap_sec"], fps, minimum=1)
    interp = np.zeros((T, J), bool)
    for j in range(J):
        for d in range(2):
            X[:, j, d], ii = fill_short(X[:, j, d], max_gap)
            interp[:, j] |= ii
    X[~keep] = np.nan; interp[~keep] = False
    X_unsmoothed = X.copy()                                   # 2-4 까지 (평활화 전) — smoothing 민감도 variant 용
    w_arm =odd_window(p["sg_arm_sec"], fps, p["sg_min_window"])
    w_body = odd_window(p["sg_body_sec"], fps, p["sg_min_window"])
    for j in range(J):
        for d in range(2):
            X[:, j, d] = smooth(X[:, j, d], w_arm if j in ARM else w_body)
    valid = ~np.isnan(X).any(axis=2)
    np.savez_compressed(P["clean_dir"] / f"{row['video_id']}.npz",
                        xy=X.astype(np.float32), xy_raw=kp_raw.astype(np.float32),
                        xy_unsmoothed=X_unsmoothed.astype(np.float32), sc=sc.astype(np.float32),
                        valid=valid, interpolated=interp, removed_reason=removed, frame_keep=keep,
                        timestamps_sec=t, frame_indices=fi, fps=fps, fps_native=c["fps"], resample_method=method,
                        torso_px=L, throws=row["throws"], joint_names=np.array(ROLE_JOINTS),
                        reason_codes=np.array(["ok", "tracking", "low_conf", "outlier", "orig_nan"]))
    kk = keep.sum()
    return dict(video_id=row["video_id"], fps=round(fps, 2), fps_native=round(c["fps"], 2), resample_method=method,
                n_frames=T, kept_frames=int(kk), kept_ratio=round(kk / T, 3), **info, torso_px=round(float(L), 1),
                lowconf_pct=round(100 * (removed == R_LOWCONF).sum() / max(1, kk * J), 2),
                outlier_pct=round(100 * (removed == R_OUTLIER).sum() / max(1, kk * J), 2),
                interp_pct=round(100 * interp.sum() / max(1, kk * J), 2),
                remaining_nan_pct=round(100 * np.isnan(X[keep][:, :, 0]).mean(), 2) if kk else 100.0,
                wrist_nan_pct=round(100 * np.isnan(X[keep, RJ["throw_wrist"], 0]).mean(), 2) if kk else 100.0)


def run(cfg):
    P = tc.run_paths(cfg)
    s = pd.read_csv(P["s1_selection"]); s = s[s.keep]
    m = load_manifest(cfg).set_index("video_id")
    rows = [m.loc[v].to_dict() | {"video_id": v} for v in s.video_id]
    res = tc.pmap(clean_one, rows, chunksize=20, initializer=_init, initargs=(cfg,))
    df = pd.DataFrame(res).merge(s[["video_id", "pitcher_id", "analysis_set", "season"]], on="video_id")
    df.to_csv(P["s2_summary"], index=False)
    msg = [f"정제 {len(df)}개 | 재표집 방식: {df.resample_method.value_counts().to_dict()}",
           df[["kept_ratio", "lowconf_pct", "outlier_pct", "interp_pct", "remaining_nan_pct"]].describe().round(2).to_string()]
    print("\n".join(msg)); tc.write_log(P["base"] / "s2_log.txt", msg)
    return df


if __name__ == "__main__":
    run(load_config(sys.argv[1]))
