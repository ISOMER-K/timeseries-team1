"""
단계 2: 프레임 단위 정제
  2-1 추적 튐·장면 전환 → 투구가 담긴 연속 구간만 남기고 나머지 프레임 결측
  2-2 저신뢰 관절(score < 0.3) 결측
  2-3 이상치(앞뒤 프레임 모두와 몸통 0.3배 넘게 떨어지고 앞뒤끼리는 가까운 '튐') 결측
  2-4 짧은 공백만 보간 (60fps ≤5프레임, 30fps ≤2프레임)
  2-5 스무딩 (Savitzky–Golay 2차: 팔 5프레임, 나머지 60fps 9 / 30fps 5프레임)

사용법: python s2_clean.py <raw 폴더> <s1_selection.csv> <출력 폴더> [30]   (30을 주면 60fps 영상을 30fps로 솎아낸 뒤 처리)
출력: <출력>/clean/<video_id>.npz, <출력>/s2_summary.csv
"""
import sys, os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.signal import savgol_filter
from input_data import load_raw_pose
from concurrent.futures import ProcessPoolExecutor

CONF_THR = 0.3
OUTLIER_TORSO = 0.3
JUMP_FRAC = 0.5          # 박스 중심 이동 > 박스 높이의 50% → 튐
SIZE_RATIO = 1.5         # 박스 높이 프레임간 비율 > 1.5배 이고
SIZE_JUMP_CENTER_FRAC = 0.25  # 동시에 중심이 박스 높이의 25% 넘게 이동 → 튐
CUT_THR = 0.3            # scene_cut_score
EXCURSION_MAX_S = 0.17   # 이보다 짧게 튀었다 돌아오면 그 사이만 결측 (60fps 10프레임)
POST_CUT_DROP_S = 0.1    # 장면 전환 직후 버리는 시간
ARM = [7, 8, 9, 10]      # 팔꿈치·손목

# 결측 사유 코드 (removed[t, j])
R_OK, R_TRACK, R_LOWCONF, R_OUTLIER, R_ORIG_NAN = 0, 1, 2, 3, 4


def runs_of(mask):
    """True 구간들의 (start, end_exclusive) 목록"""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def tracking_segment(box, cut, fps, kp, sc):
    """투구가 담긴 연속 구간의 프레임 마스크(True=사용)와 경계 정보"""
    T = len(box)
    c = (box[:, :2] + box[:, 2:]) / 2
    h = np.clip(box[:, 3] - box[:, 1], 1, None)
    H = np.nanmedian(h)
    step = np.r_[0, np.linalg.norm(np.diff(c, axis=0), axis=1)]
    ratio = np.r_[1, h[1:] / h[:-1]]
    # v2: 크기만 급변하고 중심은 그대로인 경우(릴리스 때 팔다리를 뻗어 박스가 커짐)는 끊지 않음.
    #     크기 급변은 중심도 박스 높이의 25% 넘게 움직였을 때만 끊김으로 봄
    size_jump = (ratio > SIZE_RATIO) | (ratio < 1 / SIZE_RATIO)
    brk = (step > JUMP_FRAC * H) | (size_jump & (step > SIZE_JUMP_CENTER_FRAC * H)) | (cut > CUT_THR)
    brk[0] = False
    # 경계로 나눈 run
    starts = np.r_[0, np.where(brk)[0]]
    ends = np.r_[np.where(brk)[0], T]
    runs = [(s, e) for s, e in zip(starts, ends) if e > s]
    is_cut_start = {s: bool(cut[s] > CUT_THR) for s, _ in runs}
    # 짧은 이탈 run을 사이에 두고 앞뒤 run의 박스가 이어지면 같은 그룹
    exc_max = max(2, int(round(EXCURSION_MAX_S * fps)))
    # 그룹 형성: 긴 run(> exc_max)들을 기준으로, 사이의 짧은 run은 이탈로 보고
    long_runs = [r for r in runs if r[1] - r[0] > exc_max]
    if not long_runs:
        long_runs = [max(runs, key=lambda r: r[1] - r[0])]
    groups = [[long_runs[0]]]
    for r in long_runs[1:]:
        p = groups[-1][-1]
        gap = r[0] - p[1]
        connected = (gap <= exc_max and not is_cut_start.get(r[0], False) and
                     np.linalg.norm(c[r[0]] - c[p[1] - 1]) < JUMP_FRAC * H and
                     1 / SIZE_RATIO < h[r[0]] / h[p[1] - 1] < SIZE_RATIO)
        if connected:
            groups[-1].append(r)
        else:
            groups.append([r])
    # 그룹별 동작 점수: '매끄러운' 왼무릎 들기 크기 × 길이 가중 ÷ 거칠기
    #   - 무릎 높이에 7프레임 이동 중앙값을 먼저 적용해 튀는 값의 영향 제거
    #   - 프레임간 변화가 거친(추적 오류·노이즈) 구간은 감점
    #   - 1.5초보다 짧은 구간은 길이 비율만큼 감점
    def motion(g):
        idx = np.concatenate([np.arange(s, e) for s, e in g])
        if len(idx) < 5:
            return -1
        k = kp[idx].astype(float); k[sc[idx] < CONF_THR] = np.nan
        hip = (k[:, 11] + k[:, 12]) / 2; sh = (k[:, 5] + k[:, 6]) / 2
        L = np.nanmedian(np.linalg.norm(sh - hip, axis=1))
        if not np.isfinite(L) or L <= 0:
            return -1
        knee = pd.Series((hip[:, 1] - k[:, 13, 1]) / L)
        ks = knee.rolling(7, center=True, min_periods=3).median()
        if ks.notna().sum() < 5:
            return -1
        amp = ks.quantile(.95) - ks.quantile(.05)
        rough = np.nanmedian(np.abs(np.diff(knee.to_numpy())))
        dur_w = min(1.0, len(idx) / fps / 1.5)
        return amp * dur_w / (1 + 20 * rough)
    best = max(groups, key=motion)
    keep = np.zeros(T, bool)
    for s, e in best:
        keep[s:e] = True
    g0 = best[0][0]
    drop = 0
    if g0 > 0:                                          # 그룹 시작이 장면 전환/튐 직후면 초반 버림 (영상 첫 프레임은 제외)
        drop = int(round(POST_CUT_DROP_S * fps))
        keep[g0:g0 + drop] = False
    span = best[-1][1] - best[0][0]
    return keep, dict(n_breaks=int(brk.sum()), n_groups=len(groups),
                      seg_start=int(best[0][0]), seg_end=int(best[-1][1]),
                      excursion_frames=int(span - sum(e - s for s, e in best)),
                      dropped_post_cut=drop)


def fill_short(x, max_gap):
    """x: (T,) NaN 포함. max_gap 이하의 내부 공백만 선형 보간. (값, 보간여부) 반환"""
    s = pd.Series(x)
    isn = s.isna().to_numpy()
    filled = s.interpolate(limit_area="inside").to_numpy()
    out = x.copy(); interp = np.zeros_like(isn)
    for a, b in runs_of(isn):
        if a > 0 and b < len(x) and (b - a) <= max_gap:
            out[a:b] = filled[a:b]; interp[a:b] = True
    return out, interp


def smooth(x, win):
    """NaN 없는 연속 구간마다 Savitzky–Golay"""
    y = x.copy()
    for a, b in runs_of(~np.isnan(x)):
        if b - a >= win:
            y[a:b] = savgol_filter(x[a:b], win, 2)
    return y


def clean_one(args):
    vid, path, raw, outdir = args
    z = load_raw_pose(raw, path)
    kp = z["keypoints_xy"].astype(float); sc = z["keypoint_scores"].astype(float)
    t = z["timestamps_sec"].astype(float); box = z["pitcher_boxes_xyxy"].astype(float)
    cut = z["scene_cut_score"].astype(float); fi = z["frame_indices"]
    fps = 1 / np.median(np.diff(t))
    downsampled = False
    if TARGET_FPS == 30 and fps > 45:
        # 60fps → 30fps: 짝수 번째 프레임만 남김 (30fps 카메라로 찍은 것과 같은 효과)
        # 장면 전환 점수는 버린 프레임의 전환도 놓치지 않도록 인접 두 프레임 중 큰 값을 사용
        cut2 = np.maximum(cut, np.r_[cut[1:], 0.0])
        kp, sc, t, box, cut, fi = kp[0::2], sc[0::2], t[0::2], box[0::2], cut2[0::2], fi[0::2]
        fps = 1 / np.median(np.diff(t)); downsampled = True
    T, J = kp.shape[:2]
    removed = np.zeros((T, J), np.int8)
    removed[np.isnan(kp).any(axis=2)] = R_ORIG_NAN

    # 2-1 추적
    keep, info = tracking_segment(box, cut, fps, kp, sc)
    removed[~keep] = np.where(removed[~keep] == 0, R_TRACK, removed[~keep])
    X = kp.copy(); X[~keep] = np.nan

    # 2-2 저신뢰
    low = (sc < CONF_THR) & keep[:, None] & (removed == 0)
    removed[low] = R_LOWCONF; X[low] = np.nan

    # 2-3 이상치: '튀었다가 제자리로 돌아오는' 좌표만 결측
    #   조건: 현재 좌표가 앞·뒤 프레임 모두와 몸통 0.3배 넘게 떨어져 있고,
    #         앞·뒤 프레임끼리의 거리는 그 절반 미만 (= 한 프레임만 튐)
    #   (이동 중앙값 규칙은 릴리스 순간의 빠르고 휜 정상 손목 궤적까지 지워서 교체:
    #    릴리스 ±0.1초 손목을 지운 투구 비율 60fps 89%→4%, 30fps 94%→13%)
    hip = (X[:, 11] + X[:, 12]) / 2; sh = (X[:, 5] + X[:, 6]) / 2
    L = np.nanmedian(np.linalg.norm(sh - hip, axis=1))
    for j in range(J):
        x = X[:, j]
        a_ = np.linalg.norm(x[1:-1] - x[:-2], axis=1); b_ = np.linalg.norm(x[1:-1] - x[2:], axis=1)
        c_ = np.linalg.norm(x[2:] - x[:-2], axis=1)
        mn = np.minimum(a_, b_)
        out = np.zeros(T, bool)
        with np.errstate(invalid="ignore"):
            out[1:-1] = (mn > OUTLIER_TORSO * L) & (c_ < 0.5 * mn)
        removed[out, j] = R_OUTLIER; X[out, j] = np.nan

    # 2-4 짧은 공백 보간
    max_gap = 5 if fps > 45 else 2
    interp = np.zeros((T, J), bool)
    for j in range(J):
        for d in range(2):
            X[:, j, d], ii = fill_short(X[:, j, d], max_gap)
            interp[:, j] |= ii
    # 유지 구간 밖은 보간 대상 아님
    X[~keep] = np.nan; interp[~keep] = False

    # 2-5 스무딩
    w_arm = 5
    w_body = 9 if fps > 45 else 5
    for j in range(J):
        w = w_arm if j in ARM else w_body
        for d in range(2):
            X[:, j, d] = smooth(X[:, j, d], w)

    valid = ~np.isnan(X).any(axis=2)
    np.savez_compressed(f"{outdir}/clean/{vid}.npz",
                        xy=X.astype(np.float32), valid=valid, interpolated=interp,
                        removed_reason=removed, frame_keep=keep,
                        timestamps_sec=t, frame_indices=fi, fps=fps, downsampled=downsampled,
                        torso_px=L, keypoint_names=z["keypoint_names"],
                        reason_codes=np.array(["ok", "tracking", "low_conf", "outlier", "orig_nan"]))
    kk = keep.sum()
    body = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    return dict(video_id=vid, fps=round(fps, 2), downsampled=downsampled, n_frames=T, kept_frames=int(kk),
                kept_ratio=round(kk / T, 3), **info, torso_px=round(float(L), 1),
                lowconf_pct=round(100 * (removed[:, body] == R_LOWCONF).sum() / max(1, kk * 12), 2),
                outlier_pct=round(100 * (removed[:, body] == R_OUTLIER).sum() / max(1, kk * 12), 2),
                interp_pct=round(100 * interp[:, body].sum() / max(1, kk * 12), 2),
                remaining_nan_pct=round(100 * np.isnan(X[keep][:, body, 0]).mean(), 2),
                wrist_nan_pct=round(100 * np.isnan(X[keep, 10, 0]).mean(), 2))


TARGET_FPS = int(sys.argv[4]) if len(sys.argv) > 4 else None   # 30이면 60fps 영상을 30fps로 솎아냄

if __name__ == "__main__":
    raw, sel, out = sys.argv[1:4]
    os.makedirs(f"{out}/clean", exist_ok=True)
    s = pd.read_csv(sel); s = s[s.keep]
    args = [(v, p, raw, out) for v, p in zip(s.video_id, s.keypoint_file)]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(clean_one, args, chunksize=20))
    df = pd.DataFrame(rows).merge(s[["video_id", "analysis_set", "season", "pitch"]], on="video_id")
    df.to_csv(f"{out}/s2_summary.csv", index=False)
    print(df.describe(percentiles=[.05, .5, .95]).round(2).T.to_string())
