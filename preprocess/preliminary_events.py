"""표본 선별을 위한 예비 투구 이벤트 검출.

원시 2D 관절 좌표에서 동작 시작, 다리 최고점(PKH), 착지(FS),
손목 속도로 추정한 릴리스(BR)를 찾고 구간별 소요 시간을 기록합니다.
우투수의 오른손목·왼무릎·왼발목을 사용하며 영상 좌표의 y는 아래로 증가합니다.
반환 시각은 원시 NPZ의 timestamps_sec 기준입니다.

선별 후보를 일괄 처리해 예비 이벤트 CSV를 저장합니다.
정제 후 이벤트는 s3_events.py에서 별도로 검출합니다.
추정 릴리스는 실제 공이 손을 떠나는 순간을 직접 검출한 값이 아닙니다.

사용법: python preliminary_events.py <원시 폴더 또는 manifest CSV> <triage CSV> <출력 CSV>
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import warnings

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from input_data import load_raw_pose, preserve_metadata



L_SH, R_SH, R_EL, R_WR, L_HIP, R_HIP, L_KNEE, L_ANK = 5, 6, 8, 10, 11, 12, 13, 15


def _clean(x, s, thr=0.3, max_gap=5):
    x = x.astype(float).copy(); x[s < thr] = np.nan
    return pd.DataFrame(x).interpolate(limit=max_gap, limit_area="inside").to_numpy()


def _smooth(x, fps):
    w = max(5, int(round(fps * 0.1)) | 1)          # 약 0.1초 창
    out = x.copy()
    ok = ~np.isnan(x).any(axis=1) if x.ndim == 2 else ~np.isnan(x)
    if ok.sum() > w:
        out[ok] = savgol_filter(x[ok], w, 2, axis=0)
    return out


def detect(npz):
    """한 투구의 예비 이벤트를 찾고 성공 여부·실패 사유를 반환합니다."""
    kp, sc, t = npz["keypoints_xy"], npz["keypoint_scores"], npz["timestamps_sec"].astype(float)
    fps = 1 / np.median(np.diff(t))
    J = {j: _smooth(_clean(kp[:, j], sc[:, j]), fps) for j in (L_SH, R_SH, R_WR, L_HIP, R_HIP, L_KNEE, L_ANK)}
    hip = (J[L_HIP] + J[R_HIP]) / 2; sh = (J[L_SH] + J[R_SH]) / 2
    torso = np.nanmedian(np.linalg.norm(sh - hip, axis=1))
    knee_h = (hip[:, 1] - J[L_KNEE][:, 1]) / torso                 # 무릎 높이 (골반 기준, 몸통 단위)
    ank_v = np.linalg.norm(np.gradient(J[L_ANK], t, axis=0), axis=1) / torso
    wr_v = np.linalg.norm(np.gradient(J[R_WR], t, axis=0), axis=1) / torso
    out = dict(fps=fps, ok=False, reason="")

    if np.all(np.isnan(knee_h)):
        out["reason"] = "no_knee"; return out
    # 1) 다리 최고점 (PKH)
    pkh = int(np.nanargmax(knee_h))
    base = np.nanpercentile(knee_h[: max(pkh, 1)], 10) if pkh > 0 else np.nan
    amp = knee_h[pkh] - base
    if not np.isfinite(amp) or amp < 0.5:
        out["reason"] = "no_leg_lift"; return out
    # 2) 동작 시작: PKH 이전, 무릎이 기준선 + 10% 진폭을 마지막으로 넘은 지점
    below = np.where(knee_h[:pkh] < base + 0.1 * amp)[0]
    if len(below) == 0 or t[pkh] - t[below[-1]] > 2.0:
        out["reason"] = "onset_not_in_clip"; return out
    onset = int(below[-1])
    # 3) 앞발 착지 (FS): PKH 이후 발목이 최대 속도를 낸 뒤 처음으로 그 15% 아래로 떨어진 지점
    win = slice(pkh, min(len(t), pkh + int(1.2 * fps)))
    av = ank_v[win]
    if np.all(np.isnan(av)):
        out["reason"] = "no_ankle"; return out
    amax = int(np.nanargmax(av))
    slow = np.where(av[amax:] < 0.15 * av[amax])[0]
    if len(slow) == 0:
        out["reason"] = "fs_not_found"; return out
    fs = pkh + amax + int(slow[0])
    # 4) 릴리스 근사 (BR): FS ~ FS+0.35초 안에서 던지는 손목 속도 최대
    w2 = slice(fs, min(len(t), fs + int(0.35 * fps) + 1))
    if np.all(np.isnan(wr_v[w2])):
        out["reason"] = "no_wrist_at_release"; return out
    br = fs + int(np.nanargmax(wr_v[w2]))
    if br >= len(t) - 2:
        out["reason"] = "release_at_clip_end"; return out
    out.update(ok=True, onset=onset, pkh=pkh, fs=fs, br=br,
               t_onset=t[onset], t_pkh=t[pkh], t_fs=t[fs], t_br=t[br],
               d_onset_pkh=t[pkh] - t[onset], d_pkh_fs=t[fs] - t[pkh], d_fs_br=t[br] - t[fs],
               leg_lift_amp=amp)
    out["_series"] = dict(t=t, knee_h=knee_h, ank_v=ank_v, wr_v=wr_v)
    return out


def piecewise_time(t, ev, pts_per_phase=50):
    """이벤트 사이를 각각 0~1로 정규화: onset=0, pkh=1, fs=2, br=3"""
    knots_t = [ev["t_onset"], ev["t_pkh"], ev["t_fs"], ev["t_br"]]
    return np.interp(t, knots_t, [0, 1, 2, 3], left=np.nan, right=np.nan)


RANGES = {"d_onset_pkh": (0.2, 0.7), "d_pkh_fs": (0.4, 1.0), "d_fs_br": (0.08, 0.30)}  # 초



def detect_one(raw, args):
    """투구 하나의 이벤트를 CSV 한 행으로 변환합니다."""
    vid, path = args
    z = load_raw_pose(raw, path); e = detect(z); e.pop("_series", None)
    r = dict(video_id=vid, detected=e["ok"], fail_reason=e.get("reason", ""), fps=round(e["fps"], 2))
    if e["ok"]:
        fi = z["frame_indices"]
        for k in ("onset", "pkh", "fs", "br"):
            r[f"{k}_idx"] = e[k]                 # NPZ 배열 안의 행 번호 (kp[r['br_idx']] = 릴리스 프레임)
            r[f"{k}_frame"] = int(fi[e[k]])       # 원본 영상 프레임 번호
            r[f"t_{k}"] = round(float(e["t_" + k]), 4)  # 원본 영상 시각(초) = 뷰어 시각
        for k in RANGES:
            r[k + "_ms"] = round(e[k] * 1000, 1)
        r["leg_lift_amp"] = round(float(e["leg_lift_amp"]), 3)
        bad = [k for k, (lo, hi) in RANGES.items() if not lo <= e[k] <= hi]
        r["range_flags"] = "|".join(bad)
    r["usable"] = bool(r["detected"] and not r.get("range_flags"))
    return r



def run_detection(raw, triage_csv, output_csv):
    """1차 분류표의 투구를 처리해 예비 이벤트 CSV를 저장합니다."""
    t = pd.read_csv(triage_csv)
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(detect_one, repeat(raw), zip(t.video_id, t.keypoint_file), chunksize=40))
    ev = pd.DataFrame(rows)
    ev = t[["video_id", "season", "pitch", "triage", "keypoint_file"]].merge(ev, on="video_id")
    preserve_metadata(ev, t).to_csv(output_csv, index=False)
    print(ev.groupby("triage")[["detected", "usable"]].mean().round(3))
    print(ev.fail_reason.value_counts().head(8))
    print(ev.range_flags.fillna("").value_counts().head(6))



def main():
    parser = argparse.ArgumentParser(description="표본 선별용 예비 이벤트 검출")
    parser.add_argument("raw", help="원시 자료 폴더 또는 manifest CSV")
    parser.add_argument("triage_csv", help="selection.py triage의 출력 CSV")
    parser.add_argument("output_csv", help="이벤트 CSV 저장 경로")
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_detection(args.raw, args.triage_csv, args.output_csv)


if __name__ == "__main__":
    main()
