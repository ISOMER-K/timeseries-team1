"""
FMPT T04: C9 feature bank (PKH → FS 구간만) + feature registry + 누수(leakage) 자동 점검

기존 v2 파이프라인 결과(run 폴더)를 읽기만 한다. 결과는 새 폴더에 쓴다 (기존 FML 결과 · features/ 는 건드리지 않음).

입력 (data/runs/<dataset.name>/)
  pose.npz          정규화 좌표 A, interpolated, removed_reason, timestamps_sec, frame_indices, kp_conf, origin_px, L_px
  clean/<id>.npz    xy_unsmoothed (기본 variant = 평활화 전 좌표)
  s4_events.csv     pkh_idx, fs_idx, ok_pkh_fs, d_fs_br_ms (BR* 는 QC flag 에만 사용)
  s1_selection.csv  pitch_type, game_id, group_source, season, fps_native, analysis_set 등 식별 열
  ※ s7(DBA) · s8 결과는 쓰지 않는다 (전체 데이터 template = 누수 위험).

C9 (Notion 11/24 설계): projected 관절 각도 8개 + throw_wrist_pelvis_dist. 식은 s8_features.compute_ts_features 그대로.

블록 → 모델
  kp_pkh  C9 @PKH                         M2 (M1 은 kp_fs 만)
  kp_fs   C9 @FS                          M1, M2
  delta   C9 @FS − C9 @PKH                M3
  shape   PKH→FS 32점 linear phase 궤적    M4  (+ valid / interp mask)
  timing  PKH→FS 초 (원래 timestamp)       M5
  summ    PKH~FS frame 의 mean/SD/min/max  U   (순서 없는 요약)

출력 (기본 data/features_fmpt/<dataset.name>/<bank_version>/)
  fmpt_c9_scalar.csv       투구당 1행: 식별 · lineage · QC flag + kp/delta/timing/summ feature
  fmpt_c9_shape.npz        video_id, X (N,32,9), valid (N,32,9), interp (N,32,9), phase_grid, feature_names
  fmpt_c9_registry.csv     feature 정의서 (Notion 필수 열)
  fmpt_c9_eligibility.csv  전체 투구의 포함/제외 사유
  fmpt_c9_leakage.csv      누수 점검 결과 (투구별)
  fmpt_c9_log.txt

누수 점검 (3 단계)
  L1 bank 계산: 시계열을 FS frame 까지 자른 뒤 다시 계산 → 모든 feature 값 · mask 가 같아야 함
  L2 frame feature 계산: 정규화 좌표를 FS 까지 자른 뒤 C9 를 다시 계산 → 같아야 함
  L3 upstream 표시: s2 의 spike 제거(k+1 frame 참조)와 짧은 공백 보간(공백 뒤 frame 참조)이
     FS 이후 frame 을 쓴 경우를 투구별 flag (qc_upstream_post_fs). 값 자체는 바꾸지 않는다.
  ※ FS · PKH 검출 자체는 retrospective (연구 계약상 허용). s3 정규화 상수(origin = PKH 골반, scale = 준비 자세 torso)는
     FS 이전 정보만 쓴다 (scale 이 game_median 으로 대체된 투구는 같은 경기 다른 투구 정보 사용 → L_source 열로 표시).

사용법
  python preprocessing/fmpt_feature_bank.py config_yu_darvish_fmpt.yaml
         [--variant nosmooth|smooth] [--types FF,ST] [--class-map FF:FF,ST:SL] [--version fmpt_c9_v1] [--out DIR]
"""
import argparse, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "pipeline_fmpt", HERE / "pipeline_v2"):   # 프로젝트 배치(평평) · 번들 배치 둘 다 지원
    if (p / "s8_features.py").exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np, pandas as pd
from config import load_config, resolve, frames
from skeletons import RJ
import ts_common as tc
from s8_features import compute_ts_features, ANGLES, TS_IDX, HIPJ, VERSION as S8_VERSION

BANK_VERSION = "fmpt_c9_v1"
N_PHASE = 32
C9 = list(ANGLES) + ["throw_wrist_pelvis_dist"]
C9_JOINTS = {**{n: list(v) for n, v in ANGLES.items()}, "throw_wrist_pelvis_dist": ["throw_wrist"] + HIPJ}
C9_COL = [TS_IDX[n] for n in C9]
R_OUTLIER = 3                                   # s2 removed_reason code (spike)
FS_BR_MAX_MS = 250                              # FS 조기 검출 의심 (임시, T02 에서 확정)
SUMM_STATS = ["mean", "sd", "min", "max"]
ID_COLS = ["video_id", "pitch_uid", "play_id", "game_id", "group_source", "game_pk", "date", "season",
           "pitcher_id", "throws", "pitch_type", "fps_native", "analysis_set"]


# ---------------------------------------------------------------- 순수 계산 (누수 점검에서 그대로 재사용)
def c9_series(A, t):
    """정규화 좌표 (T,12,2), 시각 (T,) → C9 시계열 (T,9). frame 별 식이라 미래 frame 을 쓰지 않는다."""
    return compute_ts_features(A, t)[:, C9_COL].astype(np.float64)


def c9_interp(interp):
    """(T,12) s2 보간 여부 → (T,9) feature 별 보간 mask (필요 관절 중 하나라도 보간)"""
    return np.stack([interp[:, [RJ[j] for j in C9_JOINTS[n]]].any(axis=1) for n in C9], axis=1)


def linear_phase(X, I, t, a, b, n=N_PHASE):
    """[a, b] frame 을 원래 timestamp 기준 n 점 등간격으로 선형 보간.
    bracketing frame 둘 중 하나라도 NaN 이면 NaN (NaN 을 건너뛰어 메우지 않음).
    반환: Y (n,F), valid (n,F), interp (n,F: 가중치 > 0 인 bracketing frame 중 s2 보간값 포함)"""
    tq = np.linspace(t[a], t[b], n)
    tt = t[a:b + 1]; XX = X[a:b + 1]; II = I[a:b + 1]
    k = np.clip(np.searchsorted(tt, tq, side="right") - 1, 0, len(tt) - 1)
    k1 = np.minimum(k + 1, len(tt) - 1)
    dt = tt[k1] - tt[k]
    w = np.where(dt > 0, (tq - tt[k]) / np.where(dt > 0, dt, 1), 0.0)
    w = np.clip(w, 0, 1)[:, None]
    x0, x1 = XX[k], XX[k1]
    Y = np.where(w == 0, x0, np.where(w == 1, x1, (1 - w) * x0 + w * x1))
    used1 = (w > 0)
    Iq = II[k] & (w < 1) | (II[k1] & used1)
    valid = np.isfinite(Y)
    return Y, valid, Iq & valid


def bank_one(X, I, t, pkh, fs):
    """한 투구의 bank. X (T,9) C9, I (T,9) 보간 mask, t (T,) 초. pkh, fs = frame index (pkh < fs).
    FS 이후 frame 은 읽지 않는다 (L1 점검 대상)."""
    row = {}
    for f, n in enumerate(C9):
        row[f"{n}@pkh"] = X[pkh, f]; row[f"{n}@fs"] = X[fs, f]
        row[f"delta_pkh_to_fs_{n}"] = X[fs, f] - X[pkh, f]
        row[f"mask_interp_{n}@pkh"] = bool(I[pkh, f]); row[f"mask_interp_{n}@fs"] = bool(I[fs, f])
        w = X[pkh:fs + 1, f]; ok = np.isfinite(w)
        row[f"summ_{n}_n_valid"] = int(ok.sum())
        row[f"summ_{n}_mean"] = float(w[ok].mean()) if ok.any() else np.nan
        row[f"summ_{n}_sd"] = float(w[ok].std(ddof=1)) if ok.sum() > 1 else np.nan
        row[f"summ_{n}_min"] = float(w[ok].min()) if ok.any() else np.nan
        row[f"summ_{n}_max"] = float(w[ok].max()) if ok.any() else np.nan
        row[f"summ_{n}_interp_frac"] = float(I[pkh:fs + 1, f][ok].mean()) if ok.any() else np.nan
    row["timing_pkh_to_fs_sec"] = float(t[fs] - t[pkh])
    row["timing_pkh_to_fs_frames"] = int(fs - pkh)
    Y, V, Q = linear_phase(X, I, t, pkh, fs)
    return row, Y, V, Q


def fs_ankle_height(xy_s, L, t, fs, br, ground_sec):
    """B1′ QC (2026-11-26): FS 시점 앞발목이 착지 위치보다 얼마나 위인지 (몸통 길이 단위, + = 위).
    착지 위치 = s4 와 같은 정의 (평활화 좌표, BR* ~ BR* + ground_sec 앞발목 위치 중앙값). image y 는 아래가 +.
    BR* 이후 frame 을 쓰므로 QC 전용 — 모델 입력 금지."""
    if not np.isfinite(br):
        return np.nan
    br = int(br); fps = 1 / np.median(np.diff(t))
    ank = xy_s[:, RJ["lead_ankle"]] / L
    g = ank[br:min(len(t), br + frames(ground_sec, fps) + 1)]
    if np.sum(np.isfinite(g[:, 1])) < 3 or not np.isfinite(ank[fs, 1]):
        return np.nan
    return float(np.nanmedian(g[:, 1]) - ank[fs, 1])


def compare(a, b):
    """두 결과(row, Y, V, Q)가 같은지 (NaN == NaN). 다르면 최대 차이 반환"""
    ra, rb = a[0], b[0]
    diff = 0.0; same = ra.keys() == rb.keys()
    for k in ra:
        x, y = ra[k], rb.get(k)
        if isinstance(x, (bool, np.bool_)) or isinstance(y, (bool, np.bool_)):
            same &= bool(x) == bool(y); continue
        if np.isnan(x) and np.isnan(y):
            continue
        if np.isnan(x) != np.isnan(y):
            same = False; diff = np.inf; continue
        diff = max(diff, abs(x - y))
    for A_, B_ in zip(a[1:], b[1:]):
        if A_.dtype == bool:
            same &= bool((A_ == B_).all())
        else:
            nn = np.isnan(A_) & np.isnan(B_)
            if (np.isnan(A_) != np.isnan(B_)).any():
                same = False; diff = np.inf
            elif (~nn).any():
                diff = max(diff, float(np.abs(A_[~nn] - B_[~nn]).max()))
    return bool(same and diff == 0.0), diff


def upstream_post_fs(interp, removed, fs):
    """L3: s2 가 FS 이후 frame 을 참조했는지 (C9 관절만).
    - 보간: FS frame 이 보간값 → 그 공백의 오른쪽 끝(FS 이후) frame 을 사용
    - spike 제거: FS frame 이 outlier 로 제거 → 판정에 FS+1 frame 사용"""
    jj = sorted({RJ[j] for js in C9_JOINTS.values() for j in js})
    return bool(interp[fs, jj].any()), bool((removed[fs, jj] == R_OUTLIER).any())


# ---------------------------------------------------------------- registry
def registry(variant, version):
    coord = ("2D image-projected, normalized: origin = PKH pelvis center, unit = per-pitch torso length L (stance; if missing, own PKH torso — see L_source), y up; "
             f"{'unsmoothed (s2 xy_unsmoothed)' if variant == 'nosmooth' else 'smoothed (s2 Savitzky-Golay, pose.npz A)'}; "
             "s2 resampled to target_fps")
    base = dict(coordinate_system=coord, available_at="FS frame (retrospective event detection)",
                fit_scope="none: per-pitch formula, no parameters fit on data (scaling/z-score belongs to modeling, training games only)",
                version=f"{version} | s8 formula {S8_VERSION}", decision="keep", decision_reason="Notion C9 design 2026-11-24 (pre-specified)")
    defs = {n: f"interior angle at {b} between {a}-{b} and {c}-{b} (2D, 0-180)" for n, (a, b, c) in ANGLES.items()}
    defs["throw_wrist_pelvis_dist"] = "||throw_wrist - mean(lead_hip, back_hip)|| (2D)"
    unit = {n: "deg" for n in ANGLES}; unit["throw_wrist_pelvis_dist"] = "torso length"
    qc_kp = "NaN if any required joint missing; mask_interp_* = joint value from s2 short-gap interpolation"
    R = []
    for n in C9:
        j = " ".join(C9_JOINTS[n])
        R += [dict(feature_id=f"{n}@pkh", block="kp_pkh", models="M2", definition=defs[n], joints=j, unit=unit[n],
                   time_axis="event frame", window="PKH frame", mask=f"mask_interp_{n}@pkh", qc=qc_kp, **base),
              dict(feature_id=f"{n}@fs", block="kp_fs", models="M1 M2", definition=defs[n], joints=j, unit=unit[n],
                   time_axis="event frame", window="FS frame", mask=f"mask_interp_{n}@fs", qc=qc_kp, **base),
              dict(feature_id=f"delta_pkh_to_fs_{n}", block="delta", models="M3", definition=f"{n}@fs - {n}@pkh",
                   joints=j, unit=unit[n], time_axis="event frame", window="PKH, FS frames",
                   mask=f"mask_interp_{n}@pkh | mask_interp_{n}@fs", qc=qc_kp, **base),
              dict(feature_id=f"shape32_{n}", block="shape", models="M4",
                   definition=f"{n} at {N_PHASE} points equally spaced in original time from t_PKH to t_FS, linear interpolation "
                              "between bracketing frames; NaN if a bracketing frame is NaN (no gap bridging)",
                   joints=j, unit=unit[n], time_axis=f"linear phase 0..1 ({N_PHASE} pts, original timestamps)",
                   window="PKH..FS inclusive", mask="fmpt_c9_shape.npz valid / interp", qc=qc_kp, **base)]
        for s in SUMM_STATS:
            R.append(dict(feature_id=f"summ_{n}_{s}", block="summ", models="U",
                          definition=f"{s} of {n} over valid frames PKH..FS inclusive" + (" (ddof=1)" if s == "sd" else ""),
                          joints=j, unit=unit[n], time_axis="frames (order ignored)", window="PKH..FS inclusive",
                          mask=f"summ_{n}_n_valid, summ_{n}_interp_frac", qc="NaN if no valid frame (sd: < 2)", **base))
    R += [dict(feature_id="timing_pkh_to_fs_sec", block="timing", models="M5",
               definition="t_FS - t_PKH from original video timestamps (timestamps_sec of the resampled frames)",
               joints="(event detection)", unit="s", time_axis="original timestamps", window="PKH..FS",
               mask="-", qc=f"resolution = 1 / target_fps; qc_fs_early_suspect flags d_fs_br_ms > {FS_BR_MAX_MS}", **base)]
    return pd.DataFrame(R)


# ---------------------------------------------------------------- 실행
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--variant", default="nosmooth", choices=["nosmooth", "smooth"])
    ap.add_argument("--types", default="FF,ST", help="원본 pitch_type 중 포함할 것 (콤마)")
    ap.add_argument("--class-map", default="FF:FF,ST:SL", help="원본 → pitch_class (D-008: Darvish ST → SL)")
    ap.add_argument("--version", default=BANK_VERSION)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    P = tc.run_paths(cfg)
    out = resolve(a.out) if a.out else resolve("data/features_fmpt") / cfg["dataset"]["name"] / a.version
    out.mkdir(parents=True, exist_ok=True)
    types = [s.strip() for s in a.types.split(",") if s.strip()]
    cmap = dict(kv.split(":") for kv in a.class_map.split(","))
    log = []; say = lambda *x: (print(*x), log.append(" ".join(str(y) for y in x)))

    sel = pd.read_csv(P["s1_selection"], low_memory=False)
    ev = pd.read_csv(P["s4_events"])
    pose = tc.load_pose(P["pose"])
    d = sel.merge(ev[[c for c in ["video_id", "fail", "pkh_idx", "fs_idx", "ok_pkh_fs", "ok_pkh_br", "ok_fs_br", "d_pkh_fs_ms", "d_fs_br_ms",
                              "d_pkh_br_ms", "fs_method", "step3_target", "rescued_br_fail", "br_idx"]
                      if c in ev]], on="video_id", how="left", validate="one_to_one")
    d = d[d.pitch_type.isin(types)].copy()
    if "group_source" in d and (d.group_source == "date_proxy").any():
        say(f"[주의] game_id 가 date proxy 인 투구 {int((d.group_source == 'date_proxy').sum())}개 — 검증된 game_pk 로 바꾸기 전에는 split 에 쓰지 말 것")
    s3 = pd.read_csv(P["s3_summary"]) if P["s3_summary"].exists() else None
    L_src = s3.set_index(s3.video_id.astype(str)).L_source.to_dict() if (s3 is not None and "L_source" in s3) else {}

    # 포함/제외 사유 (먼저 걸린 것 하나)
    keep = d.keep.astype(bool) if "keep" in d else pd.Series(True, index=d.index)
    det = d.pkh_idx.notna() & d.fail.fillna("").astype(str).str.strip().eq("")
    reason = np.select(
        [~keep, ~det, d.fs_idx.isna(), ~d.ok_pkh_fs.fillna(False).astype(bool), ~d.video_id.astype(str).isin(pose.keys())],
        ["s1_drop", "s4_detect_fail", "fs_missing", "pkh_fs_out_of_range", "not_normalized(step3_target: BR fail)"], "included")
    d["bank_status"] = reason

    rows, Ys, Vs, Qs, ids, leak = [], [], [], [], [], []
    clean_dir = P["clean_dir"]
    for _, r in d[d.bank_status == "included"].iterrows():
        vid = str(r.video_id); p = pose[vid]
        t = p["timestamps_sec"].astype(np.float64)
        pkh, fs = int(r.pkh_idx), int(r.fs_idx)
        if not (0 <= pkh < fs < len(t)):
            d.loc[r.name, "bank_status"] = "bad_event_index"; continue
        with np.load(clean_dir / f"{vid}.npz") as c:
            xy_s, L_t = c["xy"].astype(np.float64), float(c["torso_px"])
            xy = c["xy_unsmoothed"] if a.variant == "nosmooth" else None
        h_fs = fs_ankle_height(xy_s, L_t, t, fs, r.get("br_idx", np.nan), cfg["stage4"]["fs_ground_window_sec"])
        if a.variant == "nosmooth":
            A_full = tc.normalize_px(xy, p)
        else:
            A_full = p["A"].astype(np.float64)
        interp = p["interpolated"].astype(bool); removed = p["removed_reason"]
        X = c9_series(A_full, t); I = c9_interp(interp)
        res = bank_one(X, I, t, pkh, fs)
        # 누수 점검
        l1_same, l1_diff = compare(res, bank_one(X[:fs + 1], I[:fs + 1], t[:fs + 1], pkh, fs))
        Xt = c9_series(A_full[:fs + 1], t[:fs + 1])
        l2_same, l2_diff = compare(res, bank_one(Xt, I[:fs + 1], t[:fs + 1], pkh, fs))
        up_interp, up_outlier = upstream_post_fs(interp, removed, fs)
        leak.append(dict(video_id=vid, L1_bank_same=l1_same, L1_max_abs_diff=l1_diff, L2_feature_same=l2_same,
                         L2_max_abs_diff=l2_diff, L3_interp_at_fs=up_interp, L3_outlier_at_fs=up_outlier))
        row = {c: r[c] for c in ID_COLS if c in r.index}
        row.update(pitch_class=cmap.get(r.pitch_type, r.pitch_type), pitch_type_raw=r.pitch_type, variant=a.variant,
                   pkh_idx=pkh, fs_idx=fs, pkh_frame_index=int(p["frame_indices"][pkh]), fs_frame_index=int(p["frame_indices"][fs]),
                   t_pkh=float(t[pkh]), t_fs=float(t[fs]), fps_resampled=float(p["fps"]),
                   d_fs_br_ms=r.get("d_fs_br_ms", np.nan), d_pkh_br_ms=r.get("d_pkh_br_ms", np.nan),
                   fs_method=r.get("fs_method", np.nan),        # ankle_plant (기본 규칙) | ankle_speed (보조 규칙)
                   qc_fs_early_suspect=bool(r.get("d_fs_br_ms", np.nan) > FS_BR_MAX_MS),
                   qc_upstream_post_fs=bool(up_interp or up_outlier),
                   qc_rescued_br_fail=bool(r.get("rescued_br_fail", False) == True),   # NaN·없음 → False
                   qc_s4_ok_fs_br=r.get("ok_fs_br", np.nan),
                   qc_any_nan_kp=bool(~np.isfinite(X[[pkh, fs]]).all()),
                   qc_fs_ankle_height=h_fs,      # B1′: FS 시점 앞발목 높이 (착지 위치 대비, 몸통 길이, + = 위). QC 전용 (BR* 이후 frame 사용)
                   qc_shape_valid_frac=float(res[2].mean()))
        row["L_source"] = L_src.get(vid, np.nan)       # stance | game_median (같은 경기 다른 투구) | pkh_self
        row.update(res[0])
        rows.append(row); Ys.append(res[1]); Vs.append(res[2]); Qs.append(res[3]); ids.append(vid)

    S = pd.DataFrame(rows); L = pd.DataFrame(leak)
    S.to_csv(out / "fmpt_c9_scalar.csv", index=False, float_format="%.6g")
    np.savez_compressed(out / "fmpt_c9_shape.npz", video_id=np.array(ids), feature_names=np.array(C9),
                        X=np.stack(Ys).astype(np.float32) if Ys else np.zeros((0, N_PHASE, len(C9)), np.float32),
                        valid=np.stack(Vs) if Vs else np.zeros((0, N_PHASE, len(C9)), bool),
                        interp=np.stack(Qs) if Qs else np.zeros((0, N_PHASE, len(C9)), bool),
                        phase_grid=np.linspace(0, 1, N_PHASE), variant=np.array(a.variant), version=np.array(a.version))
    registry(a.variant, a.version).to_csv(out / "fmpt_c9_registry.csv", index=False, encoding="utf-8-sig")
    elig_cols = [c for c in ID_COLS if c in d] + ["bank_status", "pkh_idx", "fs_idx", "d_pkh_fs_ms", "d_fs_br_ms", "rescued_br_fail"]
    E = d[[c for c in elig_cols if c in d]].copy(); E["pitch_class"] = E.pitch_type.map(cmap)
    E.to_csv(out / "fmpt_c9_eligibility.csv", index=False)
    L.to_csv(out / "fmpt_c9_leakage.csv", index=False)

    say(f"FMPT C9 bank {a.version} | run {cfg['dataset']['name']} | variant {a.variant} | types {types} → {cmap}")
    if a.variant == "smooth":
        say("[주의] smooth variant: s2 Savitzky–Golay 창(중심형)이 FS 이후 frame 을 쓴다 → L2 로는 안 잡힘. 민감도 비교용만, 본분석 금지")
    say("[포함/제외]\n" + pd.crosstab(E.bank_status, E.pitch_type, margins=True).to_string())
    if len(S):
        fpsc = np.where(S.fps_native > 45, "60fps", "30fps") if "fps_native" in S else "?"
        say("[포함 투구 class × fps]\n" + pd.crosstab(S.pitch_class, fpsc).to_string())
        say(f"[QC] FS 조기 의심 {int(S.qc_fs_early_suspect.sum())} | BR 실패 구제 {int(S.qc_rescued_br_fail.sum())} "
            f"| upstream FS 이후 참조 {int(S.qc_upstream_post_fs.sum())} "
            f"| key pose NaN {int(S.qc_any_nan_kp.sum())} | shape valid 비율 중앙값 {S.qc_shape_valid_frac.median():.3f}")
        say("[QC by class] FS early suspect rate\n" + S.groupby("pitch_class").qc_fs_early_suspect.mean().round(3).to_string())
        say(f"[누수] L1 bank 동일 {int(L.L1_bank_same.sum())}/{len(L)} | L2 feature 동일 {int(L.L2_feature_same.sum())}/{len(L)} "
            f"| L3 FS 보간 {int(L.L3_interp_at_fs.sum())} · FS spike 제거 {int(L.L3_outlier_at_fs.sum())}")
        if not (L.L1_bank_same.all() and L.L2_feature_same.all()):
            say("[누수 실패] 위 L1/L2 가 전부 같지 않음 → fmpt_c9_leakage.csv 확인. 이 bank 는 쓰지 말 것")
    tc.write_log(out / "fmpt_c9_log.txt", log)
    say(f"저장: {out}")


if __name__ == "__main__":
    main()
