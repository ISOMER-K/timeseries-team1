"""
단계 8: Feature engineering (role 관절 기준 이름: throw_/glove_/lead_/back_)

입력 (data/runs/<name>/)
  pose.npz                        정규화 좌표 A (경기 단위 affine 보정 좌표, affine_method=none 이면 A_uncal, 원점 = PKH 골반, 단위 = torso, y 위쪽 +), kp_conf, interpolated
  clean/*.npz                     xy_unsmoothed (smoothing 민감도 variant 용)
  s4_events.csv, s1_selection.csv, s3_summary.csv
  quality/noise_floor_by_pitch.csv
  alignment_dba/dba_path.npz, templates.npz, dba_summary.csv
  (선택) stage8.native_events_run 의 s4_events.csv — native fps 로 다시 잡은 이벤트 시각

출력 (features/)
  features_ts.npz               시계열 feature, 원래 시간축 (이어 붙임)
                                + valid_mask, interp_mask (feature 별), timestamps_sec, frame_indices, phase, rel_br, kp_conf
  features_ts_nosmooth.npz      같은 feature 를 평활화 전 좌표(xy_unsmoothed)로 계산한 variant (smoothing 민감도)
  features_aligned_dba.npz      시계열 feature, DBA 정렬축 + time_at_template (time map: 각 정렬 지점의 원래 시각, 초)
  features_release_window.npz   BR* (release proxy) 직전 release_window_sec 구간 (N, W+1, F)
  features_scalar.csv           투구당 1행 요약 feature
  feature_dictionary.csv        feature registry (정의 + 계산 범위 열 + 비워 둔 결과 열)
  features_check.png, s8_log.txt

이름 규칙
  throw_* = 던지는 팔 쪽, glove_* = 글러브 팔 쪽, lead_* = 앞다리 쪽, back_* = 뒷다리 쪽 (우투수: throw/back = 오른쪽)
  proj_*  = 3D 개념(몸통 기울기, 회전 등)의 2D 화면 투영 proxy. 실제 3D 값이 아님
  *@br_proxy, wrist_at_brproxy_* = BR*(throw wrist 속도 최대) 시점 값. 실제 ball release 측정이 아님
  osawa_* = Osawa et al. 2025 Table 1 원정의 (매 frame d(throw_shoulder, back_hip) 로 나눔). 같은 개념의 고정 scale 버전은
            우리 이름(throw_forearm_len 등)으로 따로 있다 → feature_dictionary 의 osawa_id 열로 대응
사용법: python s8_features.py <config.yaml>
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from config import load_config, frames, resolve
from skeletons import ROLE_JOINTS, RJ
import ts_common as tc

MIN_WIDTH = 0.05   # 기본값. 실행 시 config stage8.min_width 로 덮어씀
VERSION = "v2 (2026-11-06)"
HIPJ = ["lead_hip", "back_hip"]; SHJ = ["glove_shoulder", "throw_shoulder"]; TRUNK4 = SHJ + HIPJ

# ---------------------------------------------------------------- 시계열 feature 정의 (role 이름)
ANGLES = {  # 이름: (끝점 a, 꼭짓점 b, 끝점 c) — b 에서의 내각 (2D projected, 0~180°)
    "throw_elbow_angle": ("throw_shoulder", "throw_elbow", "throw_wrist"),
    "glove_elbow_angle": ("glove_shoulder", "glove_elbow", "glove_wrist"),
    "throw_shoulder_angle": ("throw_elbow", "throw_shoulder", "back_hip"),
    "glove_shoulder_angle": ("glove_elbow", "glove_shoulder", "lead_hip"),
    "back_hip_angle": ("throw_shoulder", "back_hip", "back_knee"),
    "lead_hip_angle": ("glove_shoulder", "lead_hip", "lead_knee"),
    "back_knee_angle": ("back_hip", "back_knee", "back_ankle"),
    "lead_knee_angle": ("lead_hip", "lead_knee", "lead_ankle"),
}
DISTS = {  # 이름: (관절 1, 관절 2) — 화면상 거리 (고정 torso 단위)
    "throw_upperarm_len": ("throw_shoulder", "throw_elbow"), "throw_forearm_len": ("throw_elbow", "throw_wrist"),
    "glove_upperarm_len": ("glove_shoulder", "glove_elbow"), "glove_forearm_len": ("glove_elbow", "glove_wrist"),
    "throw_trunk_side_len": ("throw_shoulder", "back_hip"), "glove_trunk_side_len": ("glove_shoulder", "lead_hip"),
    "back_thigh_len": ("back_hip", "back_knee"), "lead_thigh_len": ("lead_hip", "lead_knee"),
    "lead_shank_len": ("lead_knee", "lead_ankle"), "back_shank_len": ("back_knee", "back_ankle"),
    "ankle_dist": ("lead_ankle", "back_ankle"),
}
AREAS = {  # 이름: ((u 시작, u 끝), (v 시작, v 끝)) — |u × v| (torso² 단위), Osawa et al. Table 1 정의
    "throw_elbow_area": (("throw_shoulder", "throw_elbow"), ("throw_elbow", "throw_wrist")),
    "throw_shoulder_area": (("throw_shoulder", "throw_wrist"), ("throw_shoulder", "back_hip")),
    "back_trunk_area": (("throw_shoulder", "glove_shoulder"), ("throw_shoulder", "back_hip")),
    "lead_trunk_area": (("throw_shoulder", "glove_shoulder"), ("throw_shoulder", "lead_hip")),
    "back_hip_area": (("back_hip", "back_knee"), ("throw_shoulder", "back_hip")),
    "back_knee_area": (("back_knee", "back_ankle"), ("back_hip", "back_knee")),
    "lead_hip_area": (("lead_hip", "lead_knee"), ("throw_shoulder", "lead_hip")),
    "lead_knee_area": (("lead_knee", "lead_ankle"), ("lead_hip", "lead_knee")),
}
# Osawa et al. 2025 Table 1 원정의 (우투수 기준 rt = throw/back 쪽, lt = glove/lead 쪽). 분모 = 매 frame d(RS,RH)
OSAWA_DIST = {  # osawa 이름: (ID, 관절 1, 관절 2, 대응하는 우리 고정 scale feature)
    "osawa_norm_rt_forearm_dist": ("O01", "throw_elbow", "throw_wrist", "throw_forearm_len"),
    "osawa_norm_rt_uparm_dist": ("O02", "throw_shoulder", "throw_elbow", "throw_upperarm_len"),
    "osawa_norm_rt_hip_dist": ("O03", "throw_shoulder", "back_hip", "throw_trunk_side_len"),   # 정의상 항상 1 (구현 검증용)
    "osawa_norm_rt_knee_dist": ("O04", "back_hip", "back_knee", "back_thigh_len"),
    "osawa_norm_lt_hip_dist": ("O05", "glove_shoulder", "lead_hip", "glove_trunk_side_len"),
    "osawa_norm_lt_knee_dist": ("O06", "lead_hip", "lead_knee", "lead_thigh_len"),
}
OSAWA_AREA = {  # osawa 이름: (ID, 대응하는 우리 area feature) — 벡터 정의는 AREAS 와 같고 분모만 d(RS,RH)²
    "osawa_norm_rt_elbow_size": ("O16", "throw_elbow_area"), "osawa_norm_rt_shoulder_size": ("O17", "throw_shoulder_area"),
    "osawa_norm_rt_trunk_size": ("O18", "back_trunk_area"), "osawa_norm_lt_trunk_size": ("O19", "lead_trunk_area"),
    "osawa_norm_rt_hip_size": ("O20", "back_hip_area"), "osawa_norm_rt_knee_size": ("O21", "back_knee_area"),
    "osawa_norm_lt_hip_size": ("O22", "lead_hip_area"), "osawa_norm_lt_knee_size": ("O23", "lead_knee_area"),
}
# 우리 feature ↔ Osawa ID (각도·ratio 는 scale 과 무관하므로 원정의와 값이 같다 → 별도 variant 없음)
OSAWA_ID = {"throw_elbow_angle": "O07", "throw_shoulder_angle": "O08", "glove_elbow_angle": "O09", "glove_shoulder_angle": "O10",
            "back_hip_angle": "O11", "back_knee_angle": "O12", "lead_hip_angle": "O13", "lead_knee_angle": "O14",
            "shoulder_hip_width_ratio": "O15",
            **{v[3]: v[0] for v in OSAWA_DIST.values()}, **{v[1]: v[0] for v in OSAWA_AREA.values()},
            **{k: v[0] for k, v in OSAWA_DIST.items()}, **{k: v[0] for k, v in OSAWA_AREA.items()}}
ORIENTS = {  # 이름: (시작 관절, 끝 관절) — 화면상 방향각 atan2(dy, dx), frame 마다 고정 창으로 접음 (ORIENT_CENTER)
    "proj_shoulder_line_deg": ("glove_shoulder", "throw_shoulder"),
    "proj_hip_line_deg": ("lead_hip", "back_hip"),
    "proj_throw_arm_deg": ("throw_shoulder", "throw_wrist"),
}
SPEEDS = ["throw_wrist", "throw_elbow", "throw_shoulder", "glove_wrist", "lead_ankle", "back_ankle", "pelvis", "shoulder_center"]
ANGVELS = ["throw_elbow_angle", "throw_shoulder_angle", "lead_knee_angle", "back_knee_angle", "proj_trunk_tilt_deg"]


def angvel_name(a):
    """각속도 이름: angvel_throw_elbow 처럼 _angle / _deg 를 뺀다 (각도 feature 와 혼동 방지)"""
    return "angvel_" + a.replace("_angle", "").replace("_deg", "")


def _feature_specs():
    """[(이름, 필요 관절 리스트, 미분 여부)] — 이름 순서 = 저장 열 순서. mask 계산에 쓴다."""
    S = []
    S += [(f"bc_{j}_{a}", [j] + HIPJ, False) for j in ROLE_JOINTS for a in "xy"]
    S += [("pelvis_x", HIPJ, False), ("pelvis_y", HIPJ, False)]
    S += [(n, list(abc), False) for n, abc in ANGLES.items()]
    S += [("proj_trunk_tilt_deg", TRUNK4, False), ("trunk_len", TRUNK4, False)]
    S += [(n, TRUNK4, False) for n in ["shoulder_dx", "hip_dx", "shoulder_dy", "hip_dy", "shoulder_width", "hip_width",
                                       "shoulder_hip_width_ratio"]]
    S += [(n, list(ab), False) for n, ab in DISTS.items()] + [("throw_wrist_pelvis_dist", ["throw_wrist"] + HIPJ, False)]
    S += [(n, sorted({a1, a2, b1, b2}), False) for n, ((a1, a2), (b1, b2)) in AREAS.items()]
    S += [("wrist_rel_shoulder_x", ["throw_shoulder", "throw_wrist"], False),
          ("wrist_rel_shoulder_y", ["throw_shoulder", "throw_wrist"], False),
          ("throw_wrist_shoulder_dist", ["throw_shoulder", "throw_wrist"], False)]
    S += [(n, list(ab), False) for n, ab in ORIENTS.items()]
    S += [(n, [a, b, "throw_shoulder", "back_hip"], False) for n, (_, a, b, _) in OSAWA_DIST.items()]
    S += [(n, sorted({*sum(AREAS[ours], ()), "throw_shoulder", "back_hip"}), False) for n, (_, ours) in OSAWA_AREA.items()]
    jt = lambda s: [s] if s in RJ else (HIPJ if s == "pelvis" else SHJ)
    S += [(f"spd_{s}", jt(s), True) for s in SPEEDS]
    angj = lambda a: list(ANGLES[a]) if a in ANGLES else TRUNK4
    S += [(angvel_name(a), angj(a), True) for a in ANGVELS]
    return S


SPECS = _feature_specs()
TS_NAMES = [s[0] for s in SPECS]
TS_IDX = {n: i for i, n in enumerate(TS_NAMES)}


# 방향각 창(window) 중심 (도). 각 frame 의 각도를 [center−180, center+180) 로 접는다 (unwrap 하지 않음).
# 창 경계(= center+180)는 '자료에서 거의 나오지 않는 방향'으로 정했다: Cole·center-field 카메라에서 release 이전 전체 frame 과
# PKH·FS·BR* frame 각각에서 경계 ±15° 안에 드는 비율의 최댓값이 가장 작은 방향 (5° 간격 탐색).
#   shoulder line 경계 70°  (최대 0.04%) → center 250
#   hip line      경계 95°  (0%)         → center 275
#   throw arm     경계 180° (최대 0.67%) → center 0
# → 시계열이 거의 끊기지 않고 투구 간 값이 같은 가지에 놓인다. unwrap 은 어깨·골반선이 화면에서 겹칠 때(길이≈0)
#   회전 방향을 잘못 세어 ±360° 로 갈라져서 쓰지 않는다. 카메라·투수가 바뀌면 config stage8.orient_center_deg 로 다시 정할 것.
ORIENT_CENTER = {"proj_shoulder_line_deg": 250.0, "proj_hip_line_deg": 275.0, "proj_throw_arm_deg": 0.0}


def wrap_deg(x, center):
    """각도(도)를 [center−180, center+180) 로 접기 (NaN 유지)"""
    return np.mod(x - center + 180.0, 360.0) - 180.0 + center


def compute_ts_features(A, t, min_width=MIN_WIDTH, orient_center=None):
    """A (T,12,2) role 순서 정규화 좌표, t (T,) 초 → (T, F) float32. 열 순서 = TS_NAMES.
    orient_center: {방향각 이름: 창 중심 각도} (기본 ORIENT_CENTER)."""
    A = A.astype(np.float64)
    oc = {**ORIENT_CENTER, **(orient_center or {})}
    P = lambda n: A[:, RJ[n]]
    pelvis = (P("lead_hip") + P("back_hip")) / 2
    shc = (P("glove_shoulder") + P("throw_shoulder")) / 2
    norm = lambda v: np.linalg.norm(v, axis=1)
    cross = lambda u, v: np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    cols = {}
    for j in ROLE_JOINTS:                                   # 몸 기준 좌표: 매 프레임 골반 중심 원점
        bc = P(j) - pelvis
        cols[f"bc_{j}_x"], cols[f"bc_{j}_y"] = bc[:, 0], bc[:, 1]
    cols["pelvis_x"], cols["pelvis_y"] = pelvis[:, 0], pelvis[:, 1]
    for n, (a, b, c) in ANGLES.items():
        u, v = P(a) - P(b), P(c) - P(b)
        den = norm(u) * norm(v)
        cos = np.einsum("ij,ij->i", u, v) / np.where(den > 1e-9, den, np.nan)
        cols[n] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    tr = shc - pelvis
    cols["proj_trunk_tilt_deg"] = np.degrees(np.arctan2(tr[:, 0], tr[:, 1]))     # 0 = 화면상 수직, + = +x 쪽
    cols["trunk_len"] = norm(tr)
    cols["shoulder_dx"] = P("throw_shoulder")[:, 0] - P("glove_shoulder")[:, 0]
    cols["hip_dx"] = P("back_hip")[:, 0] - P("lead_hip")[:, 0]
    cols["shoulder_dy"] = P("throw_shoulder")[:, 1] - P("glove_shoulder")[:, 1]
    cols["hip_dy"] = P("back_hip")[:, 1] - P("lead_hip")[:, 1]
    sw, hw = norm(P("throw_shoulder") - P("glove_shoulder")), norm(P("back_hip") - P("lead_hip"))
    cols["shoulder_width"], cols["hip_width"] = sw, hw
    cols["shoulder_hip_width_ratio"] = sw / np.where(hw > min_width, hw, np.nan)
    for n, (a, b) in DISTS.items():
        cols[n] = norm(P(a) - P(b))
    cols["throw_wrist_pelvis_dist"] = norm(P("throw_wrist") - pelvis)
    for n, ((a1, a2), (b1, b2)) in AREAS.items():
        cols[n] = cross(P(a2) - P(a1), P(b2) - P(b1))
    ws = P("throw_wrist") - P("throw_shoulder")
    cols["wrist_rel_shoulder_x"], cols["wrist_rel_shoulder_y"] = ws[:, 0], ws[:, 1]
    cols["throw_wrist_shoulder_dist"] = norm(ws)
    for n, (a, b) in ORIENTS.items():
        v = P(b) - P(a)
        cols[n] = wrap_deg(np.degrees(np.arctan2(v[:, 1], v[:, 0])), oc[n])
    rs_rh = norm(P("throw_shoulder") - P("back_hip"))                        # Osawa 의 rt_trunk_dist (매 frame)
    den1 = np.where(rs_rh > 1e-9, rs_rh, np.nan)
    for n, (_, a, b, _) in OSAWA_DIST.items():
        cols[n] = norm(P(a) - P(b)) / den1
    for n, (_, ours) in OSAWA_AREA.items():
        cols[n] = cols[ours] / den1 ** 2
    pts = {j: P(j) for j in ROLE_JOINTS}; pts["pelvis"] = pelvis; pts["shoulder_center"] = shc
    for s in SPEEDS:
        cols[f"spd_{s}"] = norm(np.gradient(pts[s], t, axis=0)) if len(t) > 2 else np.full(len(t), np.nan)
    for a in ANGVELS:
        cols[angvel_name(a)] = np.gradient(cols[a], t) if len(t) > 2 else np.full(len(t), np.nan)
    return np.stack([cols[n] for n in TS_NAMES], axis=1).astype(np.float32)


def feature_masks(X, interp):
    """valid_mask = 값이 유한, interp_mask = 필요 관절 중 하나라도 s2 보간값 (미분 feature 는 t-1, t, t+1 포함)"""
    valid = np.isfinite(X)
    im = np.zeros(X.shape, bool)
    ij = interp.astype(bool)
    ij_nb = ij.copy(); ij_nb[1:] |= ij[:-1]; ij_nb[:-1] |= ij[1:]
    for k, (_, joints, deriv) in enumerate(SPECS):
        src = ij_nb if deriv else ij
        im[:, k] = src[:, [RJ[j] for j in joints]].any(axis=1)
    return valid, im & valid


# ---------------------------------------------------------------- 요약 feature 정의
EVENT_SNAPSHOT = list(ANGLES) + ["proj_trunk_tilt_deg", "trunk_len", "shoulder_dx", "hip_dx", "ankle_dist",
                                 "bc_throw_wrist_x", "bc_throw_wrist_y", "bc_throw_elbow_x", "bc_throw_elbow_y",
                                 "pelvis_x", "pelvis_y", "wrist_rel_shoulder_x", "wrist_rel_shoulder_y",
                                 "proj_shoulder_line_deg", "proj_hip_line_deg", "proj_throw_arm_deg"]
EVENTS_SNAP = ["pkh", "fs", "br_proxy"]
DELTAS = [("pkh", "fs"), ("fs", "br_proxy")]
PEAK_FEATS = ["spd_pelvis", "spd_shoulder_center", "spd_throw_elbow", "spd_throw_wrist"]
NO_TPEAK = {"spd_throw_wrist"}       # BR* 정의(던지는 손목 속도 최대)와 같아서 항상 0
PHASE_SUMMARY_FEATS = ["throw_elbow_angle", "throw_shoulder_angle", "lead_knee_angle", "proj_trunk_tilt_deg",
                       "bc_throw_wrist_x", "bc_throw_wrist_y"]
PHASE_STATS = ["mean", "min", "max", "sd", "range"]
BONES_QC = ["throw_upperarm_len", "throw_forearm_len", "lead_thigh_len", "lead_shank_len", "back_thigh_len", "back_shank_len"]
PRE_PHASES = {1: "windup", 2: "stride", 3: "arm_action"}
TEMPLATE_PHASES = {1: "windup", 2: "stride", 3: "arm_action", 4: "follow_through"}

_G = {}


def _init(templates, cfg, clean_dir):
    _G["templates"], _G["cfg"], _G["clean_dir"] = templates, cfg, clean_dir


def zero_cross_ms(x, t, a, b, mode):
    """[a, b] 에서 x 의 부호가 바뀌는 첫 시각(선형보간) − t[b], ms. mode: neg_to_pos | pos_to_neg | any"""
    for k in range(a, b):
        x0, x1 = x[k], x[k + 1]
        if not (np.isfinite(x0) and np.isfinite(x1)):
            continue
        hit = (x0 < 0 <= x1) if mode == "neg_to_pos" else (x0 > 0 >= x1) if mode == "pos_to_neg" else (x0 * x1 < 0 or (x0 != 0 and x1 == 0))
        if hit:
            tz = t[k] + (0 - x0) / (x1 - x0) * (t[k + 1] - t[k])
            return float((tz - t[b]) * 1000)
    return np.nan


def timing_from_path(path, t, tphase, tev):
    """DBA path + 원래 timestamp → time map 요약 (E1~E3).
    tmap_<phase>_ms   : template 의 그 phase 구간에 대응된 원래 시간 길이 (구간 끝 대응 시각 − 시작 대응 시각)
    tmap_prerelease_ms: template 시작점(onset, 없으면 pkh) → template BR* 까지 대응된 원래 시간
    warp_dev_<phase>  : 같은 구간 (시작→BR*) 에서 time map 을 0~1 로 정규화하고 선형 진행(0→1)을 뺀 값의 phase 평균.
                        + 이면 그 phase 까지 template 대비 '늦게' 도달(앞 구간을 천천히 진행), − 이면 빨리 도달"""
    tau = t[path]; row = {}
    for code, pname in TEMPLATE_PHASES.items():
        f = np.flatnonzero(tphase == code)
        if len(f) >= 2:
            a, b = f[0], min(f[-1] + 1, len(path) - 1)
            row[f"tmap_{pname}_ms"] = float((tau[b] - tau[a]) * 1000)
            row[f"warp_ratio_{pname}"] = float((path[b] - path[a]) / (b - a))
        else:
            row[f"tmap_{pname}_ms"] = np.nan; row[f"warp_ratio_{pname}"] = np.nan
    k0 = tev["onset"] if tev["onset"] >= 0 else tev["pkh"]; k1 = tev["br"]
    T0, T1 = tau[k0], tau[k1]
    row["tmap_prerelease_ms"] = float((T1 - T0) * 1000)
    if T1 > T0:
        kk = np.arange(k0, k1 + 1)
        dev = (tau[kk] - T0) / (T1 - T0) - (kk - k0) / (k1 - k0)
        for code, pname in PRE_PHASES.items():
            m = tphase[kk] == code
            row[f"warp_dev_{pname}"] = float(dev[m].mean()) if m.any() else np.nan
    else:
        for pname in PRE_PHASES.values():
            row[f"warp_dev_{pname}"] = np.nan
    return row, tau


def one(args):
    vid, r, e, path = args
    cfg = _G["cfg"]; p8 = cfg["stage8"]
    tmpl, tev = _G["templates"][str(e["pitcher_id"])]
    A, t = r["A"], r["timestamps_sec"]
    T = len(t); conf = r["kp_conf"].astype(np.float32)
    oc = p8.get("orient_center_deg")
    X = compute_ts_features(A, t, p8["min_width"], oc)
    vmask, imask = feature_masks(X, r["interpolated"])
    # smoothing 민감도 variant: 평활화 전 좌표로 같은 정규화 → 같은 feature
    X_ns = None
    if _G["clean_dir"] is not None:                            # rebuild_features.py 처럼 clean 이 없으면 variant 생략
        c = np.load(_G["clean_dir"] / f"{vid}.npz")
        A_ns = tc.normalize_px(c["xy_unsmoothed"], r)          # 단계 3 과 같은 식 (affine run 이면 같은 경기 변환까지)
        X_ns = compute_ts_features(A_ns, t, p8["min_width"], oc)
    fs_ok = bool(e["ok_fs"])
    phase = tc.phase_labels(T, e["onset_idx"], e["pkh_idx"], e["fs_idx"], e["br_idx"], fs_ok)
    br = int(e["br_idx"]); pkh = int(e["pkh_idx"])
    rel_br = (np.arange(T) - br).astype(np.int16)
    X_al, phase_al = X[path], phase[path]
    tphase = tc.phase_labels(len(tmpl), tev["onset"] if tev["onset"] >= 0 else None, tev["pkh"], tev["fs"], tev["br"], True)
    W = frames(p8["release_window_sec"], cfg["stage2"]["target_fps"])
    idx = np.arange(br - W, br + 1); inside = idx >= 0
    X_rw = np.full((W + 1, X.shape[1]), np.nan, np.float32); X_rw[inside] = X[idx[inside]]
    trel_rw = np.full(W + 1, np.nan); trel_rw[inside] = t[idx[inside]] - t[br]

    row = dict(video_id=vid)
    col = lambda n: X[:, TS_IDX[n]]
    fs_i = int(e["fs_idx"]) if (fs_ok and np.isfinite(e["fs_idx"])) else None
    evt_idx = {"pkh": pkh, "fs": fs_i, "br_proxy": br}
    for ev_name, k in evt_idx.items():
        for f in EVENT_SNAPSHOT:
            row[f"{f}@{ev_name}"] = float(col(f)[k]) if k is not None else np.nan
    for a_, b_ in DELTAS:                                      # T02: 두 이벤트 사이 변화량
        for f in EVENT_SNAPSHOT:
            row[f"delta_{a_}_to_{b_}_{f}"] = row[f"{f}@{b_}"] - row[f"{f}@{a_}"]
    rw = A[br, RJ["throw_wrist"]]
    row["wrist_at_brproxy_x"], row["wrist_at_brproxy_y"] = float(rw[0]), float(rw[1])
    win = slice(pkh, br + 1)
    for f in PEAK_FEATS:
        x = col(f)[win]
        if np.isfinite(x).sum() >= 3:
            k = pkh + int(np.nanargmax(x)); row[f"peak_{f}"] = float(col(f)[k]); tp = (t[k] - t[br]) * 1000
        else:
            row[f"peak_{f}"] = np.nan; tp = np.nan
        if f not in NO_TPEAK:
            row[f"tpeak_{f}_ms"] = tp
    for f in ("shoulder_dx", "hip_dx"):
        row[f"tcross_{f}_ms"] = zero_cross_ms(col(f), t, pkh, br, p8["rotation_cross"])
    row["proj_sep_lag_ms"] = row["tcross_shoulder_dx_ms"] - row["tcross_hip_dx_ms"]
    wr = A[:, RJ["throw_wrist"]].astype(np.float64)
    for code, pname in PRE_PHASES.items():
        m = phase == code
        for f in PHASE_SUMMARY_FEATS:
            x = col(f)[m]; ok = np.isfinite(x).sum() > 0
            row[f"{f}_{pname}_mean"] = float(np.nanmean(x)) if ok else np.nan
            row[f"{f}_{pname}_min"] = float(np.nanmin(x)) if ok else np.nan
            row[f"{f}_{pname}_max"] = float(np.nanmax(x)) if ok else np.nan
            row[f"{f}_{pname}_sd"] = float(np.nanstd(x, ddof=1)) if np.isfinite(x).sum() > 1 else np.nan
            row[f"{f}_{pname}_range"] = row[f"{f}_{pname}_max"] - row[f"{f}_{pname}_min"]
        seg = wr[m]                                            # T03: 손목 2D 경로 길이 (연속 유효 프레임 사이만)
        st = np.linalg.norm(np.diff(seg, axis=0), axis=1) if len(seg) > 1 else np.array([])
        row[f"throw_wrist_path_len_{pname}"] = float(np.nansum(st)) if np.isfinite(st).any() else np.nan
    Aal = A[path]
    for gname, joints in tc.JOINT_GROUPS.items():
        jj = [RJ[j] for j in joints]
        for code, pname in TEMPLATE_PHASES.items():
            m = tphase == code
            d = (Aal[m][:, jj] - tmpl[m][:, jj]) ** 2
            row[f"cons_rmse_{gname}_{pname}"] = float(np.sqrt(np.nanmean(d))) if np.isfinite(d).any() else np.nan
    pre = tphase <= 3                      # pre_onset~arm_action (unknown=9 제외)
    d = (Aal[pre] - tmpl[pre]) ** 2
    row["cons_rmse_all_prerelease"] = float(np.sqrt(np.nanmean(d))) if np.isfinite(d).any() else np.nan
    trow, tau = timing_from_path(path, t, tphase, tev)
    row.update(trow)
    keep = np.flatnonzero(r["frame_keep"]); pre_win = slice(int(keep[0]), br + 1)
    for gname, joints in tc.JOINT_GROUPS.items():
        row[f"conf_mean_{gname}_prerelease"] = float(np.nanmean(conf[pre_win][:, [RJ[j] for j in joints]]))
    row["interp_frac_throw_wrist_prerelease"] = float(r["interpolated"][pre_win, RJ["throw_wrist"]].mean())
    for b_ in BONES_QC:                                        # Q01: 겉보기 뼈 길이 변동 (CV). 실제 뼈 길이는 일정 → 투영·추정 오차 지표
        x = col(b_)[pre_win]
        row[f"bonelen_cv_{b_}_prerelease"] = float(np.nanstd(x) / np.nanmean(x)) if np.isfinite(x).sum() > 3 else np.nan
    o3 = col("osawa_norm_rt_hip_dist")
    row["osawa_O03_max_abs_dev"] = float(np.nanmax(np.abs(o3 - 1))) if np.isfinite(o3).any() else np.nan
    return row, X, phase, rel_br, X_al, phase_al, tphase, X_rw, trel_rw, vmask, imask, X_ns, tau.astype(np.float64)


# ---------------------------------------------------------------- registry (feature_dictionary)
REG_COLS = ["name", "kind", "group", "definition", "joints", "unit", "reliability_2d", "source", "source_relationship",
            "osawa_id", "variant_id", "version", "coordinate_stream", "time_axis", "available_at", "alignment_scope",
            "fit_scope", "event_dependency", "mask_rule", "interpolation_rule", "variants_available",
            "qc_result", "rq1_result", "rq2_result", "rq3_result", "decision", "decision_reason"]
TS_MASK = "valid_mask: 필요 관절 중 하나라도 NaN 이면 NaN (0 으로 채우지 않음)"
TS_INTERP = "interp_mask: 필요 관절 중 하나라도 s2 보간값이면 True (미분 feature 는 t-1~t+1)"


def build_dictionary(cfg):
    D = []; jn = lambda *js: " ".join(js)

    def add(**k):
        base = dict(osawa_id=OSAWA_ID.get(k["name"], ""), variant_id="base", version=VERSION, coordinate_stream=tc.coord_stream(cfg),
                    alignment_scope="none", fit_scope=("none" if tc.affine_method(cfg) == "none" else f"per_game affine {tc.affine_method(cfg)} (transductive)"), event_dependency="", source_relationship="hypothesis",
                    variants_available="", qc_result="", rq1_result="", rq2_result="", rq3_result="", decision="", decision_reason="")
        if k["kind"] == "ts":
            base.update(time_axis="raw (features_ts) / dba (features_aligned_dba)", mask_rule=TS_MASK, interpolation_rule=TS_INTERP,
                        available_at="frame t (미분 feature 는 t+1 도 사용)", variants_available="nosmooth (features_ts_nosmooth.npz)")
        else:
            base.update(time_axis="per_pitch", mask_rule="계산 구간에 유효값이 없으면 NaN", interpolation_rule="보간값 포함 (관련 quality 열 참고)")
        base.update(k); D.append(base)

    for j in ROLE_JOINTS:
        for a in "xy":
            add(name=f"bc_{j}_{a}", kind="ts", group="body_centered_coord",
                definition=f"{j} {a} − 같은 프레임 골반 중심(lead_hip, back_hip 평균) {a}. 몸 이동을 뺀 자세",
                joints=jn(j, "lead_hip", "back_hip"), unit="torso_len", reliability_2d="high",
                source="Kim et al. 2025 (pelvis-centered)", source_relationship="direct")
    for a in "xy":
        add(name=f"pelvis_{a}", kind="ts", group="pelvis_translation", definition=f"골반 중심 {a} (원점 = PKH 골반). stride 이동. A = bc + pelvis",
            joints="lead_hip back_hip", unit="torso_len", reliability_2d="medium", source="this project")
    for n, (a, b, c) in ANGLES.items():
        add(name=n, kind="ts", group="joint_angle", definition=f"{b} 에서 {a}–{b}–{c} 가 이루는 화면상 내각 (2D projected, 0~180°). scale 무관 → Osawa 원정의와 같은 값",
            joints=jn(a, b, c), unit="deg",
            reliability_2d="medium" if ("shoulder" in n or "hip" in n or n == "throw_elbow_angle") else "high",
            source="Osawa et al. 2025 Table 1; Dobos et al. 2025 (E.FLEX, K.EXT)", source_relationship="direct")
    add(name="proj_trunk_tilt_deg", kind="ts", group="trunk", definition="골반 중심→어깨 중심 벡터의 화면상 수직 대비 각도. 0 = 수직, + = +x 쪽. 3D trunk tilt 아님",
        joints=jn(*TRUNK4), unit="deg", reliability_2d="medium", source="Dobos et al. 2025 (T.FWD 등의 2D proxy)", source_relationship="indirect")
    add(name="trunk_len", kind="ts", group="trunk", definition="화면상 몸통 길이. 카메라 축 방향으로 숙이면 짧아짐 → 전방 굴곡 proxy",
        joints=jn(*TRUNK4), unit="torso_len", reliability_2d="low", source="this project (2D proxy)", source_relationship="indirect")
    for n, d in [("shoulder_dx", "throw_shoulder x − glove_shoulder x (부호 있음). 몸통이 돌면 부호가 바뀜 → 상체 회전 proxy"),
                 ("hip_dx", "back_hip x − lead_hip x (부호 있음) → 골반 회전 proxy"),
                 ("shoulder_dy", "throw_shoulder y − glove_shoulder y. 어깨선 기울기"), ("hip_dy", "back_hip y − lead_hip y. 골반선 기울기"),
                 ("shoulder_width", "양 어깨 화면상 거리"), ("hip_width", "양 hip 화면상 거리"),
                 ("shoulder_hip_width_ratio", f"shoulder_width / hip_width (hip_width < {cfg['stage8']['min_width']} 이면 NaN). 회전 proxy")]:
        add(name=n, kind="ts", group="rotation_proxy", definition=d, joints=jn(*TRUNK4),
            unit="ratio" if "ratio" in n else "torso_len", reliability_2d="low",
            source="Osawa et al. 2025 (shoulder_hip_ratio)" if "ratio" in n else "this project",
            source_relationship="direct" if "ratio" in n else "indirect")
    for n, (a, b) in DISTS.items():
        add(name=n, kind="ts", group="distance", definition=f"{a}–{b} 화면상 거리, 고정 torso(준비 자세) 단위 (깊이 방향 성분은 줄어 보임)",
            joints=jn(a, b), unit="torso_len", reliability_2d="medium",
            source=("Osawa et al. 2025 Table 1 (분모만 고정 scale 로 바꾼 variant)" if n in OSAWA_ID else
                    "Dobos et al. 2025 (stride length, 2D 근사)" if n == "ankle_dist" else "this project (뼈 길이 QC)"),
            source_relationship="direct" if n in OSAWA_ID else ("indirect" if n == "ankle_dist" else "qc"))
    add(name="throw_wrist_pelvis_dist", kind="ts", group="distance", definition="throw_wrist–골반 중심 화면상 거리", joints="throw_wrist lead_hip back_hip",
        unit="torso_len", reliability_2d="medium", source="this project")
    for n, ((a1, a2), (b1, b2)) in AREAS.items():
        add(name=n, kind="ts", group="area", definition=f"|({a1}→{a2}) × ({b1}→{b2})| 평행사변형 면적, 고정 torso² 단위", joints=jn(*sorted({a1, a2, b1, b2})),
            unit="torso_len^2", reliability_2d="medium", source="Osawa et al. 2025 Table 1 (분모만 고정 scale 로 바꾼 variant)", source_relationship="direct")
    for a in "xy":
        add(name=f"wrist_rel_shoulder_{a}", kind="ts", group="relative_position", definition=f"throw_wrist {a} − throw_shoulder {a} (G04). 손 궤적 2D proxy, release point 아님",
            joints="throw_shoulder throw_wrist", unit="torso_len", reliability_2d="high", source="this project; release-parameter 연구는 간접 근거",
            source_relationship="indirect")
    add(name="throw_wrist_shoulder_dist", kind="ts", group="relative_position", definition="throw_wrist–throw_shoulder 화면상 거리 (G04)",
        joints="throw_shoulder throw_wrist", unit="torso_len", reliability_2d="high", source="this project", source_relationship="hypothesis")
    for n, (a, b) in ORIENTS.items():
        add(name=n, kind="ts", group="projected_orientation",
            definition=f"{a}→{b} 벡터의 화면상 방향각 atan2(dy, dx) 를 frame 마다 [center−180, center+180) 로 접은 값 "
                       f"(center = stage8.orient_center_deg, 기본 {ORIENT_CENTER[n]:.0f}°: 자료에서 거의 안 나오는 방향에서 끊음) (G06). 3D 회전·arm slot 아님",
            joints=jn(a, b), unit="deg", reliability_2d="low" if "line" in n else "medium", source="this project (2D proxy)", source_relationship="indirect")
    for n, (oid, a, b, ours) in OSAWA_DIST.items():
        add(name=n, kind="ts", group="osawa_original", definition=f"d({a},{b}) / 매 frame d(throw_shoulder, back_hip). Osawa 원정의. 고정 scale 버전 = {ours}"
            + (" — 정의상 항상 1 (구현 검증용, 모델 입력 제외)" if oid == "O03" else ""),
            joints=jn(a, b, "throw_shoulder", "back_hip"), unit="ratio", reliability_2d="medium", source="Osawa et al. 2025 Table 1",
            source_relationship="direct", variant_id="osawa_per_frame_denominator",
            decision="exclude_from_model (constant)" if oid == "O03" else "", decision_reason="정의상 상수 1" if oid == "O03" else "")
    for n, (oid, ours) in OSAWA_AREA.items():
        add(name=n, kind="ts", group="osawa_original", definition=f"{ours} 의 벡터 외적 / 매 frame d(throw_shoulder, back_hip)². Osawa 원정의",
            joints="see " + ours, unit="ratio", reliability_2d="medium", source="Osawa et al. 2025 Table 1", source_relationship="direct",
            variant_id="osawa_per_frame_denominator")
    for s in SPEEDS:
        add(name=f"spd_{s}", kind="ts", group="speed", definition=f"{s} 선속도 크기 (np.gradient, 원래 timestamp)",
            joints=s if s in RJ else ("lead_hip back_hip" if s == "pelvis" else "glove_shoulder throw_shoulder"), unit="torso_len/s",
            reliability_2d="high" if "wrist" in s else "medium", source="this project")
    for a in ANGVELS:
        add(name=angvel_name(a), kind="ts", group="angular_velocity", definition=f"{a} 의 시간 미분 (부호 있음, 원래 timestamp)", joints="see " + a,
            unit="deg/s", reliability_2d="medium", source="this project")

    meta = [("pitch_uid", "투구 ID (v2 manifest). 집계·split 단위"), ("pitcher_id", "투수 ID"), ("throws", "투구 손 R/L"),
            ("analysis_set", "분석 세트 (설정 stage1.analysis_sets)"), ("season", "시즌"), ("pitch_type", "구종 (candidate_manifest 기준으로 4개 수정)"),
            ("game_id", "경기 ID = game_pk → game-wise split, game 단위 요약에 사용"), ("group_source", "game_id 출처 (game_pk | date_proxy)"),
            ("style", "다리 들기 무리 quick/slow (와인드업·세트 근사, 미검증)"), ("L_source", "torso length 출처"), ("mirrored", "좌투수 x 반전 여부 (현재 분석은 우투수만)"),
            ("use_release_align", "s4: release 기준 정렬 사용 가능"), ("use_phase_norm", "s4: phase 정규화 사용 가능"), ("ok_fs", "s4: 착지 이벤트 타당"),
            ("dtw_ok", "s7: DBA 정렬 성공"), ("ref_dtw_ok", "s5: 기준 클립 정렬 성공")]
    for n, d in meta:
        add(name=n, kind="scalar", group="meta", definition=d, joints="", unit="", reliability_2d="", source="pipeline",
            source_relationship="meta", coordinate_stream="", available_at="not_applicable",
            fit_scope="all_data (range check)" if n in ("ok_fs", "use_release_align", "use_phase_norm") else
            ("all_data (template)" if n == "dtw_ok" else "none"))
    for n, d, endev in [("d_onset_pkh_ms", "동작 시작→다리 최고점", "pkh"), ("d_pkh_fs_ms", "다리 최고점→앞발 착지", "fs"),
                        ("d_fs_br_ms", "착지→BR*", "br_proxy"), ("d_pkh_br_ms", "최고점→BR*", "br_proxy"), ("d_onset_br_ms", "시작→BR*", "br_proxy")]:
        add(name=n, kind="scalar", group="timing_event", definition=d + " 구간 시간 (s4_events, 원래 timestamp, 30fps 격자 ±33 ms 해상도). 주 템포 정보",
            joints="", unit="ms", reliability_2d="high", source="Dobos et al. 2025 (event timing)", source_relationship="direct",
            coordinate_stream="time", available_at=f"{endev} 시점 (이벤트는 전체 클립으로 검출: retrospective)", event_dependency=n[2:-3].replace("_", "→"))
        if not cfg["stage8"].get("native_events_run"):
            continue                                            # 30fps 통일 원칙: 보조 run 을 지정하지 않으면 *_native 열 없음
        add(name=n + "_native", kind="scalar", group="timing_event_native",
            definition=d + " 구간 시간을 native fps(≈60fps) 정제 좌표에서 다시 잡은 이벤트로 계산 (stage8.native_events_run). 30fps 클립은 NaN",
            joints="", unit="ms", reliability_2d="high", source="this project (C3)", source_relationship="direct", coordinate_stream="time",
            available_at=f"{endev} 시점 (retrospective)", variant_id="native_fps_events", event_dependency=n[2:-3].replace("_", "→"))
    add(name="leg_lift_amp", kind="scalar", group="timing_event", definition="다리 들기 진폭 (s2 torso_px 기준, s3 L 과 다름)", joints="lead_knee lead_hip back_hip",
        unit="torso_len(s2)", reliability_2d="high", source="s4_events.py", available_at="PKH 이후 post_pkh_base_sec (retrospective)")
    add(name="s4_wrist_peak_speed", kind="scalar", group="timing_event", definition="BR* 로 잡은 순간의 throw_wrist 속도 (s2 torso_px 기준)",
        joints="throw_wrist", unit="torso_len(s2)/s", reliability_2d="high", source="s4_events.py", available_at="br_proxy")
    for ev_name in EVENTS_SNAP:
        for f in EVENT_SNAPSHOT:
            add(name=f"{f}@{ev_name}", kind="scalar", group="event_snapshot",
                definition=f"{ev_name} 프레임의 {f}" + (" (ok_fs 가 False 이면 NaN)" if ev_name == "fs" else "")
                + (". release frame 값은 frame 위상에 민감 (45→30fps 시험에서 elbow angle |Δ| 중앙값 27°)" if ev_name == "br_proxy" else ""),
                joints=f"see {f}", unit=f"see {f}", reliability_2d=f"see {f}", source="Dobos et al. 2025 (discrete event analysis)",
                source_relationship="direct", available_at=f"{ev_name} 시점 (retrospective)", event_dependency=ev_name)
    for a_, b_ in DELTAS:
        for f in EVENT_SNAPSHOT:
            add(name=f"delta_{a_}_to_{b_}_{f}", kind="scalar", group="event_delta", definition=f"{f}@{b_} − {f}@{a_} (T02, 두 이벤트 사이 변화량)",
                joints=f"see {f}", unit=f"see {f}", reliability_2d=f"see {f}", source="this project (T02)", available_at=f"{b_} 시점 (retrospective)",
                event_dependency=f"{a_},{b_}")
    for a in "xy":
        add(name=f"wrist_at_brproxy_{a}", kind="scalar", group="release_proxy",
            definition=f"BR* 프레임 throw_wrist {a} (원점 = PKH 골반, stride 이동 포함). 실제 release point 가 아닌 손목 위치 proxy",
            joints="throw_wrist", unit="torso_len", reliability_2d="high", source="release-parameter 연구 (간접)", source_relationship="indirect",
            available_at="br_proxy", event_dependency="br_proxy")
    for f in PEAK_FEATS:
        add(name=f"peak_{f}", kind="scalar", group="kinematic_peak", definition=f"[PKH, BR*] 구간 {f} 최대값", joints=f"see {f}",
            unit="torso_len/s", reliability_2d="low" if f == "spd_pelvis" else "medium", source="this project", available_at="br_proxy")
        if f not in NO_TPEAK:
            add(name=f"tpeak_{f}_ms", kind="scalar", group="kinematic_peak", definition=f"{f} 최대 시각 − BR* 시각 (음수 = 이전). 프레임 간격으로 양자화",
                joints=f"see {f}", unit="ms", reliability_2d="low" if f == "spd_pelvis" else "medium", source="this project", available_at="br_proxy",
                coordinate_stream="time")
    for f in ("shoulder_dx", "hip_dx"):
        add(name=f"tcross_{f}_ms", kind="scalar", group="rotation_timing",
            definition=f"[PKH, BR*] 에서 {f} 부호가 바뀌는 시각(선형보간, 방향 = stage8.rotation_cross) − BR* 시각. 2D 회전 proxy",
            joints="see " + f, unit="ms", reliability_2d="low", source="this project (2D rotation proxy)", source_relationship="indirect",
            available_at="br_proxy", coordinate_stream="time")
    add(name="proj_sep_lag_ms", kind="scalar", group="rotation_timing",
        definition="tcross_shoulder_dx_ms − tcross_hip_dx_ms (+ 이면 화면상 골반선이 먼저 뒤집힘). 3D hip–shoulder separation 아님",
        joints=jn(*TRUNK4), unit="ms", reliability_2d="low", source="this project (2D rotation proxy)", source_relationship="indirect",
        available_at="br_proxy", coordinate_stream="time")
    for pname in PRE_PHASES.values():
        for f in PHASE_SUMMARY_FEATS:
            for st in PHASE_STATS:
                add(name=f"{f}_{pname}_{st}", kind="scalar", group="phase_summary", definition=f"{pname} phase 의 {f} {st}" + (" (max − min)" if st == "range" else ""),
                    joints=f"see {f}", unit=f"see {f}", reliability_2d=f"see {f}", source="Osawa et al. 2025 (phase); this project (T03)",
                    available_at=f"{pname} 끝 (retrospective 이벤트 경계)", event_dependency="phase boundaries")
        add(name=f"throw_wrist_path_len_{pname}", kind="scalar", group="phase_summary", definition=f"{pname} phase 의 throw_wrist 2D 경로 길이 (T03)",
            joints="throw_wrist", unit="torso_len", reliability_2d="high", source="this project (T03)", available_at=f"{pname} 끝 (retrospective)",
            event_dependency="phase boundaries")
    full_note = "full clip (DBA path 가 release 이후 frame 도 보고 계산됨)"
    for gname, joints in tc.JOINT_GROUPS.items():
        for pname in TEMPLATE_PHASES.values():
            add(name=f"cons_rmse_{gname}_{pname}", kind="scalar", group="consistency",
                definition=f"DBA 정렬축에서 {gname} 좌표와 그 투수 template 의 RMSE, template {pname} 구간 (template 에 자기 자신 포함)",
                joints=" ".join(joints), unit="torso_len", reliability_2d="medium", source="Dobos et al. 2025 (RMSE); Kim et al. 2025 (DBA)",
                source_relationship="direct", available_at=full_note, alignment_scope="full", fit_scope="all_data (template)",
                time_axis="dba")
    add(name="cons_rmse_all_prerelease", kind="scalar", group="consistency", definition="12관절 전체, template BR* 이전 구간 RMSE",
        joints="all", unit="torso_len", reliability_2d="medium", source="Dobos et al. 2025", source_relationship="direct",
        available_at=full_note, alignment_scope="full", fit_scope="all_data (template)", time_axis="dba")
    for pname in TEMPLATE_PHASES.values():
        add(name=f"tmap_{pname}_ms", kind="scalar", group="timing_dtw",
            definition=f"time map: template {pname} 구간에 대응된 원래 시간 길이 (E2). 보조 템포 정보 (주 템포는 d_*_ms)",
            joints="", unit="ms", reliability_2d="medium", source="this project (time map, T06)", coordinate_stream="time",
            available_at=full_note, alignment_scope="full", fit_scope="all_data (template)", time_axis="dba→raw")
        add(name=f"warp_ratio_{pname}", kind="scalar", group="timing_dtw_qc",
            definition=f"template {pname} 구간에 대응된 투구 프레임 수 / template 프레임 수. DTW 경로 artifact 가 섞임 → QC 용",
            joints="", unit="ratio", reliability_2d="medium", source="this project (DTW warping path)", source_relationship="qc",
            available_at=full_note, alignment_scope="full", fit_scope="all_data (template)", time_axis="dba")
    add(name="tmap_prerelease_ms", kind="scalar", group="timing_dtw", definition="time map: template 시작(onset, 없으면 pkh)→template BR* 에 대응된 원래 시간",
        joints="", unit="ms", reliability_2d="medium", source="this project (T06)", coordinate_stream="time", available_at=full_note,
        alignment_scope="full", fit_scope="all_data (template)", time_axis="dba→raw")
    for pname in PRE_PHASES.values():
        add(name=f"warp_dev_{pname}", kind="scalar", group="timing_dtw",
            definition=f"warp profile (E3): template 시작→BR* 구간 time map 을 0~1 정규화 − 선형 진행, {pname} 평균. + 면 늦게 도달",
            joints="", unit="fraction", reliability_2d="medium", source="this project (T07)", coordinate_stream="time", available_at=full_note,
            alignment_scope="full", fit_scope="all_data (template)", time_axis="dba→raw")
    qc = dict(source_relationship="qc", coordinate_stream="", available_at="br_proxy")
    for gname, joints in tc.JOINT_GROUPS.items():
        add(name=f"conf_mean_{gname}_prerelease", kind="scalar", group="quality", definition=f"유효 구간 시작~BR* 의 {gname} keypoint confidence 평균",
            joints=" ".join(joints), unit="0~1", reliability_2d="", source="s6_quality.py", **qc)
    add(name="interp_frac_throw_wrist_prerelease", kind="scalar", group="quality", definition="유효 구간 시작~BR* 중 throw_wrist 가 보간값인 프레임 비율",
        joints="throw_wrist", unit="0~1", reliability_2d="", source="s2_clean.py", **qc)
    add(name="stance_jitter_mean", kind="scalar", group="quality", definition="준비 자세 jitter (정제 좌표) 12관절 평균. stance 없으면 NaN",
        joints="all", unit="torso_len", reliability_2d="", source="s6_quality.py", **{**qc, "available_at": "onset"})
    for b_ in BONES_QC:
        add(name=f"bonelen_cv_{b_}_prerelease", kind="scalar", group="quality", definition=f"유효 구간 시작~BR* 의 {b_} 변동계수 (SD/평균, Q01). 실제 뼈 길이는 일정 → 투영·추정 오차 지표",
            joints="see " + b_, unit="ratio", reliability_2d="", source="this project (Q01)", **qc)
    add(name="osawa_O03_max_abs_dev", kind="scalar", group="quality", definition="osawa_norm_rt_hip_dist 의 |값 − 1| 최대 (구현 검증: 0 이어야 함)",
        joints="throw_shoulder back_hip", unit="ratio", reliability_2d="", source="this project (B2 검증)", **qc)
    return pd.DataFrame(D)[REG_COLS]


def run(cfg, pose=None, feat_dir=None, with_nosmooth=True):
    """pose: 미리 읽은 pose dict (없으면 pose.npz). feat_dir: 출력 폴더 (없으면 features/).
    with_nosmooth=False 면 clean/ 없이 실행 (features_ts_nosmooth.npz 생략) — rebuild_features.py 용"""
    P = tc.run_paths(cfg); F = feat_dir or P["feat_dir"]; F.mkdir(parents=True, exist_ok=True)
    log = []; say = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))
    pose = pose if pose is not None else tc.load_pose(P["pose"])
    ev = pd.read_csv(P["s4_events"]).set_index("video_id")
    with np.load(P["align_dir"] / "dba_path.npz") as z:
        paths = tc.unpack_concat({k: z[k] for k in z.files}, "path")
    with np.load(P["align_dir"] / "templates.npz") as z:
        templates = {}
        for i, pid in enumerate(z["pitchers"]):
            tev = dict(zip([str(e) for e in z["event_names"]], z[f"events_{i}"].tolist()))
            templates[str(pid)] = (z[f"template_{i}"].astype(np.float64), tev)
    ids = list(pose)
    res = tc.pmap(one, [(v, pose[v], ev.loc[v], paths[v].astype(int)) for v in ids],
                  initializer=_init, initargs=(templates, cfg, P["clean_dir"] if with_nosmooth else None))
    cat = lambda k: np.concatenate([r[k] for r in res])
    np.savez_compressed(F / "features_ts.npz",
                        **tc.pack_concat([r[1] for r in res], ids, feature_names=np.array(TS_NAMES)),
                        valid_mask=cat(9), interp_mask=cat(10),
                        timestamps_sec=np.concatenate([pose[v]["timestamps_sec"] for v in ids]),
                        frame_indices=np.concatenate([pose[v]["frame_indices"] for v in ids]),
                        phase=cat(2), rel_br=cat(3),
                        kp_conf=np.concatenate([pose[v]["kp_conf"] for v in ids]), joint_names=np.array(ROLE_JOINTS),
                        phase_codes=np.array([f"{k}:{v}" for k, v in tc.PHASE_CODES.items()]),
                        coord_stream=np.array(tc.coord_stream(cfg)), version=np.array(VERSION))
    if with_nosmooth:
        np.savez_compressed(F / "features_ts_nosmooth.npz",
                            **tc.pack_concat([r[11] for r in res], ids, feature_names=np.array(TS_NAMES)),
                            note=np.array("s2 의 Savitzky–Golay 평활화만 뺀 좌표(xy_unsmoothed)로 계산. 나머지 정제(저신뢰 제거, spike, 짧은 공백 보간)는 동일"))
    pit = np.array([str(ev.loc[v, "pitcher_id"]) for v in ids])
    np.savez_compressed(F / "features_aligned_dba.npz",
                        **tc.pack_concat([r[4] for r in res], ids, feature_names=np.array(TS_NAMES), pitcher_id=pit),
                        phase_matched=cat(5), template_phase=cat(6), time_at_template=cat(12),
                        alignment_scope=np.array("full"), fit_scope=np.array("all_data"))
    W = frames(cfg["stage8"]["release_window_sec"], cfg["stage2"]["target_fps"])
    np.savez_compressed(F / "features_release_window.npz", video_id=np.array(ids), feature_names=np.array(TS_NAMES),
                        pitcher_id=pit, X=np.stack([r[7] for r in res]), t_rel_sec=np.stack([r[8] for r in res]),
                        rel_frame=np.arange(-W, 1), anchor=np.array("br_proxy"))
    sc = pd.DataFrame([r[0] for r in res])
    s3 = pd.read_csv(P["s3_summary"])[["video_id", "style", "L_source", "mirrored"]]
    dba = pd.read_csv(P["align_dir"] / "dba_summary.csv")[["video_id", "dtw_ok", "ref_dtw_ok"]]
    nf = pd.read_csv(P["quality_dir"] / "noise_floor_by_pitch.csv")
    jc = [c for c in nf.columns if c.startswith("jitter_smooth_")]
    nf["stance_jitter_mean"] = nf[jc].mean(axis=1) if jc else np.nan
    DUR = ["d_onset_pkh_ms", "d_pkh_fs_ms", "d_fs_br_ms", "d_pkh_br_ms", "d_onset_br_ms"]
    e = ev.reset_index()[["video_id", "pitch_uid", "pitcher_id", "throws", "analysis_set", "season", "pitch_type", "game_id", "group_source",
                          "use_release_align", "use_phase_norm", "ok_fs"] + DUR + ["leg_lift_amp", "wrist_peak_speed"]
                         ].rename(columns={"wrist_peak_speed": "s4_wrist_peak_speed"})
    # C3: native fps 이벤트 시각 (보조 run 이 있으면)
    nat = cfg["stage8"].get("native_events_run")
    nat_path = resolve(cfg["dataset"].get("output_root", "data/runs")) / str(nat) / "s4_events.csv" if nat else None
    if nat_path is not None and nat_path.exists():
        ne = pd.read_csv(nat_path)
        ne = ne[ne.fail.fillna("") == ""][["video_id"] + DUR].rename(columns={c: c + "_native" for c in DUR})
        e = e.merge(ne, on="video_id", how="left")
        say(f"native fps 이벤트 시각 결합: {int(e.d_pkh_br_ms_native.notna().sum())} / {len(e)} ({nat})")
    elif nat:
        raise FileNotFoundError(f"stage8.native_events_run = {nat} 인데 {nat_path} 가 없다 → 보조 run 을 먼저 실행하거나 설정을 null 로")
    else:
        say("30fps 통일: native fps 이벤트 열(*_native) 없음 (stage8.native_events_run = null)")
    out = (e[e.video_id.isin(ids)].merge(s3, on="video_id", how="left").merge(dba, on="video_id", how="left")
           .merge(nf[["video_id", "stance_jitter_mean"]], on="video_id", how="left").merge(sc, on="video_id"))
    front = ["video_id", "pitch_uid", "pitcher_id", "throws", "analysis_set", "season", "pitch_type", "game_id", "group_source", "style",
             "L_source", "mirrored", "use_release_align", "use_phase_norm", "ok_fs", "dtw_ok", "ref_dtw_ok"]
    out = out[front + [c for c in out.columns if c not in front]]
    out.to_csv(F / "features_scalar.csv", index=False, float_format="%.5g")
    dic = build_dictionary(cfg)
    dic.to_csv(F / "feature_dictionary.csv", index=False, encoding="utf-8-sig")
    missing = set(out.columns) - set(dic.name) - {"video_id"}
    extra = set(dic[dic.kind == "scalar"].name) - set(out.columns)
    say(f"투구 {len(ids)} | 시계열 feature {len(TS_NAMES)} | 요약 열 {out.shape[1] - 1} (video_id 제외) | registry {len(dic)}행")
    say("dictionary 에 없는 요약 열:", sorted(missing) if missing else "없음")
    say("dictionary 에만 있는 요약 이름:", sorted(extra) if extra else "없음")
    say(f"O03 검증 (|osawa_norm_rt_hip_dist − 1| 최대): {np.nanmax(out.osawa_O03_max_abs_dev):.2e}")
    rwX = np.stack([r[7] for r in res])
    say(f"release window ({W + 1}프레임) 전부 있는 투구 {int((~np.isnan(rwX[:, 0, TS_IDX['bc_throw_wrist_x']])).sum())} / {len(ids)}")
    im = cat(10); vm = cat(9)
    say(f"feature mask: 유효 비율 {vm.mean():.4f}, 유효값 중 보간 포함 비율 {im.sum() / max(1, vm.sum()):.4f}")
    na = out.isna().mean().sort_values(ascending=False)
    say("[요약 feature 결측 비율 상위]\n" + na[na > 0].head(8).round(3).to_string())
    tc.write_log(F / "s8_log.txt", log)
    _figure(F, res, ids, out, templates)


def _figure(F, res, ids, out, templates):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    f = [x for x in fm.findSystemFonts() if "Nanum" in x or ("Noto" in x and "CJK" in x)]
    if f:
        fm.fontManager.addfont(f[0]); plt.rcParams["font.family"] = fm.FontProperties(fname=f[0]).get_name()
    o = out.set_index("video_id").loc[ids]
    pid = o.pitcher_id.value_counts().index[0]                      # 클립이 가장 많은 투수
    m = (o.pitcher_id.values == pid) & o.dtw_ok.values.astype(bool)
    Xal = np.stack([r[4] for r, k in zip(res, m) if k])
    tev = templates[str(pid)][1]
    show = ["throw_elbow_angle", "lead_knee_angle", "throw_shoulder_angle", "proj_trunk_tilt_deg", "shoulder_dx", "hip_dx",
            "spd_throw_wrist", "bc_throw_wrist_y"]
    fig, ax = plt.subplots(2, 4, figsize=(17, 7))
    for a_, n in zip(ax.ravel(), show):
        x = Xal[:, :, TS_IDX[n]]; mu, sd = np.nanmean(x, 0), np.nanstd(x, 0)
        a_.fill_between(np.arange(len(mu)), mu - sd, mu + sd, color="#3b6ea5", alpha=.25); a_.plot(mu, color="#1f3b5c", lw=1.8)
        for k in tev.values():
            if k >= 0:
                a_.axvline(k, color="#c0392b", ls="--", lw=.7)
        a_.set_title(n); a_.set_xlabel("DBA 정렬축 프레임")
    fig.suptitle(f"{pid} dtw_ok {int(m.sum())}개: 정렬축 평균 ± SD (빨간 점선 = template 이벤트, br = BR* proxy)")
    fig.tight_layout(); fig.savefig(F / "features_check.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    run(load_config(sys.argv[1]))
