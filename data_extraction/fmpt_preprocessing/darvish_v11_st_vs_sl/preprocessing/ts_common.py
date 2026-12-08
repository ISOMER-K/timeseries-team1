"""
공통 모듈: run 폴더 경로, role 관절, 저장 형식, 로더, DTW, phase label, 병렬 실행

모든 단계 스크립트(s1~s8)가 이 파일을 import 한다.
출력은 데이터셋(설정 파일)마다 data/runs/<dataset.name>/ 아래에 모인다.
"""
from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np, pandas as pd
from config import ROOT, resolve
from skeletons import ROLE_JOINTS, RJ

DATA = ROOT / "data"

# ---------------------------------------------------------------- run 폴더
STAGE_FILES = {
    "s1_selection": "s1_selection.csv",
    "clean_dir": "clean",
    "s2_summary": "s2_summary.csv",
    "s4_events": "s4_events.csv",
    "s4_ranges": "s4_interval_ranges.csv",
    "pose": "pose.npz",
    "s3_summary": "s3_summary.csv",
    "s5_dir": "s5_ref_align",
    "quality_dir": "quality",
    "align_dir": "alignment_dba",
    "feat_dir": "features",
}


def run_paths(cfg):
    """설정 → 이 데이터셋의 출력 경로 dict (폴더는 만든다)"""
    base = resolve(cfg["dataset"].get("output_root", "data/runs")) / cfg["dataset"]["name"]
    base.mkdir(parents=True, exist_ok=True)
    p = {"base": base}
    for k, v in STAGE_FILES.items():
        p[k] = base / v
        if k.endswith("_dir"):
            p[k].mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------- 관절 그룹 (role 기준)
JOINT_GROUPS = {
    "throwing_arm": ["throw_shoulder", "throw_elbow", "throw_wrist"],
    "glove_arm": ["glove_shoulder", "glove_elbow", "glove_wrist"],
    "trunk": ["glove_shoulder", "throw_shoulder", "lead_hip", "back_hip"],
    "lead_leg": ["lead_hip", "lead_knee", "lead_ankle"],
    "back_leg": ["back_hip", "back_knee", "back_ankle"],
}
HIPS = [RJ["lead_hip"], RJ["back_hip"]]
SHOULDERS = [RJ["glove_shoulder"], RJ["throw_shoulder"]]

# ---------------------------------------------------------------- phase
EVENTS = ["onset", "pkh", "fs", "br"]
PHASE_CODES = {0: "pre_onset", 1: "windup", 2: "stride", 3: "arm_action", 4: "follow_through", 9: "unknown"}


def phase_labels(T, onset, pkh, fs, br, fs_ok=True):
    """프레임별 phase code (int8, 길이 T).
      pre_onset [0, onset) / windup [onset, pkh) / stride [pkh, fs) / arm_action [fs, br] (release 포함) / follow_through (br, T)
    onset 이 없으면 pkh 이전 = unknown(9). fs 가 없거나 fs_ok=False 이면 [pkh, br] = unknown(9). pkh·br 이 없으면 전부 9."""
    lab = np.full(T, 9, np.int8)
    ok = lambda v: v is not None and np.isfinite(v)
    if not (ok(pkh) and ok(br)):
        return lab
    pkh, br = int(pkh), int(br)
    if ok(onset):
        onset = int(onset)
        lab[:onset] = 0
        lab[onset:pkh] = 1
    if ok(fs) and fs_ok and pkh <= int(fs) <= br:
        fs = int(fs)
        lab[pkh:fs] = 2
        lab[fs:br + 1] = 3
    lab[br + 1:] = 4
    return lab


# ---------------------------------------------------------------- 저장 형식 (투구별 배열 이어 붙이기)
def pack_concat(arrays, ids, key="X", **extra):
    """투구별 배열 리스트 → 저장용 dict (video_id, length, <key>=이어 붙인 배열)"""
    return {"video_id": np.array(ids), "length": np.array([len(a) for a in arrays]),
            key: np.concatenate(arrays) if len(arrays) else np.zeros(0), **extra}


def unpack_concat(z, key="X"):
    """pack_concat 형식 → {video_id: 배열}"""
    out, s = {}, 0
    for v, n in zip(z["video_id"], z["length"]):
        out[str(v)] = z[key][s:s + int(n)]
        s += int(n)
    return out


def _npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


POSE_FRAME_KEYS = ["A", "valid", "interpolated", "removed_reason", "frame_keep", "timestamps_sec", "frame_indices", "kp_conf"]
POSE_CLIP_KEYS = ["fps", "origin_px", "L_px", "mirrored"]
# affine 을 켠 run(stage3.affine_method != "none")에서만 추가로 저장되는 키
#   frame: A_uncal (보정 전 좌표)  /  clip: affine (3,2) 행렬, affine_applied (bool)
POSE_OPT_FRAME_KEYS = ["A_uncal"]
POSE_OPT_CLIP_KEYS = ["affine", "affine_applied"]
IDENTITY_AFFINE = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])


AFFINE_METHOD = "S"         # 기본값: 경기 단위 affine (준비 자세 기준). A = 보정 좌표, A_uncal = 보정 전 (docs/decisions/D01)
                            # 설정 stage3.affine_method 로 바꿀 수 있다 (none/S/SH/M/MH)


def affine_method(cfg):
    return cfg.get("stage3", {}).get("affine_method", AFFINE_METHOD) or "none"


def coord_stream(cfg):
    """registry·npz 에 적는 좌표 이름: 보정 안 함 → A_uncal, 보정 → A (설계 문서 용어)"""
    return "A_uncal" if affine_method(cfg) == "none" else "A"


def apply_affine(M, a):
    """a (..., 2) 에 [x, y, 1] @ M (3,2) 적용. NaN 은 NaN 으로 남는다"""
    sh = a.shape; f = a.reshape(-1, 2)
    return (np.c_[f, np.ones(len(f))] @ M).reshape(sh)


def normalize_px(xy, r):
    """픽셀 좌표 → 정규화 좌표 (단계 3 과 같은 식). r: load_pose 의 투구 dict
    (xy − origin_px) / L_px, y 반전, 좌투수 x 반전, 그 다음 affine (있으면)"""
    a = (np.asarray(xy, np.float64) - r["origin_px"]) / r["L_px"]
    a[..., 1] *= -1
    if r["mirrored"]:
        a[..., 0] *= -1
    M = r.get("affine")
    if M is not None and r.get("affine_applied", False):
        a = apply_affine(np.asarray(M, np.float64), a)
    return a


def save_pose(path, recs, ids, method="none"):
    """단계 3 결과 저장. recs: video_id → dict(POSE_FRAME_KEYS 배열, POSE_CLIP_KEYS 값 [+ 선택 키])
    method="none" 이면 A 는 카메라 보정을 하지 않은 좌표다 (affine_method="none", coord_stream="A_uncal").
    그 밖이면 A = 경기 단위 affine 보정 좌표, A_uncal = 보정 전 좌표를 함께 저장한다."""
    out = {"video_id": np.array(ids), "length": np.array([len(recs[v]["A"]) for v in ids]),
           "joint_names": np.array(ROLE_JOINTS), "affine_method": np.array(method),
           "coord_stream": np.array("A_uncal" if method == "none" else "A")}
    for k in POSE_FRAME_KEYS + [k for k in POSE_OPT_FRAME_KEYS if k in recs[ids[0]]]:
        out[k] = np.concatenate([recs[v][k] for v in ids])
    for k in POSE_CLIP_KEYS + [k for k in POSE_OPT_CLIP_KEYS if k in recs[ids[0]]]:
        out[k] = np.array([recs[v][k] for v in ids])
    np.savez_compressed(path, **out)


def load_pose(path):
    """정규화 좌표 로드 → {video_id: {"A": (T,12,2), "valid", "interpolated", "removed_reason", "frame_keep",
    "timestamps_sec", "frame_indices", "kp_conf", "fps", "origin_px", "L_px", "mirrored"}}
    A: 원점 = PKH 프레임 골반 중심, 단위 = torso length, y 위쪽 +, 좌투수는 x 반전(mirrored=True).
    affine run 이면 A = 보정 좌표이고 "A_uncal", "affine", "affine_applied" 도 들어 있다
    (없으면 affine = 단위행렬, affine_applied = False 로 채운다). 관절 순서 = skeletons.ROLE_JOINTS."""
    z = _npz(path)
    fk = POSE_FRAME_KEYS + [k for k in POSE_OPT_FRAME_KEYS if k in z]
    ck = POSE_CLIP_KEYS + [k for k in POSE_OPT_CLIP_KEYS if k in z]
    out, s = {}, 0
    for i, (v, n) in enumerate(zip(z["video_id"], z["length"])):
        e = s + int(n)
        d = {k: z[k][s:e] for k in fk}
        d.update({k: z[k][i] for k in ck})
        d["fps"] = float(d["fps"]); d["L_px"] = float(d["L_px"]); d["mirrored"] = bool(d["mirrored"])
        d.setdefault("affine", IDENTITY_AFFINE.copy()); d["affine_applied"] = bool(d.get("affine_applied", False))
        out[str(v)] = d
        s = e
    return out


def load_features_ts(path):
    """원래 시간축 시계열 feature → (dict video_id → (T,F), feature_names, extra dict)"""
    z = _npz(path)
    X = unpack_concat(z, "X")
    extra = {k: unpack_concat(z, k) for k in ("phase", "rel_br", "kp_conf") if k in z}
    return X, [str(c) for c in z["feature_names"]], extra


def load_aligned(path):
    """DBA 정렬축 feature → {pitcher_id: (video_ids, X (n, L, F))}, feature_names.
    투수마다 template 길이가 다를 수 있어 투수별로 나눠 반환한다."""
    z = _npz(path)
    names = [str(c) for c in z["feature_names"]]
    X = unpack_concat(z, "X")
    pit = dict(zip([str(v) for v in z["video_id"]], [str(p) for p in z["pitcher_id"]]))
    out = {}
    for v, x in X.items():
        out.setdefault(pit[v], ([], []))
        out[pit[v]][0].append(v); out[pit[v]][1].append(x)
    return {p: (ids, np.stack(xs)) for p, (ids, xs) in out.items()}, names


# ---------------------------------------------------------------- 병렬 실행
def pmap(fn, items, chunksize=20, initializer=None, initargs=()):
    """ProcessPoolExecutor map. 환경변수 TS_WORKERS 로 worker 수 지정 (1 이면 순차 실행: 디버깅용)"""
    n = int(os.environ.get("TS_WORKERS", "0")) or None
    if n == 1:
        if initializer:
            initializer(*initargs)
        return [fn(x) for x in items]
    with ProcessPoolExecutor(max_workers=n, initializer=initializer, initargs=initargs) as ex:
        return list(ex.map(fn, items, chunksize=chunksize))


# ---------------------------------------------------------------- DTW
def fill_nan_time(X):
    """(T, D) 각 열의 NaN 을 시간 보간 + 양끝 복사로 채운 사본 (DTW 계산 전용). 전부 NaN 인 열은 그대로."""
    X = X.astype(np.float64).copy()
    t = np.arange(len(X))
    for k in range(X.shape[1]):
        ok = ~np.isnan(X[:, k])
        if ok.sum() >= 2:
            X[:, k] = np.interp(t, t[ok], X[ok, k])
        elif ok.sum() == 1:
            X[:, k] = X[ok, k][0]
    return X


def dtw_subseq(R, Q, maxstep=3):
    """비대칭 subsequence DTW.
    R (m,d) 기준, Q (n,d) 대상. 기준 프레임마다 대상 프레임 1개 대응, 시작·끝 자유,
    한 걸음에 대상 0~maxstep 프레임 전진(0 전진 연속 불가). 비용 = 차원 평균 제곱거리 합 / m.
    반환: path (m,) — Q 안의 행 번호, cost"""
    m, n = len(R), len(Q)
    C = np.nanmean((R[:, None, :] - Q[None, :, :]) ** 2, axis=2)
    C = np.where(np.isnan(C), 1e3, C)
    INF = np.inf
    P0 = np.full((m, n), INF); P1 = np.full((m, n), INF); B1 = np.zeros((m, n), np.int8)
    P1[0] = C[0]
    for i in range(1, m):
        best = np.minimum(P0[i - 1], P1[i - 1])
        P0[i] = C[i] + P1[i - 1]
        cand = np.full((maxstep, n), INF)
        for k in range(1, maxstep + 1):
            cand[k - 1, k:] = best[:-k]
        kk = np.argmin(cand, axis=0)
        P1[i] = C[i] + cand[kk, np.arange(n)]
        B1[i] = kk + 1
    last = np.minimum(P0[-1], P1[-1])
    j = int(np.argmin(last)); cost = last[j] / m
    state = 0 if P0[-1, j] <= P1[-1, j] else 1
    path = np.empty(m, np.int32); path[-1] = j
    for i in range(m - 1, 0, -1):
        if state == 0:
            state = 1
        else:
            j -= int(B1[i, j])
            state = 0 if P0[i - 1, j] <= P1[i - 1, j] else 1
        path[i - 1] = j
    return path, float(cost)


def dtw_symmetric_assoc(R, S, band=0.25):
    """대칭 DTW (끝점 고정, step (1,0),(0,1),(1,1), 대각선 ±band) — DBA 평균 전용.
    반환: (template 프레임 i, 구간 프레임 j) 대응 쌍 전체 (k, 2)"""
    m, n = len(R), len(S)
    C = np.nanmean((R[:, None, :] - S[None, :, :]) ** 2, axis=2)
    C = np.where(np.isnan(C), 1e3, C)
    ii, jj = np.meshgrid(np.arange(m) / max(m - 1, 1), np.arange(n) / max(n - 1, 1), indexing="ij")
    C = np.where(np.abs(ii - jj) > band, np.inf, C)
    D = np.full((m + 1, n + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, m + 1):
        Di, Dp, Ci = D[i], D[i - 1], C[i - 1]
        for j in range(1, n + 1):
            c = Ci[j - 1]
            if c == np.inf:
                continue
            a, b, d = Dp[j - 1], Dp[j], Di[j - 1]
            Di[j] = c + (a if a <= b and a <= d else (b if b <= d else d))
    i, j = m, n; pairs = []
    while i > 0 and j > 0:
        pairs.append((i - 1, j - 1))
        a, b, d = D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]
        if a <= b and a <= d:
            i, j = i - 1, j - 1
        elif b <= d:
            i -= 1
        else:
            j -= 1
    return np.array(pairs[::-1], int)


def map_event_to_ref(path, q_idx):
    """대상 투구의 이벤트 행 번호가 기준 시간축의 몇 번째 프레임에 대응하는지. 구간 밖이면 NaN."""
    if q_idx is None or not np.isfinite(q_idx) or not (path[0] <= q_idx <= path[-1]):
        return np.nan
    return int(np.argmin(np.abs(path - q_idx)))


def slug(s):
    """투수 ID 를 파일 이름에 쓸 수 있게"""
    return "".join(c if c.isalnum() else "_" for c in str(s)).strip("_") or "pitcher"


def write_log(path, lines):
    path.write_text("\n".join(lines), encoding="utf-8")
