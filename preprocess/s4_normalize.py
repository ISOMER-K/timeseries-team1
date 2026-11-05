"""
단계 4: 좌표 정규화
  4-1 12관절(어깨·팔꿈치·손목·엉덩이·무릎·발목)
  4-2 원점 = 다리 최고점(PKH) 프레임의 골반 중심 (투구마다 한 점)
  4-3 크기 L = 준비 자세(동작 시작 직전 0.25초) 몸통 길이 중앙값; 없으면 같은 경기 L 중앙값
  4-4 (xy − 원점) / L, y 반전(위쪽 +)  → A_uncal
  4-5 경기 단위 아핀 보정, 두 방식 비교
        S: 준비 자세 평균만 맞춤 (12점)
        M: 준비 자세 + 최고점 + 릴리스 평균을 맞춤 (36점)
      경기 평균은 다리 들기 400ms 기준 두 무리(빠른/느린)의 평균을 같은 비중으로 합침
      템플릿 = 분석 세트별 경기 평균들의 평균
  4-6 검증: 경기별로 투구를 반씩 나눠 한쪽으로 변환을 맞추고 다른 쪽에서 평가,
      평가 시점은 보정에 안 쓴 시점(앞발 착지, 최고점–릴리스 중간) 포함
사용법: python s4_normalize.py <파이프라인 폴더>
"""
import sys, os, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from input_data import require_sample_counts, preprocessing_table

P = sys.argv[1]
J12 = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
JN = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
      "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
HIP = (6, 7)                 # J12 안에서 골반 관절 위치
STANCE_S, STYLE_MS, MIN_STANCE, MIN_STYLE = 0.25, 400, 5, 3
SCALE_RANGE, MAX_ANISO, L_DEV = (0.6, 1.6), 1.6, 0.25
rng = np.random.default_rng(0)


def nearest_valid(arr, i, k=2):
    for d in range(k + 1):
        for j in (i - d, i + d):
            if 0 <= j < len(arr) and not np.isnan(arr[j]).any():
                return arr[j], d
    return None, None


# ---------- pass 1: 투구별 원점·L·A_uncal
ev = pd.read_csv(preprocessing_table(P,"s3_events.csv"))
sel = pd.read_csv(preprocessing_table(P,"s1_selection.csv"))[["video_id", "date", "box_cx", "box_h"]]
T = ev[ev.step3_target].merge(sel, on="video_id").reset_index(drop=True)
require_sample_counts("좌표 정규화", [("이벤트 품질 기준을 통과한 정규화 대상", len(T), 1, "개")])
recs, AU = [], {}
for _, r in T.iterrows():
    c = np.load(f"{P}/clean/{r.video_id}.npz")
    xy = c["xy"].astype(float)[:, J12]; t = c["timestamps_sec"]; fps = float(c["fps"])
    n = lambda s: int(round(s * fps))
    hip = xy[:, HIP].mean(axis=1); sh = xy[:, [0, 1]].mean(axis=1)
    torso = np.linalg.norm(sh - hip, axis=1)
    pkh, br = int(r.pkh_idx), int(r.br_idx)
    origin, odist = nearest_valid(hip, pkh)
    L_st = np.nan
    if bool(r.stance_ok) and not np.isnan(r.onset_idx):
        o = int(r.onset_idx); L_st = np.nanmedian(torso[max(0, o - n(STANCE_S)):o + 1])
    L_pk = np.nanmedian(torso[max(0, pkh - n(0.1)):pkh + n(0.1) + 1])
    style = ("quick" if r.d_onset_pkh_ms < STYLE_MS else "slow") if not np.isnan(r.d_onset_pkh_ms) else "unknown"
    recs.append(dict(video_id=r.video_id, date=r.date, analysis_set=r.analysis_set, fps=fps,
                     pkh=pkh, br=br, fs=r.fs_idx, onset=r.onset_idx, stance_ok=bool(r.stance_ok),
                     origin_x=None if origin is None else origin[0], origin_y=None if origin is None else origin[1],
                     origin_offset_frames=odist, L_stance=L_st, L_pkh=L_pk, style=style,
                     box_cx=r.box_cx, box_h=r.box_h))
    AU[r.video_id] = xy
R = pd.DataFrame(recs)
R = R[R.origin_x.notna()].reset_index(drop=True)          # 최고점 ±2프레임 골반 없으면 제외
require_sample_counts("좌표 정규화", [("최고점 부근 골반 원점이 확보된 투구", len(R), 1, "개")])
gL = R.groupby("date").L_stance.median()
R["L"] = R.L_stance.fillna(R.date.map(gL)).fillna(R.L_pkh)
R["L_source"] = np.where(R.L_stance.notna(), "stance", np.where(R.date.map(gL).notna(), "game_median", "pkh_self"))
R["L_dev_flag"] = (R.L / R.date.map(gL) - 1).abs() > L_DEV

for _, r in R.iterrows():                                  # A_uncal
    a = (AU[r.video_id] - np.array([r.origin_x, r.origin_y])) / r.L
    a[..., 1] *= -1
    AU[r.video_id] = a

# ---------- 시점별 자세 (A_uncal 기준)
def pose_at(vid, idx):
    if idx is None or np.isnan(idx): return None
    p = AU[vid][int(idx)]
    return None if np.isnan(p).any() else p

def stance_pose(r):
    if not r.stance_ok: return None
    o = int(r.onset); n0 = int(round(STANCE_S * r.fps))
    w = AU[r.video_id][max(0, o - n0):o + 1]
    p = np.nanmedian(w, axis=0)
    return None if np.isnan(p).any() else p

POSES = {}
for _, r in R.iterrows():
    mid = int(round((r.pkh + r.br) / 2))
    POSES[r.video_id] = dict(stance=stance_pose(r), pkh=pose_at(r.video_id, r.pkh), br=pose_at(r.video_id, r.br),
                             fs=pose_at(r.video_id, r.fs) if not np.isnan(r.fs) else None,
                             mid=pose_at(r.video_id, mid))

METHODS = {"S": ["stance"], "M": ["stance", "pkh", "br"], "SH": ["stance"], "MH": ["stance", "pkh", "br"]}
HORIZ = {"S": False, "M": False, "SH": True, "MH": True}


def game_mean(vids, keys, styles):
    """무리(빠른/느린)별 평균을 같은 비중으로 합친 경기 평균 (keys 순서로 이어붙임)"""
    out = []
    for k in keys:
        per = {}
        for st in ("quick", "slow"):
            ps = [POSES[v][k] for v, s in zip(vids, styles) if s == st and POSES[v][k] is not None]
            if len(ps) >= MIN_STYLE: per[st] = np.mean(ps, axis=0)
        if not per:                                         # 무리 구분 불가 → 전체 평균
            ps = [POSES[v][k] for v in vids if POSES[v][k] is not None]
            if not ps: return None
            per["all"] = np.mean(ps, axis=0)
        out.append(np.mean(list(per.values()), axis=0))
    return np.concatenate(out)                              # (12*len(keys), 2)


def fit_affine(src, dst, horizontal_only=False):
    X = np.c_[src, np.ones(len(src))]
    if horizontal_only:                                     # x' = a·x + b·y + c,  y' = y
        cx, *_ = np.linalg.lstsq(X, dst[:, 0], rcond=None)
        M = np.array([[cx[0], 0.0], [cx[1], 1.0], [cx[2], 0.0]])
    else:
        M, *_ = np.linalg.lstsq(X, dst, rcond=None)          # (3,2)
    s = np.linalg.svd(M[:2], compute_uv=False)
    ok = SCALE_RANGE[0] <= s.min() and s.max() <= SCALE_RANGE[1] and s.max() / s.min() <= MAX_ANISO
    return M, ok, s


def apply(M, a):
    sh = a.shape; f = a.reshape(-1, 2)
    return (np.c_[f, np.ones(len(f))] @ M).reshape(sh)


def calibrate(rows, method):
    """rows: R의 부분집합. 세트별 템플릿·경기별 변환 반환"""
    keys = METHODS[method]; gm = {}
    for (sset, d), g in rows.groupby(["analysis_set", "date"]):
        if g.stance_ok.sum() < MIN_STANCE: continue
        m = game_mean(g.video_id.tolist(), keys, g["style"].tolist())
        if m is not None: gm[(sset, d)] = m
    tmpl = {}
    for sset in rows.analysis_set.unique():
        ms = [m for (s, d), m in gm.items() if s == sset]
        if ms: tmpl[sset] = np.mean(ms, axis=0)
    calib = {}
    for (sset, d), m in gm.items():
        M, ok, s = fit_affine(m, tmpl[sset], HORIZ[method])
        calib[(sset, d)] = (M, ok, s, int(((rows.analysis_set == sset) & (rows.date == d) & rows.stance_ok).sum()))
    return tmpl, calib


# ---------- 4-6 검증: 경기별 투구 반반 분할
def spread_stats(rows, Mfor, key):
    """평가용 투구들의 key 시점 자세: 경기 간 퍼짐(경기 평균들의 퍼짐)과 경기 안 퍼짐"""
    out = []
    for sset, gs in rows.groupby("analysis_set"):
        gmeans, within, floor = [], [], []
        for d, g in gs.groupby("date"):
            M = Mfor(sset, d)
            ps = [POSES[v][key] for v in g.video_id if POSES[v][key] is not None]
            if len(ps) < 3: continue
            ps = np.array(ps)
            if M is not None: ps = apply(M, ps)
            mu = ps.mean(axis=0); gmeans.append(mu)
            within.append(np.linalg.norm(ps - mu, axis=2).mean()); floor.append(within[-1] / np.sqrt(len(ps)))
        if len(gmeans) < 5: continue
        gmeans = np.array(gmeans)
        between = np.linalg.norm(gmeans - gmeans.mean(axis=0), axis=2).mean()
        out.append(dict(analysis_set=sset, key=key, between=between, within=np.mean(within), noise_floor=np.mean(floor), n_games=len(gmeans)))
    return out


def pelvis_dx_between(rows, Mfor):
    out = []
    for sset, gs in rows.groupby("analysis_set"):
        med = []
        for d, g in gs.groupby("date"):
            M = Mfor(sset, d); vals = []
            for v in g.video_id:
                a, b = POSES[v]["pkh"], POSES[v]["br"]
                if a is None or b is None: continue
                if M is not None: a, b = apply(M, a), apply(M, b)
                vals.append(b[HIP, 0].mean() - a[HIP, 0].mean())
            if len(vals) >= 3: med.append(np.median(vals))
        if len(med) >= 5: out.append(dict(analysis_set=sset, key="pelvis_dx_PKH_BR", between=np.std(med), within=np.nan, n_games=len(med)))
    return out


R["half"] = R.groupby("date").video_id.transform(lambda s: rng.permutation(len(s)) % 2)
fitR, evalR = R[R.half == 0], R[R.half == 1]
rows = []
for method in ["none", "S", "M", "SH", "MH"]:
    if method == "none":
        Mfor = lambda s, d: None
    else:
        _, calib = calibrate(fitR, method)
        Mfor = lambda s, d, c=calib: (c[(s, d)][0] if (s, d) in c and c[(s, d)][1] else None)
    for key in ["stance", "pkh", "fs", "mid", "br"]:
        for x in spread_stats(evalR, Mfor, key): rows.append(dict(method=method, **x))
    for x in pelvis_dx_between(evalR, Mfor): rows.append(dict(method=method, **x))
require_sample_counts("정규화 평가", [("기존 조건을 만족하는 평가 통계 (경기당 유효 평가투구 3개 이상인 경기 5개 이상)", len(rows), 1, "행")])
V = pd.DataFrame(rows)
V.to_csv(f"{P}/s4_validation.csv", index=False)

# ---------- 방식 선택: 보정에 안 쓴 시점(fs, mid) + 골반 가로이동의 경기 간 퍼짐 감소, 경기 안 퍼짐 유지
base = V[V.method == "none"].set_index(["analysis_set", "key"])
# 정규화 방식 비교에 사용하는 세 평가 항목이 없으면 방식 선택 전에 중단합니다.
available_keys = set(base.index.get_level_values("key"))
require_sample_counts("정규화 방식 비교", [
    (f"{key}의 기존 조건을 만족한 분석 세트별 평가 통계", int(key in available_keys), 1, "종")
    for key in ("fs", "mid", "pelvis_dx_PKH_BR")
])
score = {}
for m in ["S", "M", "SH", "MH"]:
    v = V[V.method == m].set_index(["analysis_set", "key"])
    red = 1 - v.between / base.between
    wchg = v.within / base.within - 1
    held = red.loc[(slice(None), ["fs", "mid", "pelvis_dx_PKH_BR"]), ].mean()
    score[m] = dict(heldout_between_reduction=float(held), all_keys_reduction=float(red.mean()),
                    worst_key_reduction=float(red.min()), max_within_change=float(np.nanmax(np.abs(wchg.values))))
ok_m = [m for m in score if score[m]["max_within_change"] <= 0.10 and score[m]["worst_key_reduction"] >= -0.15
        and score[m]["all_keys_reduction"] > 0.05]
chosen = max(ok_m, key=lambda m: score[m]["all_keys_reduction"]) if ok_m else "none"
json.dump(dict(score=score, chosen=chosen), open(f"{P}/s4_method_choice.json", "w"), ensure_ascii=False, indent=1)

# ---------- 최종: 선택한 방식을 전체 투구로 다시 맞추고 저장
tmpl, calib = {}, {}
for m in ["S", "M", "SH", "MH"]:
    tmpl[m], calib[m] = calibrate(R, m)
calib["none"] = {}
os.makedirs(f"{P}/norm", exist_ok=True)
gc = []
for (sset, d), (M, ok, s, n) in calib[chosen].items():
    gc.append(dict(analysis_set=sset, date=d, n_stance=n, applied=bool(ok), scale_min=s.min(), scale_max=s.max(),
                   anisotropy=s.max() / s.min(), M=json.dumps(M.round(5).tolist())))
GC = pd.DataFrame(gc, columns=["analysis_set", "date", "n_stance", "applied", "scale_min", "scale_max", "anisotropy", "M"]); GC.to_csv(f"{P}/s4_game_calibration.csv", index=False)
summ = []
for _, r in R.iterrows():
    key = (r.analysis_set, r.date)
    c = calib[chosen].get(key)
    applied = bool(c is not None and c[1]); M = c[0] if applied else np.array([[1, 0], [0, 1], [0, 0]], float)
    au = AU[r.video_id]; a = apply(M, au)
    cl = np.load(f"{P}/clean/{r.video_id}.npz")
    np.savez_compressed(f"{P}/norm/{r.video_id}.npz", A=a.astype(np.float32), A_uncal=au.astype(np.float32),
                        valid=~np.isnan(a[..., 0]), interpolated=cl["interpolated"][:, J12],
                        timestamps_sec=cl["timestamps_sec"], frame_indices=cl["frame_indices"], fps=r.fps,
                        origin_px=np.array([r.origin_x, r.origin_y]), L_px=r.L, affine=M, affine_applied=applied,
                        calib_method=chosen, joint_names=np.array(JN))
    summ.append(dict(video_id=r.video_id, date=r.date, analysis_set=r.analysis_set, origin_x=r.origin_x, origin_y=r.origin_y,
                     origin_offset_frames=r.origin_offset_frames, L_px=r.L, L_source=r.L_source, L_dev_flag=r.L_dev_flag,
                     style=r["style"], affine_applied=applied, calib_method=chosen))
pd.DataFrame(summ).to_csv(f"{P}/s4_summary.csv", index=False)
print("대상", len(T), "| 정규화 완료", len(R), "| 최고점 골반 없음 제외", len(T) - len(R))
print("L 출처:", R.L_source.value_counts().to_dict(), "| L 이상 플래그:", int(R.L_dev_flag.sum()))
print("무리:", R["style"].value_counts().to_dict())
print("방식 점수:", json.dumps(score, ensure_ascii=False), "→ 선택:", chosen)
print("보정 적용 경기:", int(GC.applied.sum()), "/", len(GC))
