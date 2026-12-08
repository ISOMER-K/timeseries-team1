"""
feature 검증 (label 없이 할 수 있는 것): 다중공선성, Granger causality, 측정 신뢰도·경기 영향 → feature 선별 표

대상: 보정 없는 run (기본 data/runs/gerrit_cole_v2), main_FF_2022_23 투구.
투구 위치(zone) label 은 쓰지 않는다 — RQ3 평가 경기를 먼저 떼어 놓기 전에 label 로 feature 를 고르면
평가가 낙관적으로 치우친다 (설계 문서 원칙). label 기반 검증은 경기 split 확정 후 학습 경기 안에서 한다.

1. 다중공선성 (요약 feature, 투구당 1행)
   - Spearman 상관 행렬 (쌍마다 둘 다 있는 투구로 계산)
   - complete linkage 계층 군집, 거리 1 − |rho|: 묶음 안 모든 쌍 |rho| ≥ 0.9 → "중복 묶음", 묶음마다 대표 1개
     대표 = 결측이 적은 것 → source_relationship (direct > indirect > hypothesis) → 묶음 안 평균 |rho| 가 큰 것(중심)
   - 대표들 (coverage ≥ 0.8) 의 VIF = Spearman 상관 행렬 역행렬의 대각. VIF > 10 을 큰 것부터 하나씩 빼며 기록
2. Granger causality (시계열 feature, 원래 시간축, PKH ~ BR* 구간)
   - 미리 정한 근위→원위 쌍 (골반 → 몸통·어깨 → 팔꿈치 → 손목 등), 두 방향 모두 검정
   - 1차 차분 시계열, lag 1·2. 투구마다 F 검정 → 기각 비율 (우연이면 5%), 방향 비교
   - pooled: 투구 고정효과(투구별 평균 제거) 후 전체를 쌓아 추가 설명력(partial R²)
   - 평활 전 좌표(features_ts_nosmooth.npz)로도 반복 (Savitzky–Golay 평활이 만드는 자기상관 확인)
   - 보조: 차분 시계열의 lag −3~+3 교차상관 (투구 평균)
3. 측정 신뢰도와 경기 영향 (label 없음)
   - coverage: 값이 있는 투구 비율
   - 평활 민감도: 이벤트 시점 값(@pkh/@fs/@br_proxy)의 평활 전후 차이 중앙값 / 투구 간 SD
   - 측정 잡음 비: 준비 자세(onset 직전 0.25 s, 거의 정지) 안에서 1차 추세를 뺀 SD 의 중앙값 / 이벤트 시점 투구 간 SD
   - 경기 비중 η²: 투구 간 차이 중 game_id 로 설명되는 비율 (카메라·경기 조건이 섞인 정도)
4. 선별 표 (feature_screening.csv): 위 지표 + 묶음·대표·VIF + 등급 (기준은 아래 TIER 에 고정)
   필수 feature (MUST_KEEP, 28개): 투구폼 분석에 항상 포함. 묶음 대표 우선, 주의 조건은 "확인할 점"으로만 기록 (must_keep_features.csv)

출력: <run>/feature_validation/
사용법: python feature_validation.py [config.yaml]   (기본 config_gerrit_cole.yaml)
"""
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.cluster import hierarchy as hc
from scipy.spatial.distance import squareform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import load_config, frames
import ts_common as tc

warnings.filterwarnings("ignore")
SET = "main_FF_2022_23"
RHO_DUP = 0.9          # 중복 묶음 기준 |rho|
VIF_MAX = 10.0
MIN_COV_CORR = 0.5     # 상관 행렬에 넣을 최소 coverage
MIN_COV_VIF = 0.8
TIER = dict(smooth_sens=0.30, noise_ratio=0.50, game_eta2=0.50)   # 주의 등급 기준 (넘으면 caution)
SRC_RANK = {"direct": 0, "indirect": 1, "hypothesis": 2}
# 필수 feature (투구폼 분석에 항상 포함, 2026-11-07 확정). label·RQ 결과를 보기 전에 정한 목록.
# 중복 묶음에 들어 있으면 이 feature 가 대표가 되고, 주의 조건에 걸려도 빼지 않는다 (tier = must_keep, 확인할 점은 tier_reason 에 기록)
MUST_KEEP = [  # (feature, 영역, 의미)
    ("d_onset_pkh_ms", "템포", "다리 들기까지 시간 (windup 템포)"),
    ("d_pkh_fs_ms", "템포", "stride 구간 시간"),
    ("d_fs_br_ms", "템포", "arm action 구간 시간"),
    ("d_onset_br_ms", "템포", "전체 투구 동작 시간"),
    ("lead_hip_angle@pkh", "다리 들기", "다리 들기 높이 (앞 엉덩이 굴곡)"),
    ("lead_knee_angle@pkh", "다리 들기", "다리 들기 자세 (앞무릎)"),
    ("ankle_dist@fs", "stride", "stride 길이"),
    ("pelvis_x@fs", "stride", "골반 전진 (drive)"),
    ("lead_knee_angle@fs", "앞다리", "착지 때 앞무릎 굴곡"),
    ("lead_knee_angle@br_proxy", "앞다리", "release 때 앞무릎 (앞다리 버팀)"),
    ("proj_trunk_tilt_deg@fs", "몸통", "착지 때 몸통 기울기"),
    ("proj_trunk_tilt_deg@br_proxy", "몸통", "release 때 몸통 기울기"),
    ("proj_hip_line_deg@fs", "회전", "착지 때 골반 방향"),
    ("proj_shoulder_line_deg@fs", "회전", "착지 때 어깨 방향 (골반–어깨 분리)"),
    ("proj_sep_lag_ms", "회전", "골반–어깨 회전 시차"),
    ("tcross_shoulder_dx_ms", "회전", "어깨 회전 시점"),
    ("throw_shoulder_angle@fs", "던지는 팔", "착지 때 어깨 벌림"),
    ("throw_elbow_angle@fs", "던지는 팔", "착지 때 팔꿈치 굴곡 (arm cocking)"),
    ("throw_shoulder_angle@br_proxy", "던지는 팔", "release 때 어깨 벌림 (arm slot)"),
    ("throw_elbow_angle@br_proxy", "던지는 팔", "release 때 팔꿈치"),
    ("glove_elbow_angle@fs", "글러브 팔", "착지 때 글러브 팔 위치"),
    ("wrist_at_brproxy_x", "release 위치", "release point 가로"),
    ("wrist_at_brproxy_y", "release 위치", "release point 높이"),
    ("s4_wrist_peak_speed", "속도", "손목 최고 속도"),
    ("peak_spd_pelvis", "속도", "골반 최고 속도"),
    ("tpeak_spd_pelvis_ms", "운동 사슬", "골반 속도 peak 시점"),
    ("tpeak_spd_throw_elbow_ms", "운동 사슬", "팔꿈치 속도 peak 시점"),
    ("cons_rmse_all_prerelease", "일관성", "release 전 전체 동작의 template 대비 차이 (RQ1)"),
]
MUST = {f for f, _, _ in MUST_KEEP}
GRANGER_PAIRS = [   # (원인 후보, 결과 후보, 근거)
    ("proj_hip_line_deg", "proj_shoulder_line_deg", "골반 회전 → 어깨선 회전"),
    ("hip_dx", "shoulder_dx", "골반 회전 proxy → 어깨 회전 proxy"),
    ("lead_knee_angle", "proj_hip_line_deg", "앞다리 → 골반 회전"),
    ("pelvis_x", "proj_hip_line_deg", "stride 이동 → 골반 회전"),
    ("proj_shoulder_line_deg", "throw_shoulder_angle", "어깨선 회전 → 던지는 어깨"),
    ("throw_shoulder_angle", "throw_elbow_angle", "어깨 → 팔꿈치"),
    ("throw_elbow_angle", "spd_throw_wrist", "팔꿈치 → 손목 속도"),
    ("proj_trunk_tilt_deg", "spd_throw_wrist", "몸통 기울기 → 손목 속도"),
]
LAGS = (1, 2)
RNG = np.random.default_rng(0)


def say(msg, log):
    print(msg); log.append(msg)


# ---------------------------------------------------------------- 공통
def eta2(y, g):
    d = pd.DataFrame({"y": y, "g": g}).dropna()
    if d.y.nunique() < 2 or d.g.nunique() < 2:
        return np.nan
    gs = d.groupby("g").y
    ssb = (gs.count() * (gs.mean() - d.y.mean()) ** 2).sum()
    sst = ((d.y - d.y.mean()) ** 2).sum()
    return ssb / sst if sst > 0 else np.nan


# ---------------------------------------------------------------- 1. 다중공선성
def multicollinearity(S, dic, out, log):
    feats = dic[(dic.kind == "scalar") & dic.source_relationship.isin(SRC_RANK)].name
    feats = [f for f in feats if f in S.columns]
    cov = S[feats].notna().mean()
    const = [f for f in feats if S[f].nunique(dropna=True) <= 1]
    use = [f for f in feats if cov[f] >= MIN_COV_CORR and f not in const]
    say(f"[다중공선성] 요약 feature {len(feats)}개 → 상관 행렬 {len(use)}개 "
        f"(coverage < {MIN_COV_CORR} 제외 {sum(cov < MIN_COV_CORR)}, 상수 {len(const)})", log)
    rho = S[use].corr(method="spearman", min_periods=200)
    rho.to_csv(out / "spearman_matrix.csv", float_format="%.4f")
    A = rho.abs().fillna(0).to_numpy().copy(); np.fill_diagonal(A, 1.0)
    iu = np.triu_indices(len(use), 1)
    vals = A[iu]
    say(f"  쌍 {len(vals):,}개: |rho| ≥ 0.9 {np.mean(vals >= 0.9) * 100:.1f}%, ≥ 0.7 {np.mean(vals >= 0.7) * 100:.1f}%, "
        f"중앙값 {np.median(vals):.2f}", log)
    D = 1 - A; np.fill_diagonal(D, 0)
    Z = hc.linkage(squareform(D, checks=False), method="complete")
    cl = hc.fcluster(Z, t=1 - RHO_DUP, criterion="distance")
    meta = dic.set_index("name")
    rows = []
    for c in np.unique(cl):
        idx = np.where(cl == c)[0]; mem = [use[i] for i in idx]
        cen = A[np.ix_(idx, idx)].mean(1)
        key = sorted(range(len(mem)), key=lambda k: (mem[k] not in MUST, -round(cov[mem[k]], 3),
                                                     SRC_RANK.get(meta.loc[mem[k], "source_relationship"], 3), -cen[k]))
        rep = mem[key[0]]
        for k, f in enumerate(mem):
            rows.append(dict(feature=f, cluster=int(c), cluster_size=len(mem), representative=rep, is_rep=f == rep,
                             max_abs_rho_in_cluster=float(np.max(np.delete(A[idx[k], idx], k))) if len(mem) > 1 else np.nan))
    C = pd.DataFrame(rows)
    n_multi = (C.groupby("cluster").cluster_size.first() > 1).sum()
    say(f"  중복 묶음 (모든 쌍 |rho| ≥ {RHO_DUP}): {n_multi}개 묶음, 묶음에 속한 feature {int((C.cluster_size > 1).sum())}개 "
        f"→ 대표만 남기면 {C.is_rep.sum()}개", log)
    # 가장 큰 묶음 몇 개
    big = C[C.cluster_size > 1].groupby("cluster").agg(size=("feature", "size"), rep=("representative", "first"),
                                                        members=("feature", lambda s: ", ".join(s)))
    big = big.sort_values("size", ascending=False)
    big.to_csv(out / "redundant_clusters.csv")
    for _, b in big.head(8).iterrows():
        say(f"    [{b['size']}] 대표 {b.rep}: {b.members[:160]}", log)
    # VIF (대표, coverage ≥ MIN_COV_VIF)
    reps = [f for f in C[C.is_rep].feature if cov[f] >= MIN_COV_VIF]
    R = S[reps].corr(method="spearman").fillna(0).to_numpy().copy()
    cur = list(reps); dropped = []
    while True:
        Rc = R[np.ix_([reps.index(f) for f in cur], [reps.index(f) for f in cur])]
        vif = np.diag(np.linalg.pinv(Rc))
        cand = np.where([f in MUST for f in cur], -np.inf, vif)      # 필수 feature 는 빼지 않는다
        k = int(np.argmax(cand))
        if cand[k] <= VIF_MAX:
            break
        dropped.append(dict(feature=cur[k], vif_at_drop=float(vif[k]), step=len(dropped) + 1)); cur.pop(k)
    vif_final = dict(zip(cur, np.diag(np.linalg.pinv(R[np.ix_([reps.index(f) for f in cur], [reps.index(f) for f in cur])]))))
    V0 = dict(zip(reps, np.diag(np.linalg.pinv(R))))
    pd.DataFrame(dropped).to_csv(out / "vif_drop_order.csv", index=False)
    nm = {f: v for f, v in vif_final.items() if f not in MUST}; mk = {f: v for f, v in vif_final.items() if f in MUST}
    say(f"  VIF: 대표 {len(reps)}개 (coverage ≥ {MIN_COV_VIF}) 중 처음 VIF > {VIF_MAX}: {sum(v > VIF_MAX for v in V0.values())}개 "
        f"→ 필수 feature 는 두고 큰 것부터 {len(dropped)}개 빼면 남은 {len(cur)}개 (필수 아닌 것 최대 VIF {max(nm.values()):.1f}; "
        f"필수 {len(mk)}개 중 VIF > {VIF_MAX:g}: {sum(v > VIF_MAX for v in mk.values())}개 — "
        + ", ".join(f"{f} {v:.0f}" for f, v in sorted(mk.items(), key=lambda x: -x[1]) if v > VIF_MAX) + ")", log)
    C["vif_final"] = C.feature.map(vif_final)
    C["vif_initial"] = C.feature.map(V0)
    C["in_low_vif_set"] = C.feature.isin(cur)
    # 그림: 군집 순서 heatmap
    order = hc.leaves_list(Z)
    grp = meta.loc[[use[i] for i in order], "group"].to_numpy()
    fig = plt.figure(figsize=(13, 12))
    ax = fig.add_axes([0.08, 0.05, 0.8, 0.85])
    im = ax.imshow(rho.to_numpy()[np.ix_(order, order)], cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ug = sorted(set(grp)); cmap = plt.get_cmap("tab20", len(ug))
    gx = np.array([ug.index(g) for g in grp])
    axg = fig.add_axes([0.08, 0.905, 0.8, 0.015]); axg.imshow(gx[None, :], cmap=cmap, aspect="auto"); axg.axis("off")
    cax = fig.add_axes([0.9, 0.3, 0.015, 0.35]); fig.colorbar(im, cax=cax, label="Spearman rho")
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(len(ug))]
    fig.legend(handles, ug, loc="lower right", fontsize=7, ncol=1, bbox_to_anchor=(0.995, 0.67), frameon=False)
    fig.suptitle(f"Spearman correlation of {len(use)} scalar features (hierarchical-cluster order, main FF n={len(S)})", fontsize=12)
    fig.savefig(out / "spearman_heatmap.png", dpi=110); plt.close(fig)
    return C, cov, const


# ---------------------------------------------------------------- 2. Granger
def _lagmat(x, p):
    return np.column_stack([x[p - k:len(x) - k] for k in range(1, p + 1)])


def granger_one(x, y, p):
    """y_t ~ y_{t-1..p} (+ x_{t-1..p}). 반환 (F, p값, n, rss_r, rss_u)"""
    n = len(y) - p
    if n < 3 * p + 6:
        return None
    Y = y[p:]; Ly = _lagmat(y, p); Lx = _lagmat(x, p)
    Xr = np.column_stack([np.ones(n), Ly]); Xu = np.column_stack([Xr, Lx])
    rr = Y - Xr @ np.linalg.lstsq(Xr, Y, rcond=None)[0]; ru = Y - Xu @ np.linalg.lstsq(Xu, Y, rcond=None)[0]
    rss_r, rss_u = rr @ rr, ru @ ru
    df2 = n - Xu.shape[1]
    if rss_u <= 0 or df2 <= 0:
        return None
    F = ((rss_r - rss_u) / p) / (rss_u / df2)
    return F, stats.f.sf(F, p, df2), n, rss_r, rss_u


def pooled_partial_r2(series, p):
    """투구 고정효과(투구별 평균 제거) 후 쌓은 회귀의 추가 설명력: (rss_r − rss_u)/rss_r"""
    Ys, Ry, Rx = [], [], []
    for x, y in series:
        if len(y) - p < 3 * p + 6:
            continue
        Y = y[p:]; Ly = _lagmat(y, p); Lx = _lagmat(x, p)
        Ys.append(Y - Y.mean()); Ry.append(Ly - Ly.mean(0)); Rx.append(Lx - Lx.mean(0))
    Y = np.concatenate(Ys); Ly = np.vstack(Ry); Lx = np.vstack(Rx)
    rr = Y - Ly @ np.linalg.lstsq(Ly, Y, rcond=None)[0]
    Xu = np.column_stack([Ly, Lx]); ru = Y - Xu @ np.linalg.lstsq(Xu, Y, rcond=None)[0]
    return float((rr @ rr - ru @ ru) / (rr @ rr)), len(Ys)


def windows(X, names, ev, ids):
    out = {}
    for v in ids:
        a, b = ev.loc[v, "pkh_idx"], ev.loc[v, "br_idx"]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        out[v] = X[v][int(a):int(b) + 1]
    return out


WRAPPED = ("proj_shoulder_line_deg", "proj_hip_line_deg", "proj_throw_arm_deg")   # frame 마다 360° 창에 접은 각도


def dif(x, name):
    d = np.diff(x)
    return (d + 180) % 360 - 180 if name in WRAPPED else d     # 접기 경계를 넘는 ±360° 점프 제거


def granger(Xs, Xn, names, ev, ids, out, log):
    say("[Granger] PKH ~ BR* 구간, 1차 차분, lag 1·2, 미리 정한 쌍 8개 × 두 방향", log)
    rows, xc_rows = [], []
    for label, X in (("smoothed", Xs), ("unsmoothed", Xn)):
        W = windows(X, names, ev, ids)
        for cause, eff, why in GRANGER_PAIRS:
            i, j = names.index(cause), names.index(eff)
            for a, b, direction in ((i, j, "forward"), (j, i, "reverse")):
                ser = []
                for v, w in W.items():
                    x, y = w[:, a], w[:, b]
                    ok = np.isfinite(x) & np.isfinite(y)
                    if ok.sum() != len(x):          # 구간 안 결측이 있으면 제외 (차분이 끊김)
                        continue
                    ser.append((dif(x, names[a]), dif(y, names[b])))
                # 기준선(surrogate): x 를 다른 투구의 것으로 바꿔 짝을 깬 뒤 같은 검정 → 실제 관계가 없을 때의 기각 비율
                perm = RNG.permutation(len(ser))
                sur = []
                for k, (x, y) in enumerate(ser):
                    xo = ser[perm[k]][0]; m = min(len(xo), len(y))
                    sur.append((xo[:m], y[:m]))
                for p in LAGS:
                    res = [granger_one(x, y, p) for x, y in ser]
                    res = [r for r in res if r is not None]
                    pv = np.array([r[1] for r in res])
                    pr2, npool = pooled_partial_r2(ser, p)
                    rs = [granger_one(x, y, p) for x, y in sur]
                    ps = np.array([r[1] for r in rs if r is not None])
                    pr2_s, _ = pooled_partial_r2(sur, p)
                    rows.append(dict(series=label, pair=f"{cause} → {eff}", rationale=why, direction=direction,
                                     x=names[a], y=names[b], lag=p, n_pitches=len(pv),
                                     median_len=float(np.median([len(s[1]) for s in ser])) if ser else np.nan,
                                     reject_rate_005=float(np.mean(pv < 0.05)) if len(pv) else np.nan,
                                     median_p=float(np.median(pv)) if len(pv) else np.nan,
                                     surrogate_reject_rate=float(np.mean(ps < 0.05)) if len(ps) else np.nan,
                                     pooled_partial_r2=pr2, surrogate_pooled_partial_r2=pr2_s))
                if label == "smoothed" and direction == "forward":
                    cc = []
                    for x, y in ser:
                        r = []
                        for k in range(-3, 4):      # k > 0: x 가 k frame 먼저
                            xa, ya = (x[:len(x) - k], y[k:]) if k >= 0 else (x[-k:], y[:len(y) + k])
                            r.append(np.corrcoef(xa, ya)[0, 1] if len(xa) > 3 and xa.std() > 0 and ya.std() > 0 else np.nan)
                        cc.append(r)
                    cc = np.nanmean(np.array(cc), 0)
                    xc_rows.append(dict(pair=f"{cause} → {eff}", **{f"lag{k:+d}": cc[k + 3] for k in range(-3, 4)},
                                        peak_lag=int(np.nanargmax(np.abs(cc)) - 3)))
    G = pd.DataFrame(rows); G.to_csv(out / "granger_results.csv", index=False, float_format="%.4f")
    XC = pd.DataFrame(xc_rows); XC.to_csv(out / "lagged_xcorr.csv", index=False, float_format="%.4f")
    piv = G[G.lag == 1].pivot_table(index="pair", columns=["series", "direction"], values="reject_rate_005")
    say("  투구별 F 검정 기각 비율 (lag 1, 우연이면 0.05):\n" + piv.round(3).to_string(), log)
    sp = G[G.lag == 1].pivot_table(index="pair", columns=["series", "direction"], values="surrogate_reject_rate")
    say("  기준선: 짝을 섞은 surrogate 의 기각 비율 (lag 1):\n" + sp.round(3).to_string(), log)
    say("  pooled 추가 설명력 partial R² (lag 1, smoothed): forward / reverse / surrogate(forward)", log)
    for pr in G.pair.unique():
        f = G[(G.pair == pr) & (G.lag == 1) & (G.series == "smoothed")].set_index("direction")
        say(f"    {pr}: {f.pooled_partial_r2.get('forward', np.nan):.4f} / {f.pooled_partial_r2.get('reverse', np.nan):.4f}"
            f" / {f.surrogate_pooled_partial_r2.get('forward', np.nan):.4f}", log)
    say("  차분 교차상관 최대 lag (양수 = 원인 후보가 먼저): " + ", ".join(f"{r.pair.split(' → ')[0]}→…{r.peak_lag:+d}" for r in XC.itertuples()), log)
    return G, XC


# ---------------------------------------------------------------- 3. 측정 신뢰도·경기 영향
def reliability(S, Xs, Xn, names, ev, ids, fps_map, cfg, log):
    say("[신뢰도] 평활 민감도, 준비 자세 측정 잡음 비, 경기 비중", log)
    st_sec = cfg["stage4"]["stance_sec"]
    noise = {}
    for j, f in enumerate(names):
        sd = []
        for v in ids:
            o = ev.loc[v, "onset_idx"]
            if not (bool(ev.loc[v, "stance_ok"]) and np.isfinite(o)):
                continue
            o = int(o); w = Xs[v][max(0, o - frames(st_sec, fps_map[v])):o + 1, j]
            w = w[np.isfinite(w)]
            if len(w) >= 5:
                t = np.arange(len(w)); r = w - np.polyval(np.polyfit(t, w, 1), t)
                sd.append(r.std(ddof=2))
        noise[f] = np.median(sd) if sd else np.nan
    rows = []
    for col in S.columns:
        if "@" not in col:
            continue
        base, evn = col.split("@")
        if base not in names:
            continue
        j = names.index(base); k = {"pkh": "pkh_idx", "fs": "fs_idx", "br_proxy": "br_idx"}[evn]
        a, b = [], []
        for v in ids:
            i = ev.loc[v, k]
            if np.isfinite(i):
                a.append(Xs[v][int(i), j]); b.append(Xn[v][int(i), j])
        a, b = np.array(a), np.array(b); ok = np.isfinite(a) & np.isfinite(b)
        sd = np.nanstd(a)
        rows.append(dict(feature=col, smooth_sens=np.median(np.abs(a[ok] - b[ok])) / sd if sd > 0 else np.nan,
                         noise_ratio=noise[base] / sd if sd > 0 else np.nan))
    Rl = pd.DataFrame(rows).set_index("feature")
    say(f"  이벤트 시점 feature {len(Rl)}개: 평활 민감도 > {TIER['smooth_sens']} {int((Rl.smooth_sens > TIER['smooth_sens']).sum())}개, "
        f"측정 잡음 비 > {TIER['noise_ratio']} {int((Rl.noise_ratio > TIER['noise_ratio']).sum())}개", log)
    NT = pd.DataFrame({"feature": names, "stance_noise_sd": [noise[f] for f in names]})
    return Rl, NT


# ---------------------------------------------------------------- 5. 근거 그림 (문서용)
BLUE, GRAY, RED = "#2a78d6", "#9aa3ad", "#d23f3a"


def evidence_figures(S, T, G, XC, rho, out):
    T = T.copy(); T["is_rep"] = T.is_rep.fillna(False).astype(bool)
    # (1) 다중공선성: |rho| 분포 + 중복 묶음 예시 산점도 3개
    A = rho.abs().to_numpy(); iu = np.triu_indices(len(A), 1); v = A[iu]; v = v[np.isfinite(v)]
    big = T[(T.cluster_size > 1) & ~T.is_rep].copy()
    big["rho_rep"] = [abs(rho.loc[r.representative, r.feature]) for r in big.itertuples()]
    ex = []      # 예시: 정의상 같은 값 1개 + |rho| 0.90~0.97 인 "거의 같은 값" 2개 (서로 다른 묶음)
    for lo_, hi_, n_ in [(0.995, 1.01, 1), (0.90, 0.97, 2)]:
        for _, r in big[(big.rho_rep >= lo_) & (big.rho_rep < hi_)].sort_values("rho_rep", ascending=False).iterrows():
            if r.representative not in [e[0] for e in ex] and sum(lo_ <= abs(rho.loc[a, b]) < hi_ for a, b in ex) < n_:
                ex.append((r.representative, r.feature))
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    ax[0].hist(v, bins=50, color=BLUE); ax[0].axvline(RHO_DUP, color=RED, ls="--")
    ax[0].set_yscale("log"); ax[0].set_xlabel("|Spearman rho| (feature pairs)"); ax[0].set_ylabel("Pairs (log)")
    ax[0].set_title(f"{len(v):,} pairs, |rho| ≥ {RHO_DUP}: {np.mean(v >= RHO_DUP) * 100:.1f}%")
    for k, (a, b) in enumerate(ex, 1):
        d = S[[a, b]].dropna()
        ax[k].scatter(d[a], d[b], s=3, alpha=0.4, color=BLUE)
        r = stats.spearmanr(d[a], d[b]).correlation
        ax[k].set_xlabel(f"{a}\n(representative)", fontsize=8); ax[k].set_ylabel(b, fontsize=8)
        ax[k].set_title(f"Redundant pair: rho = {r:.2f}", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_multicollinearity_examples.png", dpi=130); plt.close(fig)

    # (2) VIF: 처음 VIF 분포와 빼는 과정
    D = pd.read_csv(out / "vif_drop_order.csv")
    vi = T[T.is_rep & T.vif_initial.notna()].vif_initial
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(np.log10(vi), bins=40, color=BLUE); ax[0].axvline(1, color=RED, ls="--")
    ax[0].set_xlabel("log10(VIF) — representatives"); ax[0].set_ylabel("Features")
    ax[0].set_title(f"Initial VIF > {VIF_MAX:g}: {int((vi > VIF_MAX).sum())} / {len(vi)}")
    ax[1].plot(D.step, D.vif_at_drop, "o-", color=BLUE, ms=3); ax[1].axhline(VIF_MAX, color=RED, ls="--")
    ax[1].set_yscale("log"); ax[1].set_xlabel("Removal step"); ax[1].set_ylabel("VIF at removal (log)")
    ax[1].set_title(f"Removing the largest {len(D)} non-essential features leaves the rest ≤ {VIF_MAX:g}", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_vif.png", dpi=130); plt.close(fig)

    # (3) Granger: pooled partial R² (정방향 / 역방향 / 기준선), 평활 전후
    g = G[G.lag == 1]
    pairs = list(dict.fromkeys(g.pair))
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True)
    for k, series in enumerate(["smoothed", "unsmoothed"]):
        h = g[g.series == series]
        f = h[h.direction == "forward"].set_index("pair").pooled_partial_r2.reindex(pairs)
        r = h[h.direction == "reverse"].set_index("pair").pooled_partial_r2.reindex(pairs)
        su = h[h.direction == "forward"].set_index("pair").surrogate_pooled_partial_r2.reindex(pairs)
        y = np.arange(len(pairs)); w = 0.27
        ax[k].barh(y - w, f, w, color=BLUE, label="Forward (candidate cause → effect)")
        ax[k].barh(y, r, w, color=GRAY, label="Reverse")
        ax[k].barh(y + w, su, w, color="#f0a35e", label="Surrogate (shuffled pairing)")
        ax[k].set_yticks(y); ax[k].set_yticklabels(pairs, fontsize=10); ax[k].invert_yaxis()
        ax[k].set_xlabel("Partial R² added (lag 1, pitch fixed effects)", fontsize=10)
        ax[k].set_title("Smoothed" if series == "smoothed" else "Unsmoothed")
    ax[0].legend(fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "fig_granger_partial_r2.png", dpi=130); plt.close(fig)

    # (4) Granger: 투구별 F 검정 기각 비율 — 실제 vs 기준선 (해석하면 안 되는 이유)
    h = g[(g.series == "smoothed") & (g.direction == "forward")].set_index("pair").reindex(pairs)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(pairs))
    ax.barh(y - 0.2, h.reject_rate_005, 0.4, color=BLUE, label="Actual pairs")
    ax.barh(y + 0.2, h.surrogate_reject_rate, 0.4, color="#f0a35e", label="Surrogate (shuffled pairing)")
    ax.axvline(0.05, color=RED, ls="--", label="Nominal 5%")
    ax.set_yticks(y); ax.set_yticklabels(pairs, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("Share of per-pitch F tests with p < 0.05 (smoothed, lag 1)"); ax.legend(fontsize=8)
    ax.set_title("Unrelated pairs are mostly 'significant' > 20% of the time → per-pitch rates are not evidence", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_granger_reject_rate.png", dpi=130); plt.close(fig)

    # (5) Granger: 차분 교차상관 (lag 0 에서 최대)
    fig, ax = plt.subplots(figsize=(8, 4))
    lags = list(range(-3, 4)); cmap = plt.get_cmap("tab10")
    for k, r in enumerate(XC.itertuples()):
        ax.plot(lags, [XC.iloc[k][f"lag{l:+d}"] for l in lags], "o-", ms=3, color=cmap(k % 10), label=r.pair)
    ax.axvline(0, color=GRAY, lw=0.8); ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("Lag (frames, + = candidate cause leads)"); ax.set_ylabel("Correlation of differenced series (mean over pitches)")
    ax.set_title("Most pairs peak at lag 0 → 30 fps cannot resolve frame-level ordering", fontsize=10)
    ax.legend(fontsize=6.5, ncol=2, loc="lower center")
    fig.tight_layout(); fig.savefig(out / "fig_granger_xcorr.png", dpi=130); plt.close(fig)

    # (6) 경기 영향 예시: η² 높은 feature vs 낮은 feature 의 경기별 분포
    rep = T[T.is_rep & T.game_eta2.notna()]
    cont = rep[[S[f].nunique() > 200 for f in rep.feature]]          # 연속값 feature 중에서 고름
    hi = cont.nlargest(1, "game_eta2").feature.iloc[0]; lo = cont.nsmallest(1, "game_eta2").feature.iloc[0]
    fig, ax = plt.subplots(2, 1, figsize=(14, 6.4))
    for k, f in enumerate([hi, lo]):
        d = S[["game_id", f]].dropna()
        order = d.groupby("game_id")[f].median().sort_values().index
        ax[k].boxplot([d[d.game_id == gid][f] for gid in order], widths=0.6, showfliers=False,
                      medianprops=dict(color=RED), boxprops=dict(color=BLUE), whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
        ax[k].set_xticks([]); ax[k].set_ylabel(f, fontsize=8)
        ax[k].set_title(f"{f}: game share η² = {eta2(d[f], d.game_id):.2f}  ({len(order)} games, sorted by median)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_game_effect_examples.png", dpi=130); plt.close(fig)

    # (7) 신뢰도 예시: 평활 민감도가 가장 큰 feature 의 평활 전후 값
    # (reliability() 에서 계산한 값을 다시 계산하지 않고 표만 사용)
    # (8) 선별 결과: group 별 등급
    tab = T.groupby(["group", "tier"]).size().unstack(fill_value=0).reindex(columns=["must_keep", "core", "caution", "redundant", "exclude"], fill_value=0)
    tab = tab.loc[tab.sum(1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8.5, 4.2)); left = np.zeros(len(tab))
    for c, col in zip(tab.columns, ["#123f7a", BLUE, "#f0a35e", GRAY, RED]):
        ax.barh(tab.index, tab[c], left=left, color=col, label=c); left += tab[c].to_numpy()
    ax.set_xlabel("Features"); ax.legend(fontsize=8, loc="lower right"); ax.set_title("Screening tier by feature group", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "fig_screening_by_group.png", dpi=130); plt.close(fig)


def smoothing_example(S, Xs, Xn, names, ev, T, out):
    r = T.dropna(subset=["smooth_sens"])
    f_hi = r.nlargest(1, "smooth_sens").feature.iloc[0]; f_lo = r.nsmallest(1, "smooth_sens").feature.iloc[0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, col in enumerate([f_lo, f_hi]):
        base, evn = col.split("@"); j = names.index(base); key = {"pkh": "pkh_idx", "fs": "fs_idx", "br_proxy": "br_idx"}[evn]
        a, b = [], []
        for v in S.video_id:
            i = ev.loc[v, key]
            if np.isfinite(i):
                a.append(Xs[v][int(i), j]); b.append(Xn[v][int(i), j])
        a, b = np.array(a), np.array(b); ok = np.isfinite(a) & np.isfinite(b)
        ax[k].scatter(b[ok], a[ok], s=3, alpha=0.4, color=BLUE)
        lim = [np.nanpercentile(np.r_[a[ok], b[ok]], 0.5), np.nanpercentile(np.r_[a[ok], b[ok]], 99.5)]
        ax[k].plot(lim, lim, color=RED, lw=1); ax[k].set_xlim(lim); ax[k].set_ylim(lim)
        ax[k].set_xlabel("Unsmoothed"); ax[k].set_ylabel("Smoothed")
        sens = T.set_index("feature").smooth_sens[col]
        ax[k].set_title(f"{col}\nsmoothing sensitivity {sens:.2f} ({'lowest' if k == 0 else 'highest'})", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_smoothing_examples.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------- 실행
def run(cfg):
    P = tc.run_paths(cfg); F = P["feat_dir"]; out = P["base"] / "feature_validation"; out.mkdir(exist_ok=True)
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}       # 한글 글꼴: 있는 것만 (Windows = Malgun Gothic)
    plt.rcParams["font.family"] = [f for f in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"] if f in have] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    log = []
    S_all = pd.read_csv(F / "features_scalar.csv")
    S = S_all[S_all.analysis_set == SET].reset_index(drop=True)
    dic = pd.read_csv(F / "feature_dictionary.csv")
    ev = pd.read_csv(P["s4_events"]).set_index("video_id")
    say(f"run = {P['base'].name}, 세트 = {SET}, 투구 {len(S)}개, 경기 {S.game_id.nunique()}개 (label 미사용)", log)
    C, cov, const = multicollinearity(S, dic, out, log)

    Xs, names, _ = tc.load_features_ts(F / "features_ts.npz")
    Xn, names_n, _ = tc.load_features_ts(F / "features_ts_nosmooth.npz")
    assert names == names_n
    ok = ev.loc[S.video_id]
    ids = list(ok[ok.ok_pkh_br.astype(bool)].index)
    G, XC = granger(Xs, Xn, names, ev, ids, out, log)

    fps_map = dict(zip(S_all.video_id, S_all.fps)) if "fps" in S_all else {v: float(cfg["stage2"]["target_fps"]) for v in ids}
    Rl, NT = reliability(S, Xs, Xn, names, ev, list(S.video_id), fps_map, cfg, log)
    NT.to_csv(out / "ts_stance_noise.csv", index=False, float_format="%.5f")

    # 4. 선별 표
    meta = dic.set_index("name")
    feats = [f for f in dic[(dic.kind == "scalar") & dic.source_relationship.isin(SRC_RANK)].name if f in S.columns]
    T = pd.DataFrame({"feature": feats})
    T["group"] = T.feature.map(meta.group); T["source_relationship"] = T.feature.map(meta.source_relationship)
    T["fit_scope"] = T.feature.map(meta.fit_scope); T["coverage"] = T.feature.map(cov)
    T["game_eta2"] = [eta2(S[f], S.game_id) for f in feats]
    T = T.merge(C, on="feature", how="left").merge(Rl, left_on="feature", right_index=True, how="left")
    T["release_frame_snapshot"] = T.feature.str.endswith("@br_proxy") | T.feature.str.startswith("wrist_at_brproxy")

    def tier(r):
        if r.feature in const or r.coverage < MIN_COV_CORR:
            return "exclude", "상수 또는 coverage < 0.5"
        if not r.is_rep and r.feature not in MUST:
            return "redundant", f"|rho| ≥ {RHO_DUP} 묶음, 대표 = {r.representative}"
        why = []
        if r.smooth_sens > TIER["smooth_sens"]: why.append(f"평활 민감도 {r.smooth_sens:.2f}")
        if r.noise_ratio > TIER["noise_ratio"]: why.append(f"측정 잡음 비 {r.noise_ratio:.2f}")
        if r.game_eta2 > TIER["game_eta2"]: why.append(f"경기 비중 η² {r.game_eta2:.2f}")
        if r.release_frame_snapshot: why.append("BR* 한 frame 값 (frame 위치에 민감)")
        if str(r.fit_scope).startswith("all_data"): why.append("template 의존 (fit_scope all_data)")
        if r.feature in MUST:
            return "must_keep", ("확인할 점: " + "; ".join(why)) if why else ""
        return ("caution", "; ".join(why)) if why else ("core", "")
    missing = MUST - set(T.feature)
    if missing:
        raise ValueError(f"MUST_KEEP 에 없는 feature: {sorted(missing)}")
    T[["tier", "tier_reason"]] = T.apply(lambda r: pd.Series(tier(r)), axis=1)
    MK = pd.DataFrame(MUST_KEEP, columns=["feature", "area", "meaning"]).merge(
        T[["feature", "group", "coverage", "game_eta2", "smooth_sens", "noise_ratio", "cluster", "cluster_size", "tier_reason"]], on="feature", how="left")
    MK["needs_check"] = MK.tier_reason.fillna("").ne("")
    MK.to_csv(out / "must_keep_features.csv", index=False, float_format="%.4f")
    T.to_csv(out / "feature_screening.csv", index=False, float_format="%.4f")
    vc = T.tier.value_counts()
    say(f"[선별] 요약 feature {len(T)}개: 필수 {vc.get('must_keep', 0)} (그중 확인할 점 있음 {int(MK.needs_check.sum())}), "
        f"core {vc.get('core', 0)}, caution {vc.get('caution', 0)}, "
        f"redundant {vc.get('redundant', 0)}, exclude {vc.get('exclude', 0)}", log)
    say("  caution 이유별: " + json.dumps(pd.Series([w.split(' ')[0] if '(' not in w else w.split(' (')[0]
                                                   for s in T[T.tier == 'caution'].tier_reason for w in s.split('; ')]).value_counts().to_dict(),
                                         ensure_ascii=False), log)
    say("  group 별 경기 비중 η² 중앙값: " + T.groupby("group").game_eta2.median().round(2).sort_values(ascending=False).head(10).to_dict().__repr__(), log)
    # 그림: 경기 비중 분포 + 평활 민감도
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].hist(T.game_eta2.dropna(), bins=40, color="#2a78d6"); ax[0].axvline(TIER["game_eta2"], color="#555", ls="--")
    ax[0].set_xlabel("Game share η² (game_id)"); ax[0].set_ylabel("Features"); ax[0].set_title("Share of pitch-to-pitch variance explained by game")
    r = T.dropna(subset=["smooth_sens"])
    ax[1].scatter(r.smooth_sens, r.noise_ratio, s=12, color="#2a78d6", alpha=0.7)
    ax[1].axvline(TIER["smooth_sens"], color="#555", ls="--"); ax[1].axhline(TIER["noise_ratio"], color="#555", ls="--")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("Smoothing sensitivity (median |smoothed − unsmoothed| / between-pitch SD)"); ax[1].set_ylabel("Noise ratio (stance noise / between-pitch SD)")
    ax[1].set_title("Measurement reliability of event-snapshot features")
    for _, q in r.nlargest(6, "smooth_sens").iterrows():
        ax[1].annotate(q.feature, (q.smooth_sens, q.noise_ratio), fontsize=6)
    fig.tight_layout(); fig.savefig(out / "reliability_overview.png", dpi=130); plt.close(fig)
    rho = pd.read_csv(out / "spearman_matrix.csv", index_col=0)
    evidence_figures(S, T, G, XC, rho, out)
    smoothing_example(S, Xs, Xn, names, ev, T, out)
    (out / "validation_log.txt").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    run(load_config(sys.argv[1] if len(sys.argv) > 1 else "config_gerrit_cole.yaml"))
