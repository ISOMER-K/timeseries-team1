"""FMPT 03 · alignment · timing 처리 점검 (2026-11-26) — 정렬 후보 비교. 구종 label 은 읽지 않는다 · 모델 성능 없음.

Notion [03 · Feature·alignment·timing 처리 점검]: 공통 label-independent training reference, event normalization / DTW,
측정 안정성과 미래 의존성 비교, 같은 sample 의 sensitivity 비교 · 선택 근거. Notion §3: 하나만 자동 채택하지 않는다,
DTW path 의 반복 · 건너뜀 · 절단 · event 대응과 timing 보존 점검, reference 는 training game 에서 label 없이.

후보 (모두 PKH → FS 구간, 평활화 전 좌표 C9, 입력 = features/fmpt_c9_framewise.npz)
  A  event normalization (linear)  : PKH=0, FS=1 사이 원래 timestamp 를 선형으로 32점 — 현재 bank (fmpt_c9_shape.npz)
  B  DTW → 공통 reference          : 끝점 고정(PKH↔0, FS↔1) 다변량 DTW, Sakoe–Chiba band. reference = train 메인 투구 A 궤적의 평균
                                     (구종 섞어서, label 안 읽음). 거리 = train 채널별 robust SD 로 나눈 값의 유클리드.
  C  실제 시간축 (정규화 없음)       : PKH 기준 0 ~ 0.9 s 를 1/30 s 간격 31점, FS 이후는 비움(mask). 길이 차이가 그대로 남음.

사전 고정 값 (결과 보기 전): N_REF = 32, BAND = 0.25 (정규화 index 차이), C 축 0–0.9 s, split-half seed 20261126,
  reference · scale 은 train(Development) 경기의 include_main 투구만. 나머지 투구에는 적용만.

출력
  features/fmpt_c9_shape_dtw.npz        B 결과 X (N,32,9) · valid · warp_phase (N,32: 각 reference 점에 대응한 원래 phase u 평균) · video_id
  features/fmpt_c9_shape_abs_time.npz   C 결과 X (N,31,9) · valid · t_grid
  features/alignment_reference_train.npz reference (32,9) · scale (9,) · 파라미터 · train 목록 sha256
  qc/alignment_path_diagnostics.csv     투구별 DTW path 점검 (반복 · 정체 · band 경계 · phase 편차 · 정렬 전후 거리)
  qc/alignment_compare_summary.txt      후보 비교 (안정성 · 같은 sample sensitivity · 미래 의존성 · timing 보존)
  qc/alignment_compare_locked.json      파라미터 · 입력 해시 (다시 만들지 말 것; 새 버전은 새 폴더)

사용법: python preprocessing/fmpt_alignment_compare.py <delivery_dir> <development_games.csv>
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd

D, devf = Path(sys.argv[1]), Path(sys.argv[2])
N_REF, BAND, SEED = 32, 0.25, 20261126
T_GRID = np.arange(0, 0.9 + 1e-9, 1 / 30)
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
lock = D / "qc/alignment_compare_locked.json"
if lock.exists():
    sys.exit(f"이미 고정된 결과가 있음: {lock} — 새 버전은 새 결과 폴더에서")

FW = np.load(D / "features/fmpt_c9_framewise.npz", allow_pickle=True)
SH = np.load(D / "features/fmpt_c9_shape.npz", allow_pickle=True)
PT = pd.read_csv(D / "pitch_table.csv", usecols=["video_id", "game_pk", "split", "include_main"])   # 구종 열 읽지 않음
dev = set(pd.read_csv(devf).game_pk)
vids = list(FW["video_id"]); off = FW["offset"]; X = FW["X"].astype(np.float64); U = FW["phase_u"]; TR = FW["t_rel_sec"]
names = list(FW["feature_names"]); F = len(names)
shape_i = {v: i for i, v in enumerate(SH["video_id"])}
A_all = SH["X"].astype(np.float64)[[shape_i[v] for v in vids]]           # (N,32,9) 후보 A
info = PT.set_index("video_id").loc[vids]
train = (info.game_pk.isin(dev) & info.include_main).values
print(f"투구 {len(vids)} · reference 용 train 메인 {train.sum()} (경기 {info[train].game_pk.nunique()})")

# ---------------------------------------------------------------- reference · scale (train 메인만, label 없음)
ref = np.nanmean(A_all[train], axis=0)                                     # (32,9)
med = np.nanmedian(A_all[train].reshape(-1, F), axis=0)
scale = 1.4826 * np.nanmedian(np.abs(A_all[train].reshape(-1, F) - med), axis=0)
scale[scale <= 0] = 1.0


def fill(x):
    """거리 계산용: 채널별 NaN 을 시간 선형 보간 (값 자체는 mask 로 따로 관리)"""
    y = x.copy(); idx = np.arange(len(y))
    for f in range(y.shape[1]):
        ok = np.isfinite(y[:, f])
        if ok.sum() == 0: y[:, f] = 0.0
        elif (~ok).any(): y[~ok, f] = np.interp(idx[~ok], idx[ok], y[ok, f])
    return y


def dtw(q, r, band):
    """끝점 고정 DTW. q (n,F) query, r (m,F) reference (이미 scale 로 나눈 값). 반환 path [(i,j)]"""
    n, m = len(q), len(r)
    cost = np.sqrt(((q[:, None, :] - r[None, :, :]) ** 2).sum(-1))
    ii = np.arange(n)[:, None] / max(n - 1, 1); jj = np.arange(m)[None, :] / max(m - 1, 1)
    cost = np.where(np.abs(ii - jj) <= band, cost, np.inf)
    C = np.full((n + 1, m + 1), np.inf); C[0, 0] = 0
    for i in range(1, n + 1):
        ci = cost[i - 1]
        for j in range(1, m + 1):
            c = ci[j - 1]
            if c == np.inf: continue
            C[i, j] = c + min(C[i - 1, j - 1], C[i - 1, j], C[i, j - 1])
    i, j, path = n, m, [(n - 1, m - 1)]
    while (i, j) != (1, 1):
        k = np.argmin([C[i - 1, j - 1], C[i - 1, j], C[i, j - 1]])
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
        path.append((i - 1, j - 1))
    return path[::-1], C[n, m]


B = np.full((len(vids), N_REF, F), np.nan); BV = np.zeros((len(vids), N_REF, F), bool); WP = np.full((len(vids), N_REF), np.nan)
Cc = np.full((len(vids), len(T_GRID), F), np.nan)
diag = []
rs = ref / scale
for k, v in enumerate(vids):
    s, e = off[k], off[k + 1]
    x = X[s:e]; u = U[s:e]; tr = TR[s:e]
    q = fill(x) / scale
    path, total = dtw(q, rs, BAND)
    P_ = np.array(path)
    for j in range(N_REF):
        qi = P_[P_[:, 1] == j, 0]
        vals = x[qi]
        B[k, j] = np.nanmean(vals, axis=0) if np.isfinite(vals).any() else np.nan
        BV[k, j] = np.isfinite(vals).any(axis=0)
        WP[k, j] = u[qi].mean()
    # C: 실제 시간축
    for f in range(F):
        ok = np.isfinite(x[:, f])
        if ok.sum() >= 2:
            g = np.interp(T_GRID, tr[ok], x[ok, f], left=np.nan, right=np.nan)
            g[T_GRID > tr[-1] + 1e-9] = np.nan
            Cc[k, :, f] = g
    n = len(x)
    qcount = np.bincount(P_[:, 0], minlength=n); rcount = np.bincount(P_[:, 1], minlength=N_REF)
    steps = np.diff(P_, axis=0); horiz = ((steps[:, 0] == 0)).mean(); vert = ((steps[:, 1] == 0)).mean()
    lin_u = np.linspace(0, 1, N_REF)
    ii = P_[:, 0] / max(n - 1, 1); jj = P_[:, 1] / max(N_REF - 1, 1)
    d_lin = np.sqrt(np.nanmean(((fill(A_all[k]) - ref) / scale) ** 2))
    d_dtw = np.sqrt(np.nanmean(((fill(np.where(BV[k], B[k], np.nan)) - ref) / scale) ** 2))
    diag.append(dict(video_id=v, n_frames=n, path_len=len(P_), dtw_cost_per_step=total / len(P_),
                     frac_query_stall=horiz, frac_ref_stall=vert,
                     max_ref_points_per_frame=int(qcount.max()), max_frames_per_ref_point=int(rcount.max()),
                     frac_path_at_band_edge=float((np.abs(ii - jj) > BAND - 0.5 / max(n - 1, 1)).mean()),
                     mean_abs_phase_shift=float(np.nanmean(np.abs(WP[k] - lin_u))),
                     max_abs_phase_shift=float(np.nanmax(np.abs(WP[k] - lin_u))),
                     rms_to_ref_linear=d_lin, rms_to_ref_dtw=d_dtw,
                     abs_time_valid_points=int(np.isfinite(Cc[k, :, 0]).sum())))
DG = pd.DataFrame(diag).merge(info[["game_pk", "split", "include_main"]].reset_index(), on="video_id")
DG["train_ref_set"] = train

# ---------------------------------------------------------------- 비교 (label 없음)
rng = np.random.default_rng(SEED)
tg = np.array(sorted(info[train].game_pk.unique())); rng.shuffle(tg); half = set(tg[: len(tg) // 2])
h1 = train & info.game_pk.isin(half).values; h2 = train & ~info.game_pk.isin(half).values


def split_half(Z):
    m1, m2 = np.nanmean(Z[h1], axis=0), np.nanmean(Z[h2], axis=0)
    return float(np.sqrt(np.nanmean(((m1 - m2) / scale) ** 2)))


def between_var(Z):
    """train 투구 간 분산 (scale 단위, 채널 · 점 평균) — 정렬이 지운 변이의 크기"""
    return float(np.nanmean(np.nanvar(Z[train] / scale, axis=0)))


Bm = np.where(BV, B, np.nan)
sens = []
for f, nm in enumerate(names):
    a = A_all[train][:, :, f].ravel(); b = Bm[train][:, :, f].ravel(); ok = np.isfinite(a) & np.isfinite(b)
    sens.append((nm, round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 3), round(float(np.nanmean(np.abs(a[ok] - b[ok])) / scale[f]), 3)))
lines = [
    "FMPT 03 · 정렬 후보 비교 (구종 label 읽지 않음, 성능 없음)",
    f"reference/scale: train(Development) 메인 {train.sum()} 투구 · {info[train].game_pk.nunique()} 경기, 구종 섞음",
    f"사전 고정: N_REF={N_REF}, BAND={BAND}, C 축 0–0.9 s (1/30 s), split-half seed {SEED}",
    "",
    "[1] 측정 안정성 — train 경기를 무작위로 반씩 나눈 두 평균 궤적의 차이 (scale 단위 RMS, 작을수록 안정)",
    f"    A linear {split_half(A_all):.4f} | B DTW {split_half(Bm):.4f} | C 실제 시간 {split_half(Cc):.4f}",
    "[2] train 투구 간 분산 (scale²) — 정렬이 투구 간 차이를 얼마나 지우는가 (DTW 는 구조적으로 작아짐 = 신호도 지울 수 있음)",
    f"    A {between_var(A_all):.4f} | B {between_var(Bm):.4f} | C {between_var(Cc):.4f}",
    "[3] reference 까지 거리 (train, 중앙값): linear " + f"{DG[train].rms_to_ref_linear.median():.3f} → DTW {DG[train].rms_to_ref_dtw.median():.3f}",
    "[4] DTW path 점검 (전체 bank, 중앙값 / 95% / 최대)",
]
for c in ["n_frames", "frac_query_stall", "frac_ref_stall", "max_ref_points_per_frame", "max_frames_per_ref_point",
          "frac_path_at_band_edge", "mean_abs_phase_shift", "max_abs_phase_shift"]:
    lines.append(f"    {c:28s} {DG[c].median():.3f} / {DG[c].quantile(.95):.3f} / {DG[c].max():.3f}")
lines += [
    f"    band 경계에 닿은 path 가 있는 투구: {(DG.frac_path_at_band_edge > 0).mean() * 100:.1f}% (절단 의심 신호)",
    "[5] 같은 sample sensitivity (train 메인, A vs B 같은 점 값): 채널, 상관, 평균 |차이|/scale",
] + [f"    {a:26s} r={b}  |Δ|={c}" for a, b, c in sens] + [
    "[6] 미래 의존성 · timing 보존",
    "    A: FS 위치(retrospective event)로 끝점을 정함. 각 점은 그 시각 주변 두 frame 만 씀. 실제 시간은 M5 (PKH→FS 초) 로 따로 보존.",
    "    B: A 와 같은 끝점 + 각 점의 대응이 PKH→FS 전체 frame 에 의존 (구간 안에서 비인과적). reference 는 train 경기 평균 →",
    "       train 구성에 의존. 실제 시간은 warp_phase 로만 남고 aligned index 는 초가 아님 (Notion §3).",
    "    C: 각 점이 그 시각까지의 frame 만 씀 (구간 안 인과적), FS 이후는 비움. 하지만 끝점이 투구마다 달라 같은 index 가",
    "       같은 동작 단계가 아님 (빠른 투구는 뒤쪽이 비어 있음). timing 정보가 궤적 모양과 섞임.",
    "    세 후보 모두 FS 이후 frame 은 쓰지 않음 (framewise 가 PKH..FS 만 담고 있음).",
    "",
    "[선택 근거 — 전처리 쪽 권고, 확정은 분석 담당]",
    "  주 = A (linear): reference · train 구성에 의존하지 않고, 이벤트 대응이 명확하고, timing 을 M5 로 따로 둘 수 있어",
    "  M4(모양) vs M5(실제 시간) 비교가 깔끔함. B · C 는 같은 투구 · 같은 split 으로 만든 민감도 후보로 제공 (하나만 자동 채택하지 않음).",
]
(D / "qc").mkdir(exist_ok=True)
DG.to_csv(D / "qc/alignment_path_diagnostics.csv", index=False, float_format="%.4g")
open(D / "qc/alignment_compare_summary.txt", "w").write("\n".join(lines) + "\n")
np.savez_compressed(D / "features/fmpt_c9_shape_dtw.npz", video_id=np.array(vids), feature_names=np.array(names),
                    X=B.astype(np.float32), valid=BV, warp_phase=WP.astype(np.float32), ref_grid=np.linspace(0, 1, N_REF),
                    note=np.array("DTW to train-only label-free mean reference (alignment_reference_train.npz); index is NOT seconds"))
np.savez_compressed(D / "features/fmpt_c9_shape_abs_time.npz", video_id=np.array(vids), feature_names=np.array(names),
                    X=Cc.astype(np.float32), valid=np.isfinite(Cc), t_grid=T_GRID,
                    note=np.array("actual time since PKH; NaN after FS (pitch-specific end)"))
np.savez_compressed(D / "features/alignment_reference_train.npz", reference=ref, scale=scale, feature_names=np.array(names),
                    n_train_pitches=train.sum(), dev_sha256=np.array(sha(devf)))
json.dump(dict(N_REF=N_REF, BAND=BAND, T_GRID=[0, 0.9, 1 / 30], seed=SEED, scope="train(Development) include_main, label not read",
               n_train_pitches=int(train.sum()), dev_file=str(devf), dev_sha256=sha(devf),
               framewise_sha256=sha(D / "features/fmpt_c9_framewise.npz"), shape_sha256=sha(D / "features/fmpt_c9_shape.npz")),
          open(lock, "w"), ensure_ascii=False, indent=1)
print("\n".join(lines))
