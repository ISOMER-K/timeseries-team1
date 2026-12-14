"""FMPT T04 Development feature QC (B8, 2026-11-26) — train 경기 · 메인 투구만 · 구종 가림.

Notion 설계 §5: registry 의 QC · 채택/제외 이유 열, "feature 수를 많이 만드는 것과 유효한 신호를 검증하는 것은 다르다".
실행 계획: 수치 QC 는 development audit 후 성능 열람 전에 잠근다.

사전 기준 (결과 보기 전에 고정, 구종 label 은 읽지 않음):
  제외(exclude)  : 결측 > 20%  |  robust SD == 0 또는 고유값 < 3 (사실상 상수)  |  물리적으로 불가능한 값 > 0
                   (각도 deg 가 [0, 180] 밖, 거리 < 0, 시간 <= 0)
  표시(flag)     : 결측 > 5%  |  보간 mask 비율 > 20%  |  |robust z| > 6 인 투구 > 1%  |  다른 feature 와 |r| > 0.98 (중복)
  그 외 keep. 표시는 기록만 하고 모델 입력은 그대로 (분석 담당이 민감도로 판단).

사용법: python preprocessing/fmpt_feature_qc.py <bank_dir> <development_games.csv> <allowlist.csv> <out_dir>
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd

bank, devf, allowf, out = map(Path, sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
S = pd.read_csv(bank / "fmpt_c9_scalar.csv")
F = pd.read_csv(bank / "fmpt_c9_analysis_flags.csv")[["video_id", "include_main"]]
R = pd.read_csv(bank / "fmpt_c9_registry.csv").set_index("feature_id")
A = pd.read_csv(allowf)
dev = set(pd.read_csv(devf).game_pk)
S = S.merge(F, on="video_id")
T = S[S.game_pk.isin(dev) & S.include_main].drop(columns=[c for c in S.columns if c in ("pitch_class", "pitch_type_raw")])
print(f"train 메인 투구 {len(T)} · 경기 {T.game_pk.nunique()} (구종 열 제거 후 계산)")

rows = []
scal = A[(A.role == "model_input") & (A.source == "fmpt_c9_scalar.csv")].feature_id.tolist()
for f in scal:
    x = T[f].astype(float); n = len(x); v = x.dropna()
    med = v.median(); mad = 1.4826 * (v - med).abs().median()
    rz = (v - med) / mad if mad > 0 else pd.Series(0.0, index=v.index)
    unit = R.loc[f, "unit"] if f in R.index else ""
    if unit == "deg": bad = int(((v < 0) | (v > 180)).sum()) if not f.startswith("delta") else 0
    elif "torso" in str(unit): bad = int((v < 0).sum())
    elif unit in ("s", "sec", "seconds"): bad = int((v <= 0).sum())
    else: bad = 0
    if f.startswith("delta"): bad = 0
    mcol = R.loc[f, "mask"] if f in R.index and isinstance(R.loc[f, "mask"], str) and R.loc[f, "mask"] in T else None
    interp = float(T[mcol].astype(float).mean()) if mcol else np.nan
    rows.append(dict(feature_id=f, block=R.loc[f, "block"] if f in R.index else "", unit=unit, n=n,
                     missing_frac=1 - len(v) / n, interp_frac=interp, median=med, robust_sd=mad,
                     p01=v.quantile(.01), p99=v.quantile(.99), n_unique=v.nunique(),
                     extreme_frac=float((rz.abs() > 6).mean()), impossible_n=bad))
Q = pd.DataFrame(rows)

# 중복 (train 메인, pairwise complete)
C = T[scal].astype(float).corr()
red = {f: ", ".join(g for g in scal if g != f and abs(C.loc[f, g]) > 0.98) for f in scal}
Q["redundant_with"] = Q.feature_id.map(red)

# shape (M4): 채널별 valid · interp 비율
Z = np.load(bank / "fmpt_c9_shape.npz", allow_pickle=True)
idx = pd.Series(range(len(Z["video_id"])), index=Z["video_id"])
ti = idx.loc[T.video_id].values
for k, name in enumerate(Z["feature_names"]):
    vld = Z["valid"][ti, :, k]; itp = Z["interp"][ti, :, k]; X = Z["X"][ti, :, k]
    xv = X[vld]; med = np.median(xv); mad = 1.4826 * np.median(np.abs(xv - med))
    Q.loc[len(Q)] = dict(feature_id=f"shape32_{name}", block="shape", unit="", n=len(ti),
                         missing_frac=1 - vld.mean(), interp_frac=itp.mean(), median=med, robust_sd=mad,
                         p01=np.quantile(xv, .01), p99=np.quantile(xv, .99), n_unique=len(np.unique(xv)),
                         extreme_frac=float((np.abs((xv - med) / mad) > 6).mean()) if mad > 0 else 0.0,
                         impossible_n=0, redundant_with="")

def decide(r):
    ex = []
    if r.missing_frac > 0.20: ex.append("missing>20%")
    if r.robust_sd == 0 or r.n_unique < 3: ex.append("constant")
    if r.impossible_n > 0: ex.append(f"impossible {int(r.impossible_n)}")
    if ex: return "exclude", "; ".join(ex)
    fl = []
    if r.missing_frac > 0.05: fl.append("missing>5%")
    if r.interp_frac > 0.20: fl.append("interp>20%")
    if r.extreme_frac > 0.01: fl.append("|robust z|>6 >1%")
    if isinstance(r.redundant_with, str) and r.redundant_with: fl.append("|r|>0.98 with " + r.redundant_with)
    return ("flag" if fl else "keep"), "; ".join(fl)
Q[["qc_decision", "qc_reason"]] = Q.apply(lambda r: pd.Series(decide(r)), axis=1)
Q.to_csv(out / "feature_qc_train.csv", index=False, float_format="%.5g")
meta = dict(scope="train (Development) games, include_main pitches, pitch class not read",
            n_pitches=int(len(T)), n_games=int(T.game_pk.nunique()), bank=str(bank),
            dev_file=str(devf), dev_sha256=hashlib.sha256(devf.read_bytes()).hexdigest(),
            criteria=__doc__.split("사전 기준")[1].split("사용법")[0].strip(),
            counts=Q.qc_decision.value_counts().to_dict())
json.dump(meta, open(out / "feature_qc_train_locked.json", "w"), ensure_ascii=False, indent=1)
print(Q.qc_decision.value_counts().to_string())
print(Q[Q.qc_decision != "keep"][["feature_id", "missing_frac", "interp_frac", "extreme_frac", "qc_decision", "qc_reason"]].to_string(index=False))
