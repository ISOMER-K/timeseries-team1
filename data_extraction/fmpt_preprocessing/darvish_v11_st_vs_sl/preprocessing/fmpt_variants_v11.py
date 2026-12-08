"""FMPT 비교용 변형 feature (2026-11-26 밤, 팀 피드백 반영) — 기존 v7 결과는 건드리지 않고 새 결과 폴더에만 쓴다.

1. A안 feature (A8): 과거 FML RQ1 (Cole) 9개 중 손목 속도(spd_throw_wrist)를 뺀 8개를 FMPT 조건으로 다시 계산
     throw_elbow_angle · lead_knee_angle · throw_shoulder_angle · proj_trunk_tilt_deg · bc_throw_wrist_x · bc_throw_wrist_y ·
     shoulder_dx · throw_wrist_pelvis_dist   (식 = preprocessing/s8_features.compute_ts_features 그대로)
   B안 = 기존 C9. 좌표 (평활화 전 · PKH 골반 원점 · 투구 자기 torso) · 구간 · 선형 32점 · 투구는 B안과 같게.
2. 통구간 (PKH → BR* 직전): FS 로 나누지 않고 PKH 부터 BR* 바로 앞 frame 까지. C9 · A8 둘 다.
   대상 = 정규화된 투구 중 PKH→BR* 가 train 정상 범위 안 (`ok_pkh_br`). FS 품질 규칙은 쓰지 않음.
   제외 = 과거 FML test 노출 · 구종 불일치 · keypoint 없음 · 끝점 NaN · coverage (같은 규칙: 연속 결측 ≤ 2 frame, 유효 phase ≥ 80%).
   BR* 이후 frame 은 쓰지 않음 (끝 = br_idx − 1). FS→BR 구간이 들어가므로 "FS 시점 예측" 해석은 불가 (Notion 원 계획은 FS→BR 제외).

각 (feature 구성 × 구간) 마다 B안과 같은 형식:
  scalar (@start · @end · delta · 32점 위 mean/SD/min/max · 실제 시간 ms), shape (N,32,F) + valid/interp, framewise (ragged) + time map,
  모델 행렬 M1 (@end) · M2 · M3 · M4 (phase-major) · M5 (+duration_ms) · U (M3 + 32점 요약) + uid_order + manifest.
점검: 끝점 = 32점 양 끝, delta = end − start, 누수 (끝 frame 다음부터 지우고 다시 계산해도 동일), 같은 UID, 결측 비율,
      경기 간 분산 비율 (train 메인, 구종 가림 — 화면상 위치 · 회전 feature 의 카메라 영향 점검).

사용법: python preprocessing/fmpt_variants.py <config.yaml> <v7_delivery> <out_delivery(v8)> <development_games.csv>
"""
"""[v11 복사본 2026-12-07] 위 v10/v9 와 같은 로직. 다른 점: 환경변수 FMPT_CLASSES="class0,class1" (기본 "FF,SL") 로 class 이름을 받음
  (Cueto FF vs SI · SL vs SI 용). 기본값이면 원본과 결과가 같다.
"""
import os as _os
_CL = _os.environ.get("FMPT_CLASSES", "FF,SL").split(","); C0, C1 = _CL[0], _CL[1]   # v11: class0 = 0, class1 = 1

import sys, json, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from config import load_config
import ts_common as tc
from skeletons import RJ
from s8_features import compute_ts_features, TS_IDX, ANGLES, HIPJ, SHJ
from fmpt_feature_bank import linear_phase, C9, C9_JOINTS

cfgp, V7, OUT, devf = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
cfg = load_config(str(cfgp)); P = tc.run_paths(cfg)
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
A8 = ["throw_elbow_angle", "lead_knee_angle", "throw_shoulder_angle", "proj_trunk_tilt_deg",
      "bc_throw_wrist_x", "bc_throw_wrist_y", "shoulder_dx", "throw_wrist_pelvis_dist"]
A8_JOINTS = {**{n: list(ANGLES[n]) for n in A8 if n in ANGLES}, "proj_trunk_tilt_deg": SHJ + HIPJ,
             "bc_throw_wrist_x": ["throw_wrist"] + HIPJ, "bc_throw_wrist_y": ["throw_wrist"] + HIPJ,
             "shoulder_dx": SHJ, "throw_wrist_pelvis_dist": ["throw_wrist"] + HIPJ}
SETS = {"C9": (C9, C9_JOINTS), "A8": (A8, A8_JOINTS)}
N = 32; GAP_MAX, VALID_MIN = 2, 0.80

PT = pd.read_csv(V7 / "pitch_table.csv")
ev = pd.read_csv(P["s4_events"]).set_index("video_id")
pose = tc.load_pose(P["pose"])
dev = set(pd.read_csv(devf).game_pk)


def series(vid, names, joints):
    p = pose[vid]; t = p["timestamps_sec"].astype(np.float64)
    with np.load(P["clean_dir"] / f"{vid}.npz") as c:
        A = tc.normalize_px(c["xy_unsmoothed"], p)
    TS = compute_ts_features(A, t)
    X = TS[:, [TS_IDX[n] for n in names]].astype(np.float64)
    I = np.stack([p["interpolated"].astype(bool)[:, [RJ[j] for j in joints[n]]].any(axis=1) for n in names], axis=1)
    return X, I, t, A


def one(X, I, t, a, b, names):
    Y, Vv, Q = linear_phase(X, I, t, a, b, N)
    row = {}
    for f, n in enumerate(names):
        row[f"{n}@start"] = X[a, f]; row[f"{n}@end"] = X[b, f]; row[f"delta_{n}"] = X[b, f] - X[a, f]
        y = Y[:, f]
        row[f"p32_mean_{n}"] = np.nanmean(y) if np.isfinite(y).any() else np.nan
        row[f"p32_sd_{n}"] = np.nanstd(y, ddof=1) if np.isfinite(y).sum() > 1 else np.nan
        row[f"p32_min_{n}"] = np.nanmin(y) if np.isfinite(y).any() else np.nan
        row[f"p32_max_{n}"] = np.nanmax(y) if np.isfinite(y).any() else np.nan
    row["duration_ms"] = float((t[b] - t[a]) * 1000)
    bad = I[a:b + 1] | ~np.isfinite(X[a:b + 1])
    gaps = []
    for f in range(len(names)):
        run = mx = 0
        for z in bad[:, f]:
            run = run + 1 if z else 0; mx = max(mx, run)
        gaps.append(mx)
    row["max_gap_frames"] = int(max(gaps)); row["min_valid_phase"] = float(Vv.mean(axis=0).min())
    return row, Y, Vv, Q


def build(window, setname):
    names, joints = SETS[setname]
    rows, Ys, Vs, Qs, fw = [], [], [], [], dict(vid=[], off=[0], X=[], I=[], t=[], u=[], fi=[])
    leak_bad = 0
    for _, r in PT.iterrows():
        v = r.video_id
        if v not in pose or v not in ev.index: continue
        e = ev.loc[v]
        if window == "pkh_fs":
            if not r.bank_included: continue
            a, b = int(e.pkh_idx), int(e.fs_idx)
        else:
            if not (bool(e.ok_pkh_br) and pd.notna(e.pkh_idx) and pd.notna(e.br_idx)): continue
            a, b = int(e.pkh_idx), int(e.br_idx) - 1
            if b <= a: continue
        X, I, t, A = series(v, names, joints)
        row, Y, Vv, Q = one(X, I, t, a, b, names)
        # 누수 점검: 끝 frame 이후를 지우고 다시 계산
        A2 = A[: b + 1]; X2 = compute_ts_features(A2, t[: b + 1])[:, [TS_IDX[n] for n in names]].astype(np.float64)
        r2, Y2, _, _ = one(X2, I[: b + 1], t[: b + 1], a, b, names)
        same = np.allclose(Y, Y2, equal_nan=True) and all((np.isnan(row[k]) and np.isnan(r2[k])) or row[k] == r2[k]
                                                            for k in row if isinstance(row[k], float))
        leak_bad += (not same)
        row.update(video_id=v, start_idx=a, end_idx=b, leak_same=bool(same))
        rows.append(row); Ys.append(Y); Vs.append(Vv); Qs.append(Q)
        fw["vid"].append(v); fw["X"].append(X[a:b + 1]); fw["I"].append(I[a:b + 1]); fw["t"].append(t[a:b + 1] - t[a])
        fw["u"].append((t[a:b + 1] - t[a]) / (t[b] - t[a])); fw["fi"].append(pose[v]["frame_indices"][a:b + 1]); fw["off"].append(fw["off"][-1] + b - a + 1)
    S = pd.DataFrame(rows)
    return names, S, np.array(Ys), np.array(Vs), np.array(Qs), fw, leak_bad


def stage_brwin(S):
    m = PT.set_index("video_id")
    st = []
    for _, r in S.iterrows():
        fs = m.loc[r.video_id, "final_stage"]
        if fs in ("prior_test_exposed", "label_conflict"): st.append(fs)
        elif not (np.isfinite([r[c] for c in S.columns if c.endswith("@start") or c.endswith("@end")]).all()): st.append("keypose_nan")
        elif r.max_gap_frames > GAP_MAX or r.min_valid_phase < VALID_MIN: st.append("coverage_fail")
        else: st.append("main")
    return st


def matrices(names, S, Y, uid, outdir):
    F = len(names)
    st = S.set_index("video_id").loc[uid.video_id]
    yi = {v: i for i, v in enumerate(S.video_id)}
    Ysel = Y[[yi[v] for v in uid.video_id]]
    c = {"M1": [f"{n}@end" for n in names], "M2": [f"{n}@start" for n in names] + [f"{n}@end" for n in names]}
    c["M3"] = c["M2"] + [f"delta_{n}" for n in names]
    X3 = st[c["M3"]].to_numpy(float)
    X4 = np.c_[X3, Ysel.reshape(len(uid), -1)]; c["M4"] = c["M3"] + [f"phase{p:02d}_{n}" for p in range(N) for n in names]
    X5 = np.c_[X4, st["duration_ms"].to_numpy(float)[:, None]]; c["M5"] = c["M4"] + ["duration_ms"]
    su = [f"p32_{s}_{n}" for s in ["mean", "sd", "min", "max"] for n in names]
    XU = np.c_[X3, st[su].to_numpy(float)]; c["U"] = c["M3"] + su
    mats = {"M1": st[c["M1"]].to_numpy(float), "M2": st[c["M2"]].to_numpy(float), "M3": X3, "M4": X4, "M5": X5, "U": XU}
    outdir.mkdir(parents=True, exist_ok=True)
    for k, X in mats.items(): np.save(outdir / f"X_{k}.npy", X)
    uid.to_csv(outdir / "uid_order.csv", index=False)
    json.dump(dict(dims={k: int(v.shape[1]) for k, v in mats.items()}, columns=c, n_rows=int(len(uid)),
                   notes=["same layout as contract/matrices (B안 C9, PKH→FS): M4 phase-major, U = M3 + 32-phase summaries",
                          "@start = PKH, @end = FS (pkh_fs) or BR*−1 frame (pkh_br)"],
                   sha256={f"X_{k}.npy": sha(outdir / f"X_{k}.npy") for k in mats}),
              open(outdir / "representation_manifest.json", "w"), ensure_ascii=False, indent=1)
    checks = dict(delta_ok=bool(np.allclose(mats["M3"][:, 2 * F:3 * F], mats["M3"][:, F:2 * F] - mats["M3"][:, :F], equal_nan=True)),
                  endpoints_ok=bool(np.allclose(Ysel[:, 0, :], mats["M2"][:, :F], equal_nan=True) and np.allclose(Ysel[:, -1, :], mats["M1"], equal_nan=True)),
                  nested_ok=bool(np.array_equal(X4[:, :3 * F], X3, equal_nan=True) and np.array_equal(X5[:, :-1], X4, equal_nan=True)))
    return mats, checks


OUT.mkdir(parents=True, exist_ok=True); FD = OUT / "features/variants"; FD.mkdir(parents=True, exist_ok=True)
summary = {}; lines = ["FMPT 비교용 변형 feature 요약 (2026-11-26 밤) — 구종 label 은 점검에 쓰지 않음, 성능 없음", ""]
main_uid = pd.read_csv(V7 / "contract/matrices/uid_order.csv")
for window, setname in [("pkh_fs", "A8"), ("pkh_br", "C9"), ("pkh_br", "A8")]:
    tag = f"{setname}_{window}"
    names, S, Y, Vv, Q, fw, leak_bad = build(window, setname)
    if window == "pkh_br":
        S["stage"] = stage_brwin(S)
        uid = PT[PT.video_id.isin(S.video_id)][["video_id", "pitch_uid", "game_pk", "split", "pitch_class", "include_main"]].copy()
        uid = uid.merge(S[["video_id", "stage"]], on="video_id"); uid["include_brwin"] = uid.stage.eq("main")
        uid = uid.rename(columns={"include_main": "include_main_pkh_fs"})
    else:
        uid = main_uid.copy()                      # B안과 같은 행 · 같은 순서 (bank 전체, include_* 열 그대로)
        S = S[S.video_id.isin(uid.video_id)]
    uid["class_id"] = uid.pitch_class.map({C0: 0, C1: 1})
    S.to_csv(FD / f"{tag}_scalar.csv", index=False, float_format="%.6g")
    np.savez_compressed(FD / f"{tag}_shape.npz", video_id=S.video_id.values, feature_names=np.array(names), X=Y.astype(np.float32), valid=Vv, interp=Q)
    np.savez_compressed(FD / f"{tag}_framewise.npz", video_id=np.array(fw["vid"]), offset=np.array(fw["off"]), feature_names=np.array(names),
                        X=np.concatenate(fw["X"]).astype(np.float32), interp=np.concatenate(fw["I"]), t_rel_sec=np.concatenate(fw["t"]),
                        phase_u=np.concatenate(fw["u"]), frame_index_src=np.concatenate(fw["fi"]))
    mats, checks = matrices(names, S, Y, uid, OUT / f"contract/matrices_{tag}")
    selcol = "include_brwin" if window == "pkh_br" else "include_main"
    msel = uid[selcol].astype(bool).to_numpy()
    tr = msel & uid.game_pk.isin(dev).to_numpy()
    # 경기 간 분산 비율 (train 메인, 구종 열 안 씀)
    St = S.set_index("video_id").loc[uid.video_id[tr]]
    bf = {}
    for n in names:
        for pos in ["@start", "@end"]:
            x = St[f"{n}{pos}"].to_numpy(float); g = uid.game_pk[tr].to_numpy(); ok = np.isfinite(x)
            d = pd.DataFrame(dict(x=x[ok], g=g[ok])); within = (d.x - d.groupby("g").x.transform("mean")).var(); tot = d.x.var()
            bf[f"{n}{pos}"] = round(float(1 - within / tot), 3) if tot > 0 else None
    info = dict(n_rows=int(len(uid)), n_selected=int(msel.sum()), selected_by_split=uid[msel].groupby("split").size().to_dict(),
                selected_by_class=uid[msel].groupby("pitch_class").size().to_dict(), games_selected=int(uid[msel].game_pk.nunique()),
                leakage_not_identical=int(leak_bad), matrix_checks=checks,
                nan_frac_M5_selected=round(float(np.isnan(mats["M5"][msel]).mean()), 5),
                between_game_var_frac_train=bf)
    if window == "pkh_br":
        info["stage_counts"] = uid.stage.value_counts().to_dict()
        info["overlap_with_pkh_fs_main"] = int((uid.include_brwin & uid.include_main_pkh_fs).sum())
        info["brwin_only"] = int((uid.include_brwin & ~uid.include_main_pkh_fs).sum())
        info["duration_ms_median_selected"] = float(S.set_index("video_id").loc[uid.video_id[msel], "duration_ms"].median())
    summary[tag] = info
    lines += [f"[{tag}] feature {len(names)}: {', '.join(names)}", "  " + json.dumps({k: v for k, v in info.items() if k != 'between_game_var_frac_train'}, ensure_ascii=False),
              "  경기 간 분산 비율 (train): " + json.dumps(bf, ensure_ascii=False), ""]
    print(tag, json.dumps({k: v for k, v in info.items() if k != 'between_game_var_frac_train'}, ensure_ascii=False))

# B안 (C9, PKH→FS) 경기 간 분산 비율 — 같은 방식으로 비교 기준
Sb = pd.read_csv(V7 / "features/fmpt_c9_scalar.csv").set_index("video_id")
tr = main_uid.include_main.astype(bool) & main_uid.game_pk.isin(dev)
bfb = {}
for n in C9:
    for pos, col in [("@start", f"{n}@pkh"), ("@end", f"{n}@fs")]:
        d = pd.DataFrame(dict(x=Sb.loc[main_uid.video_id[tr], col].to_numpy(float), g=main_uid.game_pk[tr].to_numpy())).dropna()
        bfb[f"{n}{pos}"] = round(float(1 - (d.x - d.groupby("g").x.transform("mean")).var() / d.x.var()), 3)
summary["C9_pkh_fs_reference"] = dict(between_game_var_frac_train=bfb)
lines += ["[C9_pkh_fs 기준 (B안, v7 메인)] 경기 간 분산 비율 (train): " + json.dumps(bfb, ensure_ascii=False)]
(OUT / "qc").mkdir(exist_ok=True)
json.dump(summary, open(OUT / "qc/variants_summary.json", "w"), ensure_ascii=False, indent=1)
open(OUT / "qc/variants_summary.txt", "w").write("\n".join(lines) + "\n")
