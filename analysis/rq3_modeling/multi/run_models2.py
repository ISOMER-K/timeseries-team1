"""PLAN_models2 (hash-checked): MiniRocket / LSTM beside locked LR P4 (E1: val -> lock -> test once)
and validation-only sensitivities S1–S5 (E2) for the four new comparisons.

  ts_env/bin/python -I analysis/rq3_modeling/multi/run_models2.py <comp> val|test
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402  (first: plan hash check + darvish_v9 path)
from lightgbm import LGBMClassifier  # noqa: E402,F401  (before torch: OpenMP clash on macOS)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score  # noqa: E402

import run_extra_models as rem  # noqa: E402  (MiniRocket, LSTM, folds, configs)
from common import game_bootstrap, metrics, model, sha256_json, tune_C  # noqa: E402

P2 = D.OUT / "PLAN_models2.md"
assert hashlib.sha256(P2.read_bytes()).hexdigest() == (D.OUT / "PLAN_models2.sha256").read_text().split()[0], \
    "PLAN_models2.md changed after registration"
COMP, STAGE = sys.argv[1], sys.argv[2]
assert COMP in D.NEW and STAGE in ("val", "test")
O = D.OUT / COMP / "models2"
O.mkdir(parents=True, exist_ok=True)
CORE = json.loads((D.OUT / COMP / "core/lock.json").read_text())
PAIRS = [("MR", "LR"), ("LSTM", "LR"), ("MR", "LSTM")]
SENS = ["include_sens_all", "include_sens_causal", "include_sens_plant", "include_sens_rescued", "include_sens_no_height"]


def seq(d):
    """Normalised A8 trajectory (n, 32, 8) from the P3 (M4) matrix, as in darvish_v9 run_final_models."""
    X3 = d.X("P3")
    cols = d.raw["A8"]["M4"][1]
    assert cols[24].startswith("phase00_") and cols[-1].startswith("phase31_") and len(cols) == 24 + 256
    return X3[:, 24:].reshape(len(d.u), 32, 8)


def preds(d, st, fit, ev):
    y, S = d.y, seq(d)
    X4 = d.X("P4")
    p = {"LR": model(CORE["C_norm"]["P4"]).fit(X4[fit], y[fit]).predict_proba(X4[ev])[:, 1]}
    Fm = rem.minirocket(S, fit)
    p["MR"] = model(st["MR"]["C"]).fit(Fm[fit], y[fit]).predict_proba(Fm[ev])[:, 1]
    return p, S


def table(y, g, p):
    tab = [{"comp": COMP, "model": k, **metrics(y, v)} for k, v in p.items()]
    ci, dd = game_bootstrap(y, p, g, PAIRS)
    for r in ci.itertuples():
        t = next(t for t in tab if t["model"] == r.model)
        t["auc_lo"], t["auc_hi"] = r.lo, r.hi
    dd["comp"] = COMP
    return pd.DataFrame(tab), dd


# ------------------------------------------------------------------ E2 sensitivities (val only)
def sensitivities(d):
    y, g, tr, va = d.y, d.g, d.tr, d.va
    rows = []

    def run(name, X, trm, vam, C):
        p = model(C).fit(X[trm], y[trm]).predict_proba(X[vam])[:, 1]
        ci, _ = game_bootstrap(y[vam], {"x": p}, g[vam], [], n_boot=1000)
        rows.append({"comp": COMP, "sensitivity": name, **metrics(y[vam], p), "auc_lo": ci.lo[0], "auc_hi": ci.hi[0], "C": C})
        print(f"{name:55s} AUC={rows[-1]['auc']:.3f} n_val={rows[-1]['n']}", flush=True)

    Cn4, Cr4 = CORE["C_norm"]["P4"], CORE["C_raw"]["P4"]
    run("main: P4 A8 normalised (reference)", d.X("P4"), tr, va, Cn4)
    # S1 C9 bank
    X = d.X("P4", True, "C9")
    run("S1 C9 bank P4 normalised", X, tr, va, tune_C(X[tr], y[tr], g[tr])[0])
    # S2 pool restricted to the two compared pitch types
    sp = D.SPECS[COMP]
    keep = D.POOL[sp["pitcher"]]
    D.POOL[sp["pitcher"]] = [sp["dir"]]
    try:
        m2 = D._pool_means(sp["pitcher"], "A8", set(d.u.game_pk[d.u.split == "train"]))
    finally:
        D.POOL[sp["pitcher"]] = keep
    d2 = dataclasses.replace(d, means={**d.means, "A8": m2}, cache={})
    run("S2 normalisation pool = two compared types only", d2.X("P4"), tr, va, Cn4)
    # S3 PKH->FS vs PKH->BR* (raw A8 P4) on the same pitches
    bdir = sp["dir"] / "contract/matrices_A8_pkh_br"
    ub = pd.read_csv(bdir / "uid_order.csv")
    Xb = np.load(bdir / "X_M5.npy")
    pos = pd.Series(np.arange(len(ub)), index=ub.video_id)
    both = d.u.include_both_windows.astype(bool).to_numpy() & d.u.video_id.isin(pos.index).to_numpy()
    Xbr = np.full((len(d.u), Xb.shape[1]), np.nan)
    Xbr[both] = Xb[pos.loc[d.u.video_id[both]].to_numpy()]
    run("S3a raw A8 PKH->FS P4 on include_both_windows (reference)", d.X("P4", False), tr & both, va & both, Cr4)
    run("S3b raw A8 PKH->BR* full window P4 (same pitches)", Xbr, tr & both, va & both, Cr4)
    # S4 DTW-aligned C9 trajectory (raw)
    M3 = np.load(sp["dir"] / "contract/matrices/X_M3.npy")
    z = np.load(sp["dir"] / "features/fmpt_c9_shape_dtw.npz", allow_pickle=True)
    dp = pd.Series(np.arange(len(z["video_id"])), index=z["video_id"])
    Sd = z["X"].astype(float)[dp.loc[d.u.video_id].to_numpy()].reshape(len(d.u), -1)
    X5, c5 = d.raw["A8"]["M5"]
    X = np.hstack([M3, Sd, X5[:, [c5.index("duration_ms")]]])
    run("S4 C9 DTW-aligned trajectory (raw)", X, tr, va, tune_C(X[tr], y[tr], g[tr])[0])
    # S5 alternative cohorts
    main = d.u[sp["sub"]].astype(bool).to_numpy()
    for c in SENS:
        m = d.u[c].astype(bool).to_numpy()
        if (m == main).all():
            rows.append({"comp": COMP, "sensitivity": f"S5 {c} (identical to main, skipped)"})
            continue
        s = (d.u.split == "train").to_numpy() & m, (d.u.split == "validation").to_numpy() & m
        run(f"S5 cohort {c}", d.X("P4"), *s, Cn4)
    out = pd.DataFrame(rows)
    ref = out.auc.iloc[0]
    out["delta_vs_main"] = out.auc - ref
    out["sensitive_gt_0.05"] = out.delta_vs_main.abs() > 0.05
    out.to_csv(O / "val_sensitivity.csv", index=False)


# ------------------------------------------------------------------ E1 models
def run_val():
    if (O / "test/STARTED").exists():
        sys.exit("test already started; settings frozen.")
    d = D.load(COMP)
    y, g, tr, va = d.y, d.g, d.tr, d.va
    st = {}
    S = seq(d)
    Fm = rem.minirocket(S, tr)
    Cm, sm, _ = tune_C(Fm[tr], y[tr], g[tr])
    st["MR"] = {"C": Cm, "cv_auc": sm}
    p, _ = preds(d, st, tr, va)
    Z = rem.seq_standardise(S, tr)
    itr, ies = rem.folds(y, g, tr)[0]
    P, eps = [], []
    for s_ in rem.LSTM_SEEDS:
        net, ep, _ = rem.lstm_train(Z, y, itr, ies, seed=s_)
        P.append(rem.lstm_predict(net, Z[va]))
        eps.append(ep)
    p["LSTM"] = np.mean(P, 0)
    st["LSTM"] = {"seeds": rem.LSTM_SEEDS, "final_epochs": int(np.median(eps)), "best_epochs": eps,
                  "val_auc_per_seed": [float(roc_auc_score(y[va], q)) for q in P]}
    t, dd = table(y[va], g[va], p)
    t.to_csv(O / "val_models.csv", index=False)
    dd.to_csv(O / "val_deltas.csv", index=False)
    lock = {"locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "plan_sha256": (D.OUT / "PLAN_models2.sha256").read_text().split()[0], "comp": COMP, "settings": st,
            "lr_C_P4": CORE["C_norm"]["P4"], "lstm_cfg": rem.LSTM_CFG, "mr_kernels": rem.MR_KERNELS}
    lock["config_sha256"] = sha256_json({k: v for k, v in lock.items() if k != "locked_at_utc"})
    (O / "lock.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False, default=float))
    print(t[["model", "auc", "auc_lo", "auc_hi", "ba"]].round(3).to_string())
    print("LSTM seeds val", [round(a, 3) for a in st["LSTM"]["val_auc_per_seed"]], "epochs", eps)
    sensitivities(d)


def run_test():
    T = O / "test"
    if (T / "STARTED").exists():
        sys.exit("test already started once; refusing to rerun.")
    lock = json.loads((O / "lock.json").read_text())
    assert sha256_json({k: v for k, v in lock.items() if k not in ("locked_at_utc", "config_sha256")}) == lock["config_sha256"]
    assert lock["lstm_cfg"] == rem.LSTM_CFG and lock["mr_kernels"] == rem.MR_KERNELS
    T.mkdir(exist_ok=True)
    with open(T / "STARTED", "x") as f:
        f.write(lock["config_sha256"] + "\n")
    st = lock["settings"]
    d = D.load(COMP)
    y, g = d.y, d.g
    fit, te = d.tr | d.va, d.te
    p, S = preds(d, st, fit, te)
    Z = rem.seq_standardise(S, fit)
    fi = np.flatnonzero(fit)
    P = [rem.lstm_predict(rem.lstm_train(Z, y, fi, epochs=st["LSTM"]["final_epochs"], seed=s_)[0], Z[te])
         for s_ in st["LSTM"]["seeds"]]
    p["LSTM"] = np.mean(P, 0)
    t, dd = table(y[te], g[te], p)
    t.loc[t.model == "LSTM", "lstm_seed_auc"] = json.dumps([round(float(roc_auc_score(y[te], q)), 4) for q in P])
    t.to_csv(T / "models.csv", index=False)
    dd.to_csv(T / "deltas.csv", index=False)
    cms = []
    for k, v in p.items():
        cm = confusion_matrix(y[te], (v >= 0.5).astype(int), labels=[0, 1])
        cms.append({"model": k, "tn": cm[0, 0], "fp": cm[0, 1], "fn": cm[1, 0], "tp": cm[1, 1]})
    pd.DataFrame(cms).to_csv(T / "confusion.csv", index=False)
    pr = d.u.loc[te, ["video_id", "game_pk", "class_id"]].copy()
    for k, v in p.items():
        pr[f"p_{k}"] = v
    pr.to_csv(T / "predictions.csv", index=False)
    (T / "DONE").write_text(lock["config_sha256"] + "\n")
    print(t[["model", "auc", "auc_lo", "auc_hi", "ba"]].round(3).to_string())
    print(dd.round(3).to_string())


if __name__ == "__main__":
    {"val": run_val, "test": run_test}[STAGE]()
