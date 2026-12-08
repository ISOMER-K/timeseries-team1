"""Final configuration: extra models + phase curve on game-normalised inputs.

Plan: reports/darvish_v9/final/PLAN_final.md (fixed before running).
FF–ST uses split v2; FF–SL uses the new split (ff_sl_resplit/game_assignment.csv), applied by
overriding common.uid_table BEFORE the other modules are imported. Run each comparison in its own process.

  ts_env/bin/python -I analysis/rq3_modeling/darvish_v9/run_final_models.py ff_st val
  ts_env/bin/python -I analysis/rq3_modeling/darvish_v9/run_final_models.py ff_st test
  (same for ff_sl)
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import pandas as pd  # noqa: E402

COMP, STAGE = sys.argv[1], sys.argv[2]
assert COMP in ("ff_st", "ff_sl") and STAGE in ("val", "test")
F = common.OUT / "final"
assert hashlib.sha256((F / "PLAN_final.md").read_bytes()).hexdigest() == (F / "PLAN_final.sha256").read_text().split()[0]
if COMP == "ff_sl":
    NEWMAP = pd.read_csv(common.OUT / "ff_sl_resplit/game_assignment.csv").set_index("game_pk").split_new.to_dict()
    _orig = common.uid_table

    def uid_new(comp, bank="C9"):
        u = _orig(comp, bank)
        u["split"] = [NEWMAP.get(g, s) for g, s in zip(u.game_pk, u.split)]
        return u
    common.uid_table = uid_new

import numpy as np  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score  # noqa: E402

import run_extra_models as rem  # noqa: E402  (lightgbm before torch)
import run_game_norm as rgn  # noqa: E402
from common import COMPS, game_bootstrap, metrics, model, sha256_json, tune_C  # noqa: E402

assert rgn.uid_table is common.uid_table and rem.uid_table is common.uid_table
SUB = COMPS[COMP][1]
D = F / COMP
NAMES = {"LR": "로지스틱 회귀 (P4)", "M7": "M7 순서 제거", "LGBM": "LightGBM", "MR": "MiniRocket + LR",
         "LSTM": "LSTM (seed 5개 평균)"}
PAIRS = [("LGBM", "LR"), ("MR", "LR"), ("LSTM", "LR"), ("LR_P3", "M7")]
if COMP == "ff_st":
    LR_C = json.loads((common.OUT / "game_norm/lock_norm.json").read_text())["settings"]["ff_st"]["C"]
    PHASE_C = json.loads((common.OUT / "lock.json").read_text())["phase_curve_C"]["ff_st"]
else:
    lk = json.loads((common.OUT / "ff_sl_resplit/lock_resplit.json").read_text())
    LR_C, PHASE_C = lk["C_normalised"], lk["phase_curve_C"]


def data():
    u = common.uid_table(COMP, "A8")
    m = u[SUB].astype(bool).to_numpy()
    rgn.BANK = "A8"
    means = rgn.game_means("all")
    X2 = rgn.norm_matrix(COMP, "P2", means)
    X3 = rgn.norm_matrix(COMP, "P3", means)
    X4 = rgn.norm_matrix(COMP, "P4", means)
    cols3 = rgn.raw(COMP)["M4"][1]
    assert cols3[24].startswith("phase00_") and cols3[-1].startswith("phase31_") and len(cols3) == 24 + 256
    S = X3[:, 24:].reshape(len(u), 32, 8)  # phase-major, 8 A8 features
    with np.errstate(all="ignore"):
        summ = [np.nanmean(S, 1), np.nanstd(S, 1), np.nanmin(S, 1), np.nanmax(S, 1),
                *[np.nanpercentile(S, q, axis=1) for q in (25, 50, 75)]]
    return dict(u=u, y=u.class_id.to_numpy(), g=u.game_pk.to_numpy(), X3=X3, X4=X4, S=S,
                X7=np.hstack([X2, *summ]),
                tr=m & (u.split == "train").to_numpy(), va=m & (u.split == "validation").to_numpy(),
                te=m & (u.split == "test").to_numpy())


def predict_all(d, st, fit, ev):
    y = d["y"]
    p = {"LR": model(LR_C["P4"]).fit(d["X4"][fit], y[fit]).predict_proba(d["X4"][ev])[:, 1],
         "LR_P3": model(LR_C["P3"]).fit(d["X3"][fit], y[fit]).predict_proba(d["X3"][ev])[:, 1],
         "M7": model(st["M7"]["C"]).fit(d["X7"][fit], y[fit]).predict_proba(d["X7"][ev])[:, 1],
         "LGBM": rem.LGBMClassifier(**rem.LGBM_FIXED, **st["LGBM"]["params"]).fit(d["X4"][fit], y[fit]).predict_proba(d["X4"][ev])[:, 1]}
    Fm = rem.minirocket(d["S"], fit)
    p["MR"] = model(st["MR"]["C"]).fit(Fm[fit], y[fit]).predict_proba(Fm[ev])[:, 1]
    return p


def run_val():
    if (D / "test" / "STARTED").exists():
        sys.exit("final test already started; frozen.")
    (D / "val").mkdir(parents=True, exist_ok=True)
    d = data()
    y, g, tr, va = d["y"], d["g"], d["tr"], d["va"]
    st = {}
    C7, s7, _ = tune_C(d["X7"][tr], y[tr], g[tr])
    st["M7"] = {"C": C7, "cv_auc": s7}
    lp_, ls_, _ = rem.lgbm_tune(d["X4"], y, g, tr)
    st["LGBM"] = {"params": lp_, "cv_auc": ls_}
    Fm = rem.minirocket(d["S"], tr)
    Cm, sm, _ = tune_C(Fm[tr], y[tr], g[tr])
    st["MR"] = {"C": Cm, "cv_auc": sm}
    p = predict_all(d, st, tr, va)
    Z = rem.seq_standardise(d["S"], tr)
    itr, ies = rem.folds(y, g, tr)[0]
    P, eps = [], []
    for s_ in rem.LSTM_SEEDS:
        net, ep, _ = rem.lstm_train(Z, y, itr, ies, seed=s_)
        P.append(rem.lstm_predict(net, Z[va]))
        eps.append(ep)
    p["LSTM"] = np.mean(P, 0)
    st["LSTM"] = {"seeds": rem.LSTM_SEEDS, "final_epochs": int(np.median(eps)), "best_epochs": eps,
                  "val_auc_per_seed": [float(roc_auc_score(y[va], q)) for q in P]}
    tab = [{"model": k, "name": NAMES.get(k, "LR P3"), **metrics(y[va], v)} for k, v in p.items()]
    ci, dd = game_bootstrap(y[va], p, g[va], PAIRS)
    for r in ci.itertuples():
        t = next(t for t in tab if t["model"] == r.model)
        t["auc_lo"], t["auc_hi"] = r.lo, r.hi
    pd.DataFrame(tab).to_csv(D / "val/models.csv", index=False)
    dd.to_csv(D / "val/deltas.csv", index=False)
    lock = {"locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "plan_sha256": (F / "PLAN_final.sha256").read_text().split()[0], "comp": COMP, "settings": st,
            "lr_C": LR_C, "phase_C": PHASE_C, "lgbm_fixed": rem.LGBM_FIXED, "lstm_cfg": rem.LSTM_CFG,
            "mr_kernels": rem.MR_KERNELS}
    lock["config_sha256"] = sha256_json({k: v for k, v in lock.items() if k != "locked_at_utc"})
    (D / "lock_final.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False, default=float))
    print(pd.DataFrame(tab)[["model", "auc", "auc_lo", "auc_hi", "ba"]].round(3).to_string())
    print("LSTM seeds val", [round(a, 3) for a in st["LSTM"]["val_auc_per_seed"]])


def run_test():
    T = D / "test"
    if (T / "STARTED").exists():
        sys.exit("final test already started once; refusing to rerun.")
    lock = json.loads((D / "lock_final.json").read_text())
    assert sha256_json({k: v for k, v in lock.items() if k not in ("locked_at_utc", "config_sha256")}) == lock["config_sha256"]
    assert lock["lgbm_fixed"] == rem.LGBM_FIXED and lock["lstm_cfg"] == rem.LSTM_CFG and lock["mr_kernels"] == rem.MR_KERNELS
    T.mkdir(parents=True, exist_ok=True)
    with open(T / "STARTED", "x") as f:
        f.write(lock["config_sha256"] + "\n")
    st = lock["settings"]
    d = data()
    y, g = d["y"], d["g"]
    fit, te = d["tr"] | d["va"], d["te"]
    p = predict_all(d, st, fit, te)
    Z = rem.seq_standardise(d["S"], fit)
    fi = np.flatnonzero(fit)
    P = [rem.lstm_predict(rem.lstm_train(Z, y, fi, epochs=st["LSTM"]["final_epochs"], seed=s_)[0], Z[te])
         for s_ in st["LSTM"]["seeds"]]
    p["LSTM"] = np.mean(P, 0)
    yt = y[te]
    tab = [{"model": k, "name": NAMES.get(k, "LR P3"), **metrics(yt, v)} for k, v in p.items()]
    tab[-1]["lstm_seed_auc"] = json.dumps([round(float(roc_auc_score(yt, q)), 4) for q in P])
    ci, dd = game_bootstrap(yt, p, g[te], PAIRS)
    for r in ci.itertuples():
        t = next(t for t in tab if t["model"] == r.model)
        t["auc_lo"], t["auc_hi"] = r.lo, r.hi
    cms = []
    for k, v in p.items():
        cm = confusion_matrix(yt, (v >= 0.5).astype(int), labels=[0, 1])
        cms.append({"model": k, "tn": cm[0, 0], "fp": cm[0, 1], "fn": cm[1, 0], "tp": cm[1, 1]})
    # phase curve on game-normalised C9 trajectories (fit train+val, eval test)
    rgn.BANK = "C9"
    mc9 = rgn.game_means("all")
    X3c = rgn.norm_matrix(COMP, "P3", mc9)
    cols = rgn.raw(COMP)["M4"][1]
    assert cols[27].startswith("phase00_") and len(cols) == 27 + 288
    Sc = X3c[:, 27:].reshape(len(d["u"]), 32, 9)
    rows = []
    for k in range(32):
        X = Sc[:, k, :]
        q = model(PHASE_C).fit(X[fit], y[fit]).predict_proba(X[te])[:, 1]
        c2, _ = game_bootstrap(yt, {"x": q}, g[te], [], n_boot=500)
        rows.append({"phase": k, "auc": c2.auc[0], "lo": c2.lo[0], "hi": c2.hi[0]})
    rgn.BANK = "A8"
    pd.DataFrame(tab).to_csv(T / "models.csv", index=False)
    dd.to_csv(T / "deltas.csv", index=False)
    pd.DataFrame(cms).to_csv(T / "confusion.csv", index=False)
    pd.DataFrame(rows).to_csv(T / "phase_curve_normalised.csv", index=False)
    pr = d["u"].loc[te, ["video_id", "game_pk", "class_id"]].copy()
    for k, v in p.items():
        pr[f"p_{k}"] = v
    pr.to_csv(T / "predictions.csv", index=False)
    (T / "DONE").write_text(lock["config_sha256"] + "\n")
    print(pd.DataFrame(tab)[["model", "auc", "auc_lo", "auc_hi", "ba"]].round(3).to_string())
    print(dd.round(3).to_string())
    print("phase max %.3f @ %d" % (max(r["auc"] for r in rows), max(rows, key=lambda r: r["auc"])["phase"]))


if __name__ == "__main__":
    {"val": run_val, "test": run_test}[STAGE]()
