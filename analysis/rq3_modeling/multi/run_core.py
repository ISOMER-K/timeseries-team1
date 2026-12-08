"""PLAN A–D for the four new comparisons: LR ladder (raw + game-normalised), LightGBM, M7,
phase curve, downsampling. Same protocol as Darvish: train-only settings -> val -> lock -> test once.

  ts_env/bin/python -I analysis/rq3_modeling/multi/run_core.py <comp> val|test
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402  (must come first: hash check + darvish_v9 path)
from lightgbm import LGBMClassifier  # noqa: E402,F401  (before torch, see run_extra_models)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score  # noqa: E402

import run_extra_models as rem  # noqa: E402  (LGBM grid/fixed, folds)
from common import PAIRS, game_bootstrap, metrics, model, sha256_json, tune_C  # noqa: E402

COMP, STAGE = sys.argv[1], sys.argv[2]
assert COMP in D.NEW and STAGE in ("val", "test")
O = D.OUT / COMP / "core"
O.mkdir(parents=True, exist_ok=True)
RUNGS = ["B1", "P1", "P2", "P3", "P4", "P4+B1"]
XPAIRS = [("LGBM", "LR_P4"), ("LR_P3", "M7")]
R_DRAWS = 200


def m7(d, rows=None):
    X3 = d.X("P3")
    S = X3[:, 24:].reshape(len(d.u), 32, 8)
    with np.errstate(all="ignore"):
        summ = [np.nanmean(S, 1), np.nanstd(S, 1), np.nanmin(S, 1), np.nanmax(S, 1),
                *[np.nanpercentile(S, q, axis=1) for q in (25, 50, 75)]]
    return np.hstack([d.X("P2"), *summ])


def ladder_preds(d, C, norm, fit, ev):
    y = d.y
    p = {"B0": np.full(ev.sum(), y[fit].mean())}
    for r in RUNGS:
        X = d.X(r, norm)
        p[r] = model(C[r]).fit(X[fit], y[fit]).predict_proba(X[ev])[:, 1]
    return p


def extra_preds(d, st, Cn, fit, ev):
    y = d.y
    X4, X3, X7 = d.X("P4"), d.X("P3"), m7(d)
    return {"LR_P4": model(Cn["P4"]).fit(X4[fit], y[fit]).predict_proba(X4[ev])[:, 1],
            "LR_P3": model(Cn["P3"]).fit(X3[fit], y[fit]).predict_proba(X3[ev])[:, 1],
            "M7": model(st["M7"]["C"]).fit(X7[fit], y[fit]).predict_proba(X7[ev])[:, 1],
            "LGBM": rem.LGBMClassifier(**rem.LGBM_FIXED, **st["LGBM"]["params"]).fit(X4[fit], y[fit]).predict_proba(X4[ev])[:, 1]}


def table(y, g, preds, pairs, extra=None):
    tab = [{"model": k, **(extra or {}), **metrics(y, v)} for k, v in preds.items()]
    ci, dd = game_bootstrap(y, preds, g, pairs)
    for r in ci.itertuples():
        t = next(t for t in tab if t["model"] == r.model)
        t["auc_lo"], t["auc_hi"] = r.lo, r.hi
    return pd.DataFrame(tab), dd


def run_val():
    if (O / "test/STARTED").exists():
        sys.exit("test already started; settings frozen.")
    d = D.load(COMP)
    y, g, tr, va = d.y, d.g, d.tr, d.va
    C, cv = {}, {}
    for norm in (False, True):
        for r in RUNGS:
            X = d.X(r, norm)
            C[f"{'norm' if norm else 'raw'}|{r}"], cv[f"{'norm' if norm else 'raw'}|{r}"], _ = tune_C(X[tr], y[tr], g[tr])
    Craw = {r: C[f"raw|{r}"] for r in RUNGS}
    Cn = {r: C[f"norm|{r}"] for r in RUNGS}
    st = {}
    c7, s7, _ = tune_C(m7(d)[tr], y[tr], g[tr])
    st["M7"] = {"C": c7, "cv_auc": s7}
    lp, ls, _ = rem.lgbm_tune(d.X("P4"), y, g, tr)
    st["LGBM"] = {"params": lp, "cv_auc": ls}
    cph, sph, _ = tune_C(d.X("P1", True, "C9")[tr], y[tr], g[tr])
    out = []
    for norm, Cx in (("raw", Craw), ("norm", Cn)):
        t, dd = table(y[va], g[va], ladder_preds(d, Cx, norm == "norm", tr, va), PAIRS, {"input": norm})
        t.to_csv(O / f"val_ladder_{norm}.csv", index=False)
        dd.to_csv(O / f"val_deltas_{norm}.csv", index=False)
        out.append(t)
    t, dd = table(y[va], g[va], extra_preds(d, st, Cn, tr, va), XPAIRS)
    t.to_csv(O / "val_models.csv", index=False)
    dd.to_csv(O / "val_model_deltas.csv", index=False)
    lock = {"locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "plan_sha256": (D.OUT / "PLAN.sha256").read_text().split()[0], "comp": COMP,
            "C_raw": Craw, "C_norm": Cn, "cv_auc": cv, "extra": st, "phase_C": cph, "phase_cv_auc": sph,
            "lgbm_fixed": rem.LGBM_FIXED, "n": {k: int(v.sum()) for k, v in (("train", tr), ("val", va), ("test", d.te))}}
    lock["config_sha256"] = sha256_json({k: v for k, v in lock.items() if k != "locked_at_utc"})
    (O / "lock.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False, default=float))
    print(pd.concat(out)[["input", "model", "auc", "auc_lo", "auc_hi"]].round(3).to_string())
    print(t[["model", "auc", "auc_lo", "auc_hi"]].round(3).to_string())


def downsample(d, C, fit_all, te_all):
    y, g = d.y, d.g
    X = {"B1": d.X("B1", False), "P4_norm": d.X("P4", True)}
    Cd = {"B1": C["C_norm"]["B1"], "P4_norm": C["C_norm"]["P4"]}

    def within(idx, rng):
        keep = []
        for gg in np.unique(g[idx]):
            ii = idx[g[idx] == gg]
            a, b = ii[y[ii] == 0], ii[y[ii] == 1]
            k = min(len(a), len(b))
            if k:
                keep += list(rng.choice(a, k, replace=False)) + list(rng.choice(b, k, replace=False))
        return np.array(sorted(keep))

    def glob11(idx, rng):
        a, b = idx[y[idx] == 0], idx[y[idx] == 1]
        k = min(len(a), len(b))
        return np.array(sorted(list(rng.choice(a, k, replace=False)) + list(rng.choice(b, k, replace=False))))

    def ev(fi, ti):
        o = {}
        for k in X:
            p = model(Cd[k]).fit(X[k][fi], y[fi]).predict_proba(X[k][ti])[:, 1]
            o[k] = {"auc": roc_auc_score(y[ti], p) if len(np.unique(y[ti])) > 1 else np.nan,
                    "ba": balanced_accuracy_score(y[ti], p >= 0.5), "acc": accuracy_score(y[ti], p >= 0.5)}
        return o

    rows = [{"scheme": "none (full)", "draw": -1, "model": k, **v, "n_fit": len(fit_all), "n_test": len(te_all)}
            for k, v in ev(fit_all, te_all).items()]
    for scheme, fn in (("within-game 1:1", within), ("global 1:1", glob11)):
        for r in range(R_DRAWS):
            rng = np.random.default_rng(r)
            fi, ti = fn(fit_all, rng), fn(te_all, rng)
            if len(ti) == 0 or len(np.unique(y[ti])) < 2:
                continue
            rows += [{"scheme": scheme, "draw": r, "model": k, **v, "n_fit": len(fi), "n_test": len(ti)}
                     for k, v in ev(fi, ti).items()]
    df = pd.DataFrame(rows)
    s = df.groupby(["scheme", "model"]).agg(auc=("auc", "mean"), auc_lo=("auc", lambda x: x.quantile(.025)),
                                            auc_hi=("auc", lambda x: x.quantile(.975)), ba=("ba", "mean"),
                                            n_fit=("n_fit", "mean"), n_test=("n_test", "mean"),
                                            draws=("draw", "count")).reset_index()
    return df, s


def run_test():
    T = O / "test"
    if (T / "STARTED").exists():
        sys.exit("test already started once; refusing to rerun.")
    lock = json.loads((O / "lock.json").read_text())
    assert sha256_json({k: v for k, v in lock.items() if k not in ("locked_at_utc", "config_sha256")}) == lock["config_sha256"]
    assert lock["lgbm_fixed"] == rem.LGBM_FIXED
    T.mkdir(exist_ok=True)
    with open(T / "STARTED", "x") as f:
        f.write(lock["config_sha256"] + "\n")
    d = D.load(COMP)
    y, g = d.y, d.g
    fit, te = d.tr | d.va, d.te
    yt, gt = y[te], g[te]
    allp = {}
    for norm, key in (("raw", "C_raw"), ("norm", "C_norm")):
        p = ladder_preds(d, lock[key], norm == "norm", fit, te)
        t, dd = table(yt, gt, p, PAIRS, {"input": norm})
        t.to_csv(T / f"ladder_{norm}.csv", index=False)
        dd.to_csv(T / f"deltas_{norm}.csv", index=False)
        allp.update({f"{norm}|{k}": v for k, v in p.items()})
    # normalised minus raw, per rung
    nv = {f"{k}": allp[k] for k in allp if k.endswith(("P2", "P4", "B1")) and not k.endswith("+B1")}
    _, dnr = game_bootstrap(yt, nv, gt, [("norm|P2", "raw|P2"), ("norm|P4", "raw|P4")])
    dnr.to_csv(T / "deltas_norm_vs_raw.csv", index=False)
    pe = extra_preds(d, lock["extra"], lock["C_norm"], fit, te)
    t, dd = table(yt, gt, pe, XPAIRS)
    t.to_csv(T / "models.csv", index=False)
    dd.to_csv(T / "model_deltas.csv", index=False)
    cms = [{"model": k, **dict(zip(["tn", "fp", "fn", "tp"], confusion_matrix(yt, (v >= .5).astype(int), labels=[0, 1]).ravel()))}
           for k, v in {"P4_norm": allp["norm|P4"], **pe}.items()]
    pd.DataFrame(cms).to_csv(T / "confusion.csv", index=False)
    X3c = d.X("P3", True, "C9")
    cols = d.raw["C9"]["M4"][1]
    assert cols[27].startswith("phase00_") and len(cols) == 27 + 288
    Sc = X3c[:, 27:].reshape(len(d.u), 32, 9)
    rows = []
    for k in range(32):
        q = model(lock["phase_C"]).fit(Sc[fit, k], y[fit]).predict_proba(Sc[te, k])[:, 1]
        c2, _ = game_bootstrap(yt, {"x": q}, gt, [], n_boot=500)
        rows.append({"phase": k, "auc": c2.auc[0], "lo": c2.lo[0], "hi": c2.hi[0]})
    pd.DataFrame(rows).to_csv(T / "phase_curve_normalised.csv", index=False)
    df, s = downsample(d, lock, np.flatnonzero(fit), np.flatnonzero(te))
    df.to_csv(T / "downsample_draws.csv", index=False)
    s.to_csv(T / "downsample_summary.csv", index=False)
    pr = d.u.loc[te, ["video_id", "game_pk", "season", "class_id"]].copy()
    for k, v in {**allp, **pe}.items():
        pr[f"p_{k}"] = v
    pr.to_csv(T / "predictions.csv", index=False)
    (T / "DONE").write_text(lock["config_sha256"] + "\n")
    lad = pd.concat([pd.read_csv(T / f"ladder_{n}.csv") for n in ("raw", "norm")])
    print(lad[["input", "model", "auc", "auc_lo", "auc_hi"]].round(3).to_string())
    print(t[["model", "auc", "auc_lo", "auc_hi"]].round(3).to_string())
    print(pd.read_csv(T / "deltas_norm.csv").round(3).to_string())
    print(s.round(3).to_string())
    print("phase max %.3f @ %d" % (max(r["auc"] for r in rows), max(rows, key=lambda r: r["auc"])["phase"]))


if __name__ == "__main__":
    {"val": run_val, "test": run_test}[STAGE]()
