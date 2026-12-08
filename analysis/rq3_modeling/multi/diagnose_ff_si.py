"""Post-hoc diagnosis: why does Cueto FF vs SI not separate by motion?
Development games only (train+val); the test set is not touched. Cueto FF–SL and SL–SI are references.

  ts_env/bin/python -I analysis/rq3_modeling/multi/diagnose_ff_si.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

COMPS = ["cueto_ff_si", "cueto_ff_sl", "cueto_sl_si"]
O = D.OUT / "cueto_ff_si/diagnosis"
O.mkdir(parents=True, exist_ok=True)
C_GRID = D.dc.C_GRID
SEEDS = range(5)


def cv_auc(make, X, y, g, seeds=SEEDS):
    """Pooled out-of-fold AUC of grouped 5-fold CV, averaged over seeds."""
    out = []
    for s in seeds:
        p = np.zeros(len(y))
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, g):
            p[b] = make().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        out.append(roc_auc_score(y, p))
    return float(np.mean(out))


def lr(C, pen="l2"):
    return lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(C=C, penalty=pen, solver="liblinear" if pen == "l1" else "lbfgs",
                                                    class_weight="balanced", max_iter=5000))


def lgbm():
    return LGBMClassifier(num_leaves=7, min_child_samples=30, n_estimators=150, learning_rate=0.03, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.5, class_weight="balanced", random_state=0, verbose=-1)


def cohen_d(x, y):
    a, b = x[y == 0], x[y == 1]
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (b.mean() - a.mean()) / s if s > 0 else 0.0


rows, feat_rows, curve_rows = [], [], []
rng = np.random.default_rng(0)
for comp in COMPS:
    d = D.load(comp)
    dev = d.tr | d.va
    u, y, g = d.u[dev], d.y[dev], d.g[dev]
    c0, c1 = D.SPECS[comp]["cls"]
    r = {"comp": comp, "n_dev": int(dev.sum()), f"n_class1": int(y.sum()), "share_class1": y.mean(),
         "games_dev": u.game_pk.nunique(),
         "games_both_classes": int((u.groupby("game_pk").class_id.nunique() == 2).sum())}
    # data: season shares and handedness
    for s, v in u.groupby("season").class_id.mean().items():
        r[f"class1_share_{s}"] = v
    r["RHB_share_class0"] = u.batter_R[y == 0].mean()
    r["RHB_share_class1"] = u.batter_R[y == 1].mean()
    # modelling: CV curve over C for P4 (norm) and P2
    X4 = d.X("P4")[dev]
    for rung in ["P2", "P4"]:
        X = d.X(rung)[dev]
        for C in C_GRID:
            curve_rows.append({"comp": comp, "rung": rung, "C": C, "cv_auc": cv_auc(lr(C), X, y, g)})
    cur = pd.DataFrame([c for c in curve_rows if c["comp"] == comp])
    for rung in ["P2", "P4"]:
        cc = cur[cur.rung == rung]
        r[f"{rung}_cv_best"], r[f"{rung}_C_best"] = cc.cv_auc.max(), cc.C[cc.cv_auc.idxmax()]
    r["B1_cv"] = cv_auc(lr(0.01), d.X("B1")[dev], y, g)
    r["P4_L1_cv"] = max(cv_auc(lr(C, "l1"), X4, y, g) for C in [0.01, 0.03, 0.1, 0.3])
    r["P4_LGBM_cv"] = cv_auc(lgbm, np.nan_to_num(X4, nan=np.nanmedian(X4)), y, g)
    Cb = r["P4_C_best"]
    # within right-handed batters only (removes the handedness confound)
    m = (u.batter_R == 1).to_numpy()
    r["P4_cv_RHB_only"] = cv_auc(lr(Cb), X4[m], y[m], g[m])
    r["n_RHB"] = int(m.sum())
    # sample size: subsample to the FF–SI dev size (games kept whole)
    if comp != "cueto_ff_si":
        n_target = rows[0]["n_dev"]
        vals = []
        for i in range(10):
            games = rng.permutation(np.unique(g))
            keep = np.isin(g, games[np.cumsum(pd.Series(g).value_counts()[games].values) <= n_target])
            vals.append(cv_auc(lr(Cb), X4[keep], y[keep], g[keep], seeds=[i]))
        r["P4_cv_at_ffsi_n"] = float(np.mean(vals))
    # permutation null: shuffle labels within game
    null = []
    for i in range(50):
        yp = y.copy()
        for gg in np.unique(g):
            k = np.where(g == gg)[0]
            yp[k] = rng.permutation(yp[k])
        null.append(cv_auc(lr(Cb), X4, yp, g, seeds=[i]))
    r["P4_null_mean"], r["P4_null_95"] = float(np.mean(null)), float(np.quantile(null, 0.95))
    r["P4_perm_p"] = float((np.sum(np.array(null) >= r["P4_cv_best"]) + 1) / (len(null) + 1))
    # univariate effect size per normalised P4 feature
    cols = d.raw["A8"]["M5"][1]
    ds = np.array([cohen_d(X4[:, j], y) for j in range(X4.shape[1])])
    r["n_feat"], r["max_abs_d"] = len(ds), float(np.nanmax(np.abs(ds)))
    r["n_abs_d_gt_0.3"], r["n_abs_d_gt_0.5"] = int((np.abs(ds) > 0.3).sum()), int((np.abs(ds) > 0.5).sum())
    for j in np.argsort(-np.abs(ds))[:10]:
        feat_rows.append({"comp": comp, "feature": cols[j], "d": ds[j]})
    rows.append(r)
    print(comp, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

pd.DataFrame(rows).T.to_csv(O / "summary.csv", header=False)
pd.DataFrame(feat_rows).to_csv(O / "top_features.csv", index=False)
pd.DataFrame(curve_rows).to_csv(O / "cv_curve.csv", index=False)
