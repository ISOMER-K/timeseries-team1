"""Game-level normalisation (post-hoc registered design-flaw correction).

Plan (fixed before computing): analysis/rq3_modeling/reports/darvish_v9/game_norm/PLAN.md (+ PLAN.sha256)
  x' = x - m_g,  m_g = (n_g * game mean + k * global train mean) / (n_g + k),  k = 5
  pool  = all main-quality Darvish pitches in the game (FF + ST + SL), labels not used in the mean
  sensitivity: pool restricted to the two compared pitch types
Same protocol as the locked ladder: C by grouped CV on train -> val -> lock -> refit train+val -> test once.

Run:
  ts_env/bin/python -I analysis/rq3_modeling/darvish_v9/run_game_norm.py val
  ts_env/bin/python -I analysis/rq3_modeling/darvish_v9/run_game_norm.py test
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BANK_DIR, COMPS, CTX_COLS, OUT, PAIRS, RUNGS, comp_dir, game_bootstrap,  # noqa: E402
                    metrics, model, sha256_json, tune_C, uid_table)

BANK = "A8"
K = 5
G = OUT / "game_norm"
PLAN_SHA = (G / "PLAN.sha256").read_text().split()[0]
assert hashlib.sha256((G / "PLAN.md").read_bytes()).hexdigest() == PLAN_SHA, "PLAN.md changed after registration"
RUNG_M = {"P1": "M1", "P2": "M2", "P3": "M4", "P4": "M5"}


# ---------------------------------------------------------------- matrices by column name
def raw(comp):
    d = comp_dir(comp) / "contract" / BANK_DIR[BANK]
    man = d / "representation_manifest.json"
    if not man.exists():  # C9 bank keeps its manifest one level up (contract/)
        man = comp_dir(comp) / "contract/representation_manifest.json"
    cols = json.load(open(man))["columns"]
    return {m: (np.load(d / f"X_{m}.npy"), cols[m]) for m in ["M1", "M2", "M4", "M5"]}


def pool_table(kind, comp=None):
    """Rows (video_id, game_pk, split) + M5 features for the pitches that define each game's mean."""
    parts = []
    srcs = ["ff_st", "ff_sl"] if kind == "all" else [comp]
    for c in srcs:
        u = uid_table(c, BANK)
        X5, cols5 = raw(c)["M5"]
        m = u.include_main.astype(bool).to_numpy()
        df = pd.DataFrame(X5[m], columns=cols5)
        df.insert(0, "video_id", u.video_id.values[m])
        df.insert(1, "game_pk", u.game_pk.values[m])
        df.insert(2, "split", u.split.values[m])
        parts.append(df)
    p = pd.concat(parts).drop_duplicates("video_id")  # FF rows are identical in both folders
    return p, cols5


def game_means(kind, comp=None):
    p, cols5 = pool_table(kind, comp)
    F = p[cols5]
    glob = F[p.split.eq("train").to_numpy()].mean()  # train-game global mean (NaN-aware)
    s = F.groupby(p.game_pk.values).sum(min_count=1).fillna(0.0)
    n = F.notna().groupby(p.game_pk.values).sum()
    shr = (s + K * glob) / (n + K)
    return shr, glob, cols5


def norm_matrix(comp, rung, means):
    shr, glob, cols5 = means
    R = raw(comp)
    u = uid_table(comp, BANK)
    if rung == "B1":
        return u[CTX_COLS].to_numpy(float)
    if rung == "P4+B1":
        return np.hstack([norm_matrix(comp, "P4", means), u[CTX_COLS].to_numpy(float)])
    X, cols = R[RUNG_M[rung]]
    idx = [cols5.index(c) for c in cols]  # every rung's columns are a subset of M5 by name
    M = shr.reindex(u.game_pk.values)  # games outside the pool -> NaN -> fall back to global mean
    M = M.fillna(glob).to_numpy()[:, idx]
    return X - M


def within_game_auc(y, s, g):
    num = den = 0
    for gg in np.unique(g):
        m = g == gg
        if len(np.unique(y[m])) == 2:
            num += roc_auc_score(y[m], s[m]) * m.sum()
            den += m.sum()
    return num / den


def season_auc(y, s, season):
    num = den = 0
    for ss in np.unique(season):
        m = season == ss
        if len(np.unique(y[m])) == 2:
            num += roc_auc_score(y[m], s[m]) * m.sum()
            den += m.sum()
    return num / den


def setup(comp):
    u = uid_table(comp, BANK)
    sub = COMPS[comp][1]
    m = u[sub].astype(bool).to_numpy()
    return dict(u=u, y=u.class_id.to_numpy(), g=u.game_pk.to_numpy(), season=u.season.to_numpy(),
                tr=m & (u.split == "train").to_numpy(), va=m & (u.split == "validation").to_numpy(),
                te=m & (u.split == "test").to_numpy())


def ladder(comp, d, means, C, fit, ev):
    y = d["y"]
    preds = {"B0": np.full(ev.sum(), y[fit].mean())}
    for r in RUNGS[1:]:
        X = norm_matrix(comp, r, means)
        preds[r] = model(C[r]).fit(X[fit], y[fit]).predict_proba(X[ev])[:, 1]
    return preds


def score(comp, d, preds, ev, tag):
    y, g = d["y"][ev], d["g"][ev]
    tab = [{"comp": comp, "rung": r, **metrics(y, p)} for r, p in preds.items()]
    ci, dd = game_bootstrap(y, preds, g, PAIRS)
    for row in ci.itertuples():
        t = next(t for t in tab if t["rung"] == row.model)
        t["auc_lo"], t["auc_hi"] = row.lo, row.hi
    lp = np.log(np.clip(preds["P4"], 1e-6, 1 - 1e-6) / (1 - np.clip(preds["P4"], 1e-6, 1 - 1e-6)))
    lev = {"comp": comp, "split": tag, "pooled": roc_auc_score(y, lp),
           "season_stratified": season_auc(y, lp, d["season"][ev]), "within_game": within_game_auc(y, lp, g)}
    dd["comp"] = comp
    return tab, dd, lev


# ---------------------------------------------------------------- stages
def run_val():
    if (G / "test" / "STARTED").exists():
        sys.exit("game-norm test already started; validation/lock frozen.")
    lock_main = json.loads((OUT / "lock.json").read_text())
    means_all = {}
    tabs, deltas, levels, settings, sens = [], [], [], {}, []
    for comp in COMPS:
        d = setup(comp)
        means = game_means("all")
        means_all[comp] = means
        C = {"B1": lock_main["C"][f"{comp}|B1"]}
        cvs = {}
        for r in ["P1", "P2", "P3", "P4", "P4+B1"]:
            X = norm_matrix(comp, r, means)
            C[r], cvs[r], _ = tune_C(X[d["tr"]], d["y"][d["tr"]], d["g"][d["tr"]])
        settings[comp] = {"C": C, "cv_auc": cvs}
        preds = ladder(comp, d, means, C, d["tr"], d["va"])
        t, dd, lev = score(comp, d, preds, d["va"], "validation")
        tabs += t
        deltas.append(dd)
        levels.append(lev)
        # sensitivity: pool = the two compared types only
        ms = game_means("pair", comp)
        Xs = norm_matrix(comp, "P4", ms)
        ps = model(C["P4"]).fit(Xs[d["tr"]], d["y"][d["tr"]]).predict_proba(Xs[d["va"]])[:, 1]
        sens.append({"comp": comp, "split": "validation", "pool": "compared types only", **metrics(d["y"][d["va"]], ps)})
    tab = pd.DataFrame(tabs)
    tab.to_csv(G / "val_ladder.csv", index=False)
    pd.concat(deltas).to_csv(G / "val_deltas.csv", index=False)
    pd.DataFrame(levels).to_csv(G / "val_levels.csv", index=False)
    pd.DataFrame(sens).to_csv(G / "val_sensitivity.csv", index=False)
    lock = {"locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "plan_sha256": PLAN_SHA, "main_lock_sha256": lock_main["config_sha256"], "bank": BANK, "k": K,
            "pool": "include_main FF+ST+SL per game (both folders, FF de-duplicated)",
            "global_mean": "train-game pool pitches", "settings": settings,
            "label": "design-flaw correction, post-hoc registered (not confirmatory)"}
    lock["config_sha256"] = sha256_json({k: v for k, v in lock.items() if k != "locked_at_utc"})
    (G / "lock_norm.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False))
    print(tab[["comp", "rung", "auc", "auc_lo", "auc_hi", "ba"]].round(3).to_string())
    print(pd.DataFrame(levels).round(3).to_string())
    print(pd.DataFrame(sens)[["comp", "auc", "ba"]].round(3).to_string())


def run_test():
    T = G / "test"
    if (T / "STARTED").exists():
        sys.exit("game-norm test already started once; refusing to rerun.")
    lock = json.loads((G / "lock_norm.json").read_text())
    h = sha256_json({k: v for k, v in lock.items() if k not in ("locked_at_utc", "config_sha256")})
    assert h == lock["config_sha256"], "lock_norm.json edited after locking"
    assert lock["plan_sha256"] == PLAN_SHA and lock["k"] == K and lock["bank"] == BANK
    T.mkdir(parents=True, exist_ok=True)
    with open(T / "STARTED", "x") as f:
        f.write(lock["config_sha256"] + "\n")
    orig = pd.read_csv(OUT / "test/predictions_test.csv")
    tabs, deltas, levels, vs_orig, sens, allp = [], [], [], [], [], []
    for comp in COMPS:
        d = setup(comp)
        means = game_means("all")
        C = lock["settings"][comp]["C"]
        fit, te = d["tr"] | d["va"], d["te"]
        preds = ladder(comp, d, means, C, fit, te)
        t, dd, lev = score(comp, d, preds, te, "test")
        tabs += t
        deltas.append(dd)
        levels.append(lev)
        # normalised vs original locked predictions on the same test pitches
        o = orig[orig.comp == comp].set_index("video_id").loc[d["u"].video_id.values[te]]
        both = {f"{r}_norm": preds[r] for r in ["P1", "P2", "P3", "P4"]}
        both.update({f"{r}_orig": o[f"p_{r}"].to_numpy() for r in ["B1", "P1", "P2", "P3", "P4"]})
        ci, dv = game_bootstrap(d["y"][te], both, d["g"][te],
                                [("P4_norm", "P4_orig"), ("P3_norm", "P3_orig"), ("P2_norm", "P2_orig"),
                                 ("P1_norm", "P1_orig"), ("P4_norm", "B1_orig")])
        dv["comp"] = comp
        vs_orig.append(dv)
        ms = game_means("pair", comp)
        Xs = norm_matrix(comp, "P4", ms)
        ps = model(C["P4"]).fit(Xs[fit], d["y"][fit]).predict_proba(Xs[te])[:, 1]
        sens.append({"comp": comp, "split": "test", "pool": "compared types only", **metrics(d["y"][te], ps)})
        pr = d["u"].loc[te, ["video_id", "game_pk", "class_id", "season"]].copy()
        for r, p in preds.items():
            pr[f"p_{r}"] = p
        pr["comp"] = comp
        allp.append(pr)
    pd.DataFrame(tabs).to_csv(T / "test_ladder.csv", index=False)
    pd.concat(deltas).to_csv(T / "test_deltas.csv", index=False)
    pd.DataFrame(levels).to_csv(T / "test_levels.csv", index=False)
    pd.concat(vs_orig).to_csv(T / "test_vs_original.csv", index=False)
    pd.DataFrame(sens).to_csv(T / "test_sensitivity.csv", index=False)
    pd.concat(allp).to_csv(T / "predictions_test.csv", index=False)
    (T / "DONE").write_text(lock["config_sha256"] + "\n")
    print(pd.DataFrame(tabs)[["comp", "rung", "auc", "auc_lo", "auc_hi", "ba"]].round(3).to_string())
    print(pd.DataFrame(levels).round(3).to_string())
    print(pd.concat(vs_orig).round(3).to_string())
    print(pd.DataFrame(sens)[["comp", "auc", "ba"]].round(3).to_string())


if __name__ == "__main__":
    {"val": run_val, "test": run_test}[sys.argv[1]]()
