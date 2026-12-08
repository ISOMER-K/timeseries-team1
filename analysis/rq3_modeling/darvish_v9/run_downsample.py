"""Downsampling robustness check (plan: reports/darvish_v9/final/downsample/PLAN.md).

  ts_env/bin/python -I analysis/rq3_modeling/darvish_v9/run_downsample.py ff_st
  ts_env/bin/python -I analysis/rq3_modeling/darvish_v9/run_downsample.py ff_sl
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import pandas as pd  # noqa: E402

COMP = sys.argv[1]
D = common.OUT / "final/downsample"
assert hashlib.sha256((D / "PLAN.md").read_bytes()).hexdigest() == (D / "PLAN.sha256").read_text().split()[0]
if COMP == "ff_sl":
    NEWMAP = pd.read_csv(common.OUT / "ff_sl_resplit/game_assignment.csv").set_index("game_pk").split_new.to_dict()
    _orig = common.uid_table

    def uid_new(comp, bank="C9"):
        u = _orig(comp, bank)
        u["split"] = [NEWMAP.get(g, s) for g, s in zip(u.game_pk, u.split)]
        return u
    common.uid_table = uid_new

import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score  # noqa: E402

import run_game_norm as rgn  # noqa: E402
from common import COMPS, matrix, model  # noqa: E402

R_DRAWS = 200
SUB = COMPS[COMP][1]
if COMP == "ff_st":
    lk = json.loads((common.OUT / "lock.json").read_text())["C"]
    C = {"B1": lk["ff_st|B1"], "P4_orig": lk["ff_st|P4"],
         "P4_norm": json.loads((common.OUT / "game_norm/lock_norm.json").read_text())["settings"]["ff_st"]["C"]["P4"]}
else:
    lk = json.loads((common.OUT / "ff_sl_resplit/lock_resplit.json").read_text())
    C = {"B1": lk["C_original"]["B1"], "P4_orig": lk["C_original"]["P4"], "P4_norm": lk["C_normalised"]["P4"]}

u = common.uid_table(COMP, "A8")
m = u[SUB].astype(bool).to_numpy()
y = u.class_id.to_numpy()
g = u.game_pk.to_numpy()
fit_all = np.flatnonzero(m & u.split.isin(["train", "validation"]).to_numpy())
te_all = np.flatnonzero(m & (u.split == "test").to_numpy())
rgn.BANK = "A8"
X = {"B1": matrix(COMP, "A8", "B1")[0], "P4_orig": matrix(COMP, "A8", "P4")[0],
     "P4_norm": rgn.norm_matrix(COMP, "P4", rgn.game_means("all"))}


def within_game(idx, rng):
    keep = []
    for gg in np.unique(g[idx]):
        ii = idx[g[idx] == gg]
        a, b = ii[y[ii] == 0], ii[y[ii] == 1]
        k = min(len(a), len(b))
        if k:
            keep += list(rng.choice(a, k, replace=False)) + list(rng.choice(b, k, replace=False))
    return np.array(sorted(keep))


def global_11(idx, rng):
    a, b = idx[y[idx] == 0], idx[y[idx] == 1]
    k = min(len(a), len(b))
    return np.array(sorted(list(rng.choice(a, k, replace=False)) + list(rng.choice(b, k, replace=False))))


def evaluate(fi, ti):
    out = {}
    for k in X:
        p = model(C[k]).fit(X[k][fi], y[fi]).predict_proba(X[k][ti])[:, 1]
        out[k] = {"auc": roc_auc_score(y[ti], p), "ba": balanced_accuracy_score(y[ti], p >= 0.5),
                  "acc": accuracy_score(y[ti], p >= 0.5)}
    return out


rows = []
full = evaluate(fit_all, te_all)
for k, v in full.items():
    rows.append({"scheme": "none (full)", "draw": -1, "model": k, **v, "n_fit": len(fit_all), "n_test": len(te_all),
                 "test_ff_share": float((y[te_all] == 0).mean())})
for scheme, fn in [("within-game 1:1", within_game), ("global 1:1", global_11)]:
    for r in range(R_DRAWS):
        rng = np.random.default_rng(r)
        fi, ti = fn(fit_all, rng), fn(te_all, rng)
        for k, v in evaluate(fi, ti).items():
            rows.append({"scheme": scheme, "draw": r, "model": k, **v, "n_fit": len(fi), "n_test": len(ti),
                         "test_ff_share": float((y[ti] == 0).mean())})
df = pd.DataFrame(rows)
df.to_csv(D / f"draws_{COMP}.csv", index=False)
summ = df.groupby(["scheme", "model"]).agg(auc=("auc", "mean"), auc_lo=("auc", lambda s: s.quantile(0.025)),
                                            auc_hi=("auc", lambda s: s.quantile(0.975)), ba=("ba", "mean"),
                                            acc=("acc", "mean"), n_fit=("n_fit", "mean"), n_test=("n_test", "mean"),
                                            test_ff_share=("test_ff_share", "mean")).reset_index()
# share of draws where normalised P4 beats B1
piv = df[df.draw >= 0].pivot_table(index=["scheme", "draw"], columns="model", values="auc")
win = (piv.P4_norm > piv.B1).groupby(level=0).mean().rename("p4norm_beats_b1_share")
summ = summ.merge(win, left_on="scheme", right_index=True, how="left")
summ["comp"] = COMP
summ.to_csv(D / f"summary_{COMP}.csv", index=False)
yt = y[te_all]
print(f"[{COMP}] full test FF share {np.mean(yt == 0):.3f} · always-FF accuracy {np.mean(yt == 0):.3f} · always-FF AUC 0.500")
print(summ.round(3).to_string())
