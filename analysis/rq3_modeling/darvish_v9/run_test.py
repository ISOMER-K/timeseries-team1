"""Final test (run ONCE after V7). Reads lock.json, verifies hashes, refits on train+val, scores test.

Run: ts_env/bin/python -I analysis/rq3_modeling/darvish_v9/run_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BANK_DIR, COMPS, OUT, PAIRS, RUNGS, comp_dir, game_bootstrap, matrix,  # noqa: E402
                    metrics, model, sha256_file, sha256_json, uid_table)
from run_validation import phase_curve  # noqa: E402

T = OUT / "test"
if (T / "STARTED").exists():
    sys.exit("test already started once (reports/darvish_v9/test/STARTED). Refusing to rerun.")
T.mkdir(parents=True, exist_ok=True)

lock = json.loads((OUT / "lock.json").read_text())
h = sha256_json({k: v for k, v in lock.items() if k not in ("locked_at_utc", "config_sha256")})
assert h == lock["config_sha256"], "lock.json was edited after locking"
for rel, sha in lock["data_sha256"].items():
    c, rest = rel.split("/", 1)
    assert sha256_file(comp_dir(c) / "contract" / rest) == sha, f"data changed: {rel}"
(T / "STARTED").write_text(f"config_sha256={lock['config_sha256']}\n")
bank = lock["bank"]
C = {tuple(k.split("|")): v for k, v in lock["C"].items()}

tabs, deltas, preds_all, cms, per_game, coefs, curves = [], [], [], [], [], [], []
for comp, (_, sub) in COMPS.items():
    u = uid_table(comp, bank)
    m = u[sub].astype(bool).to_numpy()
    fit = m & u.split.isin(["train", "validation"]).to_numpy()
    te = m & (u.split == "test").to_numpy()
    y = u.class_id.to_numpy()
    yt = y[te]
    preds = {}
    for r in RUNGS:
        if r == "B0":
            preds[r] = np.full(te.sum(), y[fit].mean())
            continue
        X, cols = matrix(comp, bank, r)
        mdl = model(C[(comp, r)]).fit(X[fit], y[fit])
        preds[r] = mdl.predict_proba(X[te])[:, 1]
        if r in ("P1", "P2", "B1"):
            lr = mdl[-1]
            coefs.append(pd.DataFrame({"comp": comp, "rung": r, "feature": cols, "coef_std": lr.coef_[0]}))
    for r, p in preds.items():
        tabs.append({"comp": comp, "rung": r, **metrics(yt, p)})
        cm = confusion_matrix(yt, (p >= 0.5).astype(int), labels=[0, 1])
        cms.append({"comp": comp, "rung": r, "tn": cm[0, 0], "fp": cm[0, 1], "fn": cm[1, 0], "tp": cm[1, 1]})
    g = u.game_pk.values[te]
    ci, d = game_bootstrap(yt, preds, g, PAIRS)
    ci["comp"], d["comp"] = comp, comp
    for row in ci.itertuples():
        t = next(t for t in tabs if t["comp"] == comp and t["rung"] == row.model)
        t["auc_lo"], t["auc_hi"] = row.lo, row.hi
    deltas.append(d)
    pr = u.loc[te, ["video_id", "game_pk", "pitch_class", "class_id", "season", "delivery_style_proxy"]].copy()
    for r, p in preds.items():
        pr[f"p_{r}"] = p
    pr["comp"] = comp
    preds_all.append(pr)
    for gk, gg in pr.groupby("game_pk"):
        if gg.class_id.nunique() == 2:
            per_game.append({"comp": comp, "game_pk": gk, "n": len(gg),
                             **{f"auc_{r}": roc_auc_score(gg.class_id, gg[f"p_{r}"]) for r in ["B1", "P2", "P4"]}})
    # delivery check (pre-registered): P4 on slow / quick test pitches
    for dstyle in ["slow", "quick"]:
        s = (pr.delivery_style_proxy == dstyle).to_numpy()
        tabs.append({"comp": comp, "rung": f"P4 [{dstyle} only]", **metrics(yt[s], preds["P4"][s])})
    curves.append(phase_curve(comp, sub, lock["phase_curve_C"][comp], fit, te, u))

pd.DataFrame(tabs).to_csv(T / "ladder_test.csv", index=False)
pd.concat(deltas).to_csv(T / "deltas_test.csv", index=False)
pd.concat(preds_all).to_csv(T / "predictions_test.csv", index=False)
pd.DataFrame(cms).to_csv(T / "confusion_test.csv", index=False)
pd.DataFrame(per_game).to_csv(T / "per_game_auc_test.csv", index=False)
pd.concat(coefs).to_csv(T / "coefficients_final.csv", index=False)
pd.concat(curves).to_csv(T / "phase_curve_test.csv", index=False)
(T / "DONE").write_text(f"config_sha256={lock['config_sha256']}\n")
print(pd.DataFrame(tabs).round(3).to_string())
print(pd.concat(deltas).round(3).to_string())
