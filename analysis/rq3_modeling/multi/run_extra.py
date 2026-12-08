"""PLAN E for all six comparisons: T0 (timing only), S0 (season only), H1 (previous pitch in the
at-bat), B1+H1, P4+B1+H1, and the ball-count ablation (B1−cnt, cnt: validation only).
B1 / P4 / P4+B1 reuse the locked C of each comparison (Darvish: game_norm / ff_sl_resplit locks;
new: multi_v3/<comp>/core/lock.json), so the reference rows equal the locked results.

  ts_env/bin/python -I analysis/rq3_modeling/multi/run_extra.py <comp> val|test
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import OUT as DOUT, game_bootstrap, metrics, model, sha256_json, tune_C  # noqa: E402

COMP, STAGE = sys.argv[1], sys.argv[2]
assert COMP in D.SPECS and STAGE in ("val", "test")
O = D.OUT / COMP / "extra"
O.mkdir(parents=True, exist_ok=True)
NEWR = ["T0", "S0", "H1", "B1+H1", "P4+B1+H1"]
VAL_ONLY = ["B1-cnt", "cnt"]
REF = ["B1", "P4", "P4+B1"]
PAIRS = [("B1+H1", "B1"), ("P4+B1+H1", "P4+B1"), ("P4", "T0"), ("P4", "S0"), ("H1", "B0")]


def ref_C():
    if COMP == "darvish_ff_st":
        c = json.loads((DOUT / "game_norm/lock_norm.json").read_text())["settings"]["ff_st"]["C"]
    elif COMP == "darvish_ff_sl":
        c = json.loads((DOUT / "ff_sl_resplit/lock_resplit.json").read_text())["C_normalised"]
    else:
        c = json.loads((D.OUT / COMP / "core/lock.json").read_text())["C_norm"]
    return {r: float(c[r]) for r in REF}


def preds(d, C, rungs, fit, ev):
    y = d.y
    p = {"B0": np.full(ev.sum(), y[fit].mean())}
    for r in rungs:
        X = d.X(r, True)
        p[r] = model(C[r]).fit(X[fit], y[fit]).predict_proba(X[ev])[:, 1]
    return p


def table(y, g, p):
    tab = [{"comp": COMP, "model": k, **metrics(y, v)} for k, v in p.items()]
    ci, dd = game_bootstrap(y, p, g, [q for q in PAIRS if q[0] in p and q[1] in p])
    for r in ci.itertuples():
        t = next(t for t in tab if t["model"] == r.model)
        t["auc_lo"], t["auc_hi"] = r.lo, r.hi
    dd["comp"] = COMP
    return pd.DataFrame(tab), dd


def run_val():
    if (O / "test/STARTED").exists():
        sys.exit("test already started; settings frozen.")
    d = D.load(COMP)
    y, g, tr, va = d.y, d.g, d.tr, d.va
    C, cv = ref_C(), {}
    for r in NEWR + VAL_ONLY:
        C[r], cv[r], _ = tune_C(d.X(r)[tr], y[tr], g[tr])
    t, dd = table(y[va], g[va], preds(d, C, REF + NEWR + VAL_ONLY, tr, va))
    t.to_csv(O / "val.csv", index=False)
    dd.to_csv(O / "val_deltas.csv", index=False)
    _, dc = game_bootstrap(y[va], {k: preds(d, C, ["B1", "B1-cnt", "cnt"], tr, va)[k] for k in ["B1", "B1-cnt", "cnt"]},
                           g[va], [("B1", "B1-cnt"), ("cnt", "B1-cnt")])
    dc["comp"] = COMP
    dc.to_csv(O / "val_count_ablation.csv", index=False)
    h1 = pd.crosstab(d.u.prev_pitch[tr], d.u.pitch_class[tr])
    h1.to_csv(O / "train_prev_pitch_by_class.csv")
    lock = {"locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "plan_sha256": (D.OUT / "PLAN.sha256").read_text().split()[0], "comp": COMP, "C": C, "cv_auc": cv,
            "h1_categories": D.H1_CATS, "seasons_train": sorted(int(s) for s in d.u.season[tr].unique())}
    lock["config_sha256"] = sha256_json({k: v for k, v in lock.items() if k != "locked_at_utc"})
    (O / "lock.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False, default=float))
    print(t[["model", "auc", "auc_lo", "auc_hi"]].round(3).to_string())
    print(dc.round(3).to_string())


def run_test():
    T = O / "test"
    if (T / "STARTED").exists():
        sys.exit("test already started once; refusing to rerun.")
    lock = json.loads((O / "lock.json").read_text())
    assert sha256_json({k: v for k, v in lock.items() if k not in ("locked_at_utc", "config_sha256")}) == lock["config_sha256"]
    T.mkdir(exist_ok=True)
    with open(T / "STARTED", "x") as f:
        f.write(lock["config_sha256"] + "\n")
    d = D.load(COMP)
    fit, te = d.tr | d.va, d.te
    p = preds(d, lock["C"], REF + NEWR, fit, te)
    t, dd = table(d.y[te], d.g[te], p)
    t.to_csv(T / "test.csv", index=False)
    dd.to_csv(T / "deltas.csv", index=False)
    pr = d.u.loc[te, ["video_id", "game_pk", "season", "class_id", "prev_pitch"]].copy()
    for k, v in p.items():
        pr[f"p_{k}"] = v
    pr.to_csv(T / "predictions.csv", index=False)
    (T / "DONE").write_text(lock["config_sha256"] + "\n")
    print(t[["model", "auc", "auc_lo", "auc_hi"]].round(3).to_string())
    print(dd.round(3).to_string())


if __name__ == "__main__":
    {"val": run_val, "test": run_test}[STAGE]()
