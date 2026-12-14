"""FF–SL on the new split (post-hoc). Plan: reports/darvish_v9/ff_sl_resplit/PLAN_experiment.md.

The split column is overridden game-by-game with ff_sl_resplit/game_assignment.csv (split_new) for every
table read through common.uid_table, so all existing helpers (matrix, game-norm pool/global mean) follow it.

Run:
  ts_env/bin/python -I fmpt/modeling/darvish_v9/run_resplit_ffsl.py val
  ts_env/bin/python -I fmpt/modeling/darvish_v9/run_resplit_ffsl.py test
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

R = common.OUT / "ff_sl_resplit"
for f in ["PLAN", "PLAN_experiment"]:
    assert hashlib.sha256((R / f"{f}.md").read_bytes()).hexdigest() == (R / f"{f}.sha256").read_text().split()[0], f
NEWMAP = pd.read_csv(R / "game_assignment.csv").set_index("game_pk").split_new.to_dict()
_orig_uid = common.uid_table


def uid_new(comp, bank="C9"):
    u = _orig_uid(comp, bank)
    u["split"] = [NEWMAP.get(g, s) for g, s in zip(u.game_pk, u.split)]
    return u


common.uid_table = uid_new  # must happen before the imports below bind the name

import numpy as np  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score  # noqa: E402

import run_extra_models as rem  # noqa: E402  (imports lightgbm before torch)
import run_game_norm as rgn  # noqa: E402
from common import (BANK_DIR, C9_NAMES, CTX_COLS, forbidden_columns, MID, N_BOOT, PAIRS, RUNGS, SEED,  # noqa: E402
                    comp_dir, game_bootstrap, matrix, metrics, model, sha256_json, shape_aligned, tune_C)
from run_validation import phase_curve  # noqa: E402

assert rgn.uid_table is uid_new and rem.uid_table is uid_new
COMP, SUB = "ff_sl", "include_main_same_season"
V, T = R / "val", R / "test"
log = []


def say(s=""):
    print(s, flush=True)
    log.append(str(s))


def setup(bank):
    u = uid_new(COMP, bank)
    m = u[SUB].astype(bool).to_numpy()
    return dict(u=u, y=u.class_id.to_numpy(), g=u.game_pk.to_numpy(), season=u.season.to_numpy(),
                tr=m & (u.split == "train").to_numpy(), va=m & (u.split == "validation").to_numpy(),
                te=m & (u.split == "test").to_numpy())


def lp(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def levels(y, s, g, season):
    def strat(key):
        num = den = 0
        for k in np.unique(key):
            m = key == k
            if len(np.unique(y[m])) == 2:
                num += roc_auc_score(y[m], s[m]) * m.sum()
                den += m.sum()
        return num / den
    return {"pooled": roc_auc_score(y, s), "season_stratified": strat(season), "within_game": strat(g)}


def ladder_preds(d, bank, C, fit, ev, norm_means=None):
    y = d["y"]
    out = {"B0": np.full(ev.sum(), y[fit].mean())}
    for r in RUNGS[1:]:
        if norm_means is None:
            X, _ = matrix(COMP, bank, r)
        else:
            X = rgn.norm_matrix(COMP, r, norm_means)
        out[r] = model(C[r]).fit(X[fit], y[fit]).predict_proba(X[ev])[:, 1]
    return out


def score_block(d, preds, ev, arm):
    y, g = d["y"][ev], d["g"][ev]
    tab = [{"arm": arm, "rung": r, **metrics(y, p)} for r, p in preds.items()]
    ci, dd = game_bootstrap(y, preds, g, PAIRS)
    for row in ci.itertuples():
        t = next(t for t in tab if t["rung"] == row.model)
        t["auc_lo"], t["auc_hi"] = row.lo, row.hi
    dd["arm"] = arm
    lev = {"arm": arm, **levels(y, lp(preds["P4"]), g, d["season"][ev])}
    return tab, dd, lev


# ---------------------------------------------------------------- validation
def run_val():
    if (T / "STARTED").exists():
        sys.exit("resplit test already started; validation/lock frozen.")
    V.mkdir(parents=True, exist_ok=True)
    d = setup("C9")
    u = d["u"]
    # V0
    gsets = {s: set(u.game_pk[u[SUB].astype(bool) & (u.split == s)]) for s in ["train", "validation", "test"]}
    ov = sum(len(gsets[a] & gsets[b]) for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")])
    prior = pd.read_csv(comp_dir(COMP) / "excluded_prior_test_games.csv").game_pk
    forb = sum(len(forbidden_columns() & set(matrix(COMP, b, r)[1])) for b in BANK_DIR for r in ["P1", "P2", "P3", "P4"])
    cnt = u[u[SUB].astype(bool)].groupby(["split", "pitch_class"]).size().unstack()
    say("## V0\n" + cnt.to_string() + f"\noverlap {ov} · prior FML games {len(set(prior) & set().union(*gsets.values()))} · forbidden cols {forb}")
    assert ov == 0 and forb == 0 and not (set(prior) & set().union(*gsets.values()))
    # V1
    Cs, rows = {}, []
    for bank in ["C9", "A8"]:
        for r in RUNGS[1:]:
            if bank == "A8" and r == "B1":
                continue
            X, _ = matrix(COMP, bank, r)
            C, s, _ = tune_C(X[d["tr"]], d["y"][d["tr"]], d["g"][d["tr"]])
            Cs[(bank, r)] = C
            rows.append({"bank": bank, "rung": r, "C": C, "cv_auc": s})
    pd.DataFrame(rows).to_csv(V / "v1_C.csv", index=False)
    say("## V1\n" + pd.DataFrame(rows).round(3).to_string())
    # V2 + V3
    C9 = {r: Cs.get(("C9", r)) for r in RUNGS[1:]}
    preds = ladder_preds(d, "C9", C9, d["tr"], d["va"])
    tab, dd, lev = score_block(d, preds, d["va"], "original_C9")
    XA, _ = matrix(COMP, "A8", "P4")
    pa = model(Cs[("A8", "P4")]).fit(XA[d["tr"]], d["y"][d["tr"]]).predict_proba(XA[d["va"]])[:, 1]
    a8 = roc_auc_score(d["y"][d["va"]], pa)
    c9 = next(t["auc"] for t in tab if t["rung"] == "P4")
    bank = "A8" if a8 - c9 > 0.01 else "C9"
    pd.DataFrame(tab).to_csv(V / "v2_ladder_C9.csv", index=False)
    dd.to_csv(V / "v2_deltas_C9.csv", index=False)
    say("## V2 (C9)\n" + pd.DataFrame(tab)[["rung", "auc", "auc_lo", "auc_hi", "ba"]].round(3).to_string())
    say(f"## V3 P4 val AUC C9 {c9:.3f} · A8 {a8:.3f} → bank {bank}")
    Cb = {r: Cs.get((bank, r), Cs[("C9", r)]) for r in RUNGS[1:]}
    db = setup(bank)
    if bank != "C9":
        preds = ladder_preds(db, bank, Cb, db["tr"], db["va"])
        tab, dd, lev = score_block(db, preds, db["va"], f"original_{bank}")
    pd.DataFrame(tab).to_csv(V / "v2_ladder_bank.csv", index=False)
    # V4
    S = shape_aligned(COMP, u)
    fi = {n: i for i, n in enumerate(C9_NAMES)}
    feats = {f"mid_{n}": np.nanmean(S[:, MID, fi[n]], 1) for n in ["throw_shoulder_angle", "throw_elbow_angle"]}
    v4 = []
    for sp, m in [("train", d["tr"]), ("validation", d["va"])]:
        x = u[m].assign(**{k: v[m] for k, v in feats.items()})
        c = x.groupby(["game_pk", "class_id"]).size().unstack(fill_value=0)
        keep = c[(c.get(0, 0) >= 2) & (c.get(1, 0) >= 2)].index
        for k in feats:
            gm = x[x.game_pk.isin(keep)].groupby(["game_pk", "class_id"])[k].mean().unstack()
            diff = (gm[1] - gm[0]).to_numpy()
            rng = np.random.default_rng(SEED)
            bs = [np.mean(rng.choice(diff, len(diff))) for _ in range(N_BOOT)]
            v4.append({"split": sp, "feature": k, "n_games": len(diff), "diff_deg": diff.mean(),
                       "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    for k, v in feats.items():
        p = model(Cs[("C9", "P1")]).fit(v[d["tr"], None], d["y"][d["tr"]]).predict_proba(v[d["va"], None])[:, 1]
        v4.append({"split": "validation", "feature": k + " [1-feature LR]", "val_auc": roc_auc_score(d["y"][d["va"]], p)})
    pd.DataFrame(v4).to_csv(V / "v4_rq2_check.csv", index=False)
    say("## V4\n" + pd.DataFrame(v4).round(3).to_string())
    # V5
    pc = phase_curve(COMP, SUB, Cs[("C9", "P1")], d["tr"], d["va"], u)
    pc.to_csv(V / "v5_phase_curve_val.csv", index=False)
    say("## V5 max phase AUC %.3f at phase %d" % (pc.auc.max(), pc.phase[pc.auc.idxmax()]))
    # V6
    sens = []
    yv = d["y"][d["va"]]

    def add(name, p, yy=yv):
        sens.append({"sensitivity": name, **metrics(yy, p)})
    X4c, _ = matrix(COMP, "C9", "P4")
    M3 = np.load(comp_dir(COMP) / "contract/matrices/X_M3.npy")
    Sd = shape_aligned(COMP, u, "fmpt_c9_shape_dtw.npz")
    Xd = np.hstack([M3, Sd.reshape(len(Sd), -1), X4c[:, -1:]])
    add("C9 P4 (reference)", model(Cs[("C9", "P4")]).fit(X4c[d["tr"]], d["y"][d["tr"]]).predict_proba(X4c[d["va"]])[:, 1])
    add("C9 DTW", model(Cs[("C9", "P4")]).fit(Xd[d["tr"]], d["y"][d["tr"]]).predict_proba(Xd[d["va"]])[:, 1])
    br = comp_dir(COMP) / "contract/matrices_C9_pkh_br"
    ub = pd.read_csv(br / "uid_order.csv")
    Xb = np.load(br / "X_M5.npy")
    pos = pd.Series(np.arange(len(ub)), index=ub.video_id)
    both = u[SUB].astype(bool).to_numpy() & u.include_both_windows.astype(bool).to_numpy()
    trb, vab = both & d["tr"], both & d["va"]
    Xbb = np.full((len(u), Xb.shape[1]), np.nan)
    ok = u.video_id.isin(pos.index).to_numpy()
    Xbb[ok] = Xb[pos.loc[u.video_id[ok]].to_numpy()]
    add("C9 PKH->FS P4, both-window pitches (reference)",
        model(Cs[("C9", "P4")]).fit(X4c[trb], d["y"][trb]).predict_proba(X4c[vab])[:, 1], d["y"][vab])
    add("C9 PKH->BR* P4, same pitches",
        model(Cs[("C9", "P4")]).fit(Xbb[trb], d["y"][trb]).predict_proba(Xbb[vab])[:, 1], d["y"][vab])
    X4b, _ = matrix(COMP, bank, "P4")
    plant = u.include_sens_plant.astype(bool).to_numpy() & (u.season >= 2019).to_numpy()
    trp = plant & (u.split == "train").to_numpy()
    vap = plant & (u.split == "validation").to_numpy()
    add(f"{bank} P4 include_sens_plant", model(Cb["P4"]).fit(X4b[trp], d["y"][trp]).predict_proba(X4b[vap])[:, 1], d["y"][vap])
    pb = model(Cb["P4"]).fit(X4b[d["tr"]], d["y"][d["tr"]]).predict_proba(X4b[d["va"]])[:, 1]
    slow = (u.delivery_style_proxy == "slow").to_numpy()[d["va"]]
    add(f"{bank} P4 slow delivery only (eval subset)", pb[slow], yv[slow])
    lg_p, lg_s, _ = rem.lgbm_tune(X4b, d["y"], d["g"], d["tr"])
    add(f"{bank} P4 LightGBM", rem.LGBMClassifier(**rem.LGBM_FIXED, **lg_p).fit(X4b[d["tr"]], d["y"][d["tr"]]).predict_proba(X4b[d["va"]])[:, 1])
    pd.DataFrame(sens).to_csv(V / "v6_sensitivity_val.csv", index=False)
    say("## V6\n" + pd.DataFrame(sens)[["sensitivity", "auc", "ba", "n"]].round(3).to_string())
    # normalised arm (bank from V3)
    rgn.BANK = bank
    nm = rgn.game_means("all")
    Cn = {"B1": Cb["B1"]}
    for r in ["P1", "P2", "P3", "P4", "P4+B1"]:
        X = rgn.norm_matrix(COMP, r, nm)
        Cn[r], _, _ = tune_C(X[db["tr"]], db["y"][db["tr"]], db["g"][db["tr"]])
    pn = ladder_preds(db, bank, Cn, db["tr"], db["va"], nm)
    tabn, ddn, levn = score_block(db, pn, db["va"], f"normalised_{bank}")
    pd.DataFrame(tabn).to_csv(V / "v2_ladder_normalised.csv", index=False)
    pd.DataFrame([lev, levn]).to_csv(V / "val_levels.csv", index=False)
    say("## normalised (val)\n" + pd.DataFrame(tabn)[["rung", "auc", "auc_lo", "auc_hi", "ba"]].round(3).to_string())
    say(pd.DataFrame([lev, levn]).round(3).to_string())
    # V7
    lock = {"locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "split_plan_sha256": (R / "PLAN.sha256").read_text().split()[0],
            "experiment_plan_sha256": (R / "PLAN_experiment.sha256").read_text().split()[0],
            "comparison": COMP, "subset": SUB, "bank": bank, "C_original": Cb, "C_normalised": Cn,
            "phase_curve_C": Cs[("C9", "P1")], "norm": {"k": rgn.K, "pool": "FF+ST+SL include_main per game",
                                                       "global_mean": "new-split train games"},
            "pairs": PAIRS, "bootstrap": {"unit": "game", "n": N_BOOT, "seed": SEED},
            "data_sha256": {p: common.sha256_file(comp_dir(COMP) / "contract" / BANK_DIR[bank] / p)
                            for p in ["X_M1.npy", "X_M2.npy", "X_M4.npy", "X_M5.npy", "uid_order.csv"]}
            | {"game_assignment.csv": common.sha256_file(R / "game_assignment.csv")}}
    lock["config_sha256"] = sha256_json({k: v for k, v in lock.items() if k != "locked_at_utc"})
    (R / "lock_resplit.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False))
    say(f"## V7 locked bank={bank} sha={lock['config_sha256'][:16]}")
    (V / "validation_log.md").write_text("\n".join(log))


# ---------------------------------------------------------------- test
def run_test():
    if (T / "STARTED").exists():
        sys.exit("resplit test already started once; refusing to rerun.")
    lock = json.loads((R / "lock_resplit.json").read_text())
    assert sha256_json({k: v for k, v in lock.items() if k not in ("locked_at_utc", "config_sha256")}) == lock["config_sha256"]
    bank = lock["bank"]
    for p, h in lock["data_sha256"].items():
        f = R / p if p == "game_assignment.csv" else comp_dir(COMP) / "contract" / BANK_DIR[bank] / p
        assert common.sha256_file(f) == h, p
    T.mkdir(parents=True, exist_ok=True)
    with open(T / "STARTED", "x") as f:
        f.write(lock["config_sha256"] + "\n")
    d = setup(bank)
    fit, te = d["tr"] | d["va"], d["te"]
    y, g = d["y"][te], d["g"][te]
    po = ladder_preds(d, bank, lock["C_original"], fit, te)
    rgn.BANK = bank
    pn = ladder_preds(d, bank, lock["C_normalised"], fit, te, rgn.game_means("all"))
    to, do, lo = score_block(d, po, te, "original")
    tn, dn, ln = score_block(d, pn, te, "normalised")
    pd.DataFrame(to + tn).to_csv(T / "test_ladder.csv", index=False)
    pd.concat([do, dn]).to_csv(T / "test_deltas.csv", index=False)
    pd.DataFrame([lo, ln]).to_csv(T / "test_levels.csv", index=False)
    both = {f"{r}_orig": po[r] for r in RUNGS[1:]} | {f"{r}_norm": pn[r] for r in RUNGS[1:]}
    _, dv = game_bootstrap(y, both, g, [(f"{r}_norm", f"{r}_orig") for r in ["P1", "P2", "P3", "P4", "P4+B1"]]
                           + [("P4_norm", "B1_orig"), ("P4_orig", "B1_orig")])
    dv.to_csv(T / "test_norm_vs_original.csv", index=False)
    cms = []
    for arm, pp in [("original", po["P4"]), ("normalised", pn["P4"])]:
        cm = confusion_matrix(y, (pp >= 0.5).astype(int), labels=[0, 1])
        cms.append({"arm": arm, "tn": cm[0, 0], "fp": cm[0, 1], "fn": cm[1, 0], "tp": cm[1, 1]})
    pd.DataFrame(cms).to_csv(T / "test_confusion_P4.csv", index=False)
    dc = setup("C9")
    phase_curve(COMP, SUB, lock["phase_curve_C"], dc["tr"] | dc["va"], dc["te"], dc["u"]).to_csv(T / "phase_curve_test.csv", index=False)
    pr = d["u"].loc[te, ["video_id", "game_pk", "class_id", "season"]].copy()
    for r in RUNGS:
        pr[f"p_{r}_orig"], pr[f"p_{r}_norm"] = po[r], pn[r]
    pr.to_csv(T / "predictions_test.csv", index=False)
    (T / "DONE").write_text(lock["config_sha256"] + "\n")
    print(pd.DataFrame(to + tn)[["arm", "rung", "auc", "auc_lo", "auc_hi", "ba"]].round(3).to_string())
    print(pd.concat([do, dn])[["arm", "a", "b", "delta_auc", "lo", "hi"]].round(3).to_string())
    print(pd.DataFrame([lo, ln]).round(3).to_string())
    print(dv.round(3).to_string())
    print(pd.DataFrame(cms).to_string())


if __name__ == "__main__":
    {"val": run_val, "test": run_test}[sys.argv[1]]()
