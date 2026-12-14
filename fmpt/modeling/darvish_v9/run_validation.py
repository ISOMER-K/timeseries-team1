"""V0–V7: data check, C tuning, ladder preview, bank choice, RQ2 check, phase curve,
sensitivities, and config lock. Never reads test labels or test features for fitting/scoring.

Run: ts_env/bin/python -I fmpt/modeling/darvish_v9/run_validation.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BANK_DIR, C9_NAMES, COMPS, CTX_COLS, DATA, forbidden_columns, MID, N_BOOT, OUT,  # noqa: E402
                    PAIRS, RUNGS, SEED, comp_dir, game_bootstrap, shape_aligned, matrix, metrics, model,
                    sha256_file, sha256_json, shape, tune_C, uid_table)

V = OUT / "val"
V.mkdir(parents=True, exist_ok=True)
log_lines: list[str] = []


def log(s=""):
    print(s, flush=True)
    log_lines.append(str(s))


def masks(u, subset):
    m = u[subset].astype(bool).to_numpy()
    return m & (u.split == "train").to_numpy(), m & (u.split == "validation").to_numpy()


# ---------------------------------------------------------------- V0
def v0():
    log("## V0 data check")
    rows = []
    for comp, (_, sub) in COMPS.items():
        u = uid_table(comp)
        m = u[sub].astype(bool)
        mm = u[m]
        cnt = mm.groupby(["split", "pitch_class"]).size().unstack(fill_value=0)
        log(f"[{comp}] subset={sub}\n{cnt.to_string()}")
        g = {s: set(mm.game_pk[mm.split == s]) for s in ["train", "validation", "test"]}
        ov = {f"{a}&{b}": len(g[a] & g[b]) for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]}
        prior = pd.read_csv(comp_dir(comp) / "excluded_prior_test_games.csv")
        pk = "game_pk" if "game_pk" in prior.columns else prior.columns[0]
        prior_in = len(set(prior[pk]) & set(mm.game_pk))
        ctx_nan = int(mm[CTX_COLS].isna().any(axis=1).sum())
        a8 = pd.read_csv(comp_dir(comp) / "contract" / BANK_DIR["A8"] / "uid_order.csv")
        same_order = bool((a8.video_id.values == u.video_id.values).all())
        forb = {}
        for bank in BANK_DIR:
            for r in ["P1", "P2", "P3", "P4"]:
                _, cols = matrix(comp, bank, r)
                forb[f"{bank}-{r}"] = len(forbidden_columns() & set(cols))
        rows.append({"comp": comp, "subset": sub, "n": int(m.sum()),
                     **{f"games_{s}": len(g[s]) for s in g}, **{f"overlap_{k}": v for k, v in ov.items()},
                     "prior_fml_test_games_in_sample": prior_in, "context_missing_rows": ctx_nan,
                     "A8_row_order_matches_C9": same_order,
                     "forbidden_cols_in_matrices": int(sum(forb.values()))})
    # FF identical across the two comparisons (full main sets)
    us, ul = uid_table("ff_st"), uid_table("ff_sl")
    fs = us[(us.include_main == 1) & (us.pitch_class == "FF")].video_id
    fl = ul[(ul.include_main == 1) & (ul.pitch_class == "FF")].video_id
    Xs, _ = matrix("ff_st", "C9", "P4")
    Xl, _ = matrix("ff_sl", "C9", "P4")
    ia = us.reset_index().set_index("video_id").loc[sorted(fs), "index"].values
    ib = ul.reset_index().set_index("video_id").loc[sorted(fl), "index"].values
    ff_same = set(fs) == set(fl) and np.allclose(Xs[ia], Xl[ib], equal_nan=True)
    df = pd.DataFrame(rows)
    df["FF_identical_across_comparisons"] = ff_same
    df.to_csv(V / "v0_data_check.csv", index=False)
    log(df.T.to_string())
    ok = (df.filter(like="overlap_").to_numpy().sum() == 0 and df.prior_fml_test_games_in_sample.sum() == 0
          and df.forbidden_cols_in_matrices.sum() == 0 and df.A8_row_order_matches_C9.all() and ff_same)
    log(f"V0 pass: {ok}")
    assert ok, "V0 failed"


# ---------------------------------------------------------------- V1
def v1():
    log("\n## V1 C tuning (train games only, StratifiedGroupKFold 5)")
    res = []
    for comp, (_, sub) in COMPS.items():
        u = uid_table(comp)
        tr, _ = masks(u, sub)
        y = u.class_id.to_numpy()
        for bank in ["C9", "A8"]:
            for r in RUNGS[1:]:
                if bank == "A8" and r in ("B1",):
                    continue
                X, _ = matrix(comp, bank, r)
                C, s, curve = tune_C(X[tr], y[tr], u.game_pk.values[tr])
                res.append({"comp": comp, "bank": bank, "rung": r, "C": C, "cv_auc": s, "curve": curve})
                log(f"{comp} {bank} {r:6s} C={C:.4g} cv_auc={s:.3f}")
    df = pd.DataFrame(res)
    df.drop(columns="curve").to_csv(V / "v1_C.csv", index=False)
    df.to_json(V / "v1_C_curves.json", orient="records")
    return {(r.comp, r.bank, r.rung): r.C for r in df.itertuples()}


def fit_predict(comp, bank, rung, Cs, tr, ev, u):
    y = u.class_id.to_numpy()
    if rung == "B0":
        return np.full(ev.sum(), y[tr].mean())
    X, _ = matrix(comp, bank, rung)
    return model(Cs[(comp, bank, rung)]).fit(X[tr], y[tr]).predict_proba(X[ev])[:, 1]


# ---------------------------------------------------------------- V2 + V3
def v2_v3(Cs):
    log("\n## V2 ladder preview (train -> val)")
    tabs, deltas, p4 = [], [], {}
    for comp, (_, sub) in COMPS.items():
        u = uid_table(comp)
        tr, va = masks(u, sub)
        y = u.class_id.to_numpy()[va]
        preds = {r: fit_predict(comp, "C9", r, Cs, tr, va, u) for r in RUNGS}
        for r, p in preds.items():
            tabs.append({"comp": comp, "bank": "C9", "rung": r, **metrics(y, p)})
        ci, d = game_bootstrap(y, preds, u.game_pk.values[va], PAIRS)
        ci["comp"], d["comp"] = comp, comp
        deltas.append(d)
        for row in ci.itertuples():
            t = next(t for t in tabs if t["comp"] == comp and t["rung"] == row.model and t["bank"] == "C9")
            t["auc_lo"], t["auc_hi"] = row.lo, row.hi
        p4[(comp, "C9")] = preds["P4"]
        p4[(comp, "A8")] = fit_predict(comp, "A8", "P4", Cs, tr, va, u)
        tabs.append({"comp": comp, "bank": "A8", "rung": "P4", **metrics(y, p4[(comp, "A8")])})
    t = pd.DataFrame(tabs)
    t.to_csv(V / "v2_ladder_val.csv", index=False)
    pd.concat(deltas).to_csv(V / "v2_deltas_val.csv", index=False)
    log(t.round(3).to_string())
    log(pd.concat(deltas).round(3).to_string())

    log("\n## V3 bank choice (FF–ST primary, P4 val AUC; A8 only if it beats C9 by > 0.01)")
    a = t.query("comp=='ff_st' and rung=='P4'").set_index("bank").auc
    bank = "A8" if a["A8"] - a["C9"] > 0.01 else "C9"
    log(f"P4 val AUC C9={a['C9']:.3f} A8={a['A8']:.3f} -> bank={bank}")
    return bank, t


# ---------------------------------------------------------------- V4
def v4(Cs):
    log("\n## V4 RQ2 independent check (mid = phases 11–22, fixed before val)")
    out = []
    for comp, (_, sub) in COMPS.items():
        u = uid_table(comp)
        S = shape_aligned(comp, u)
        tr, va = masks(u, sub)
        y = u.class_id.to_numpy()
        fi = {n: i for i, n in enumerate(C9_NAMES)}
        feats = {f"mid_{n}": np.nanmean(S[:, MID, fi[n]], axis=1) for n in ["throw_shoulder_angle", "throw_elbow_angle"]}
        for split_name, m in [("train", tr), ("validation", va)]:
            d = u[m].assign(**{k: v[m] for k, v in feats.items()})
            # games with >= 2 pitches of each class
            cnt = d.groupby(["game_pk", "class_id"]).size().unstack(fill_value=0)
            keep = cnt[(cnt.get(0, 0) >= 2) & (cnt.get(1, 0) >= 2)].index
            dd = d[d.game_pk.isin(keep)]
            for k in feats:
                gm = dd.groupby(["game_pk", "class_id"])[k].mean().unstack()
                diff = (gm[1] - gm[0]).to_numpy()
                rng = np.random.default_rng(SEED)
                bs = [np.mean(rng.choice(diff, len(diff))) for _ in range(N_BOOT)]
                out.append({"comp": comp, "split": split_name, "feature": k, "n_games": len(diff),
                            "mean_diff_SLminusFF_deg": diff.mean(), "lo": np.percentile(bs, 2.5),
                            "hi": np.percentile(bs, 97.5), "frac_games_negative": float((diff < 0).mean())})
        # (b) 1-feature LR train -> val
        for k, v in feats.items():
            X = v[:, None]
            C = Cs[(comp, "C9", "P1")]
            p = model(C).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
            ci, _ = game_bootstrap(y[va], {k: p}, u.game_pk.values[va], [])
            out.append({"comp": comp, "split": "validation", "feature": k + " [1-feature LR]",
                        "val_auc": ci.auc[0], "lo": ci.lo[0], "hi": ci.hi[0]})
    df = pd.DataFrame(out)
    df.to_csv(V / "v4_rq2_check.csv", index=False)
    log(df.round(3).to_string())


# ---------------------------------------------------------------- V5
def phase_curve(comp, sub, C, fit_mask, eval_mask, u):
    S = shape_aligned(comp, u)
    y = u.class_id.to_numpy()
    rows = []
    for k in range(S.shape[1]):
        X = S[:, k, :]
        p = model(C).fit(X[fit_mask], y[fit_mask]).predict_proba(X[eval_mask])[:, 1]
        ci, _ = game_bootstrap(y[eval_mask], {"x": p}, u.game_pk.values[eval_mask], [], n_boot=500)
        rows.append({"comp": comp, "phase": k, "auc": ci.auc[0], "lo": ci.lo[0], "hi": ci.hi[0]})
    return pd.DataFrame(rows)


def v5(Cs):
    log("\n## V5 phase-resolved AUC (train -> val, C9 9 features per phase, C = P1's C)")
    parts = []
    for comp, (_, sub) in COMPS.items():
        u = uid_table(comp)
        tr, va = masks(u, sub)
        parts.append(phase_curve(comp, sub, Cs[(comp, "C9", "P1")], tr, va, u))
    df = pd.concat(parts)
    df.to_csv(V / "v5_phase_curve_val.csv", index=False)
    log(df.pivot(index="phase", columns="comp", values="auc").round(3).T.to_string())


# ---------------------------------------------------------------- V6
def v6(Cs, bank):
    log("\n## V6 sensitivities (each once, train -> val, P4 C reused)")
    rows = []
    comp = "ff_st"
    u = uid_table(comp)
    y = u.class_id.to_numpy()
    C4 = Cs[(comp, bank, "P4")]
    tr, va = masks(u, "include_main")
    X4, cols4 = matrix(comp, bank, "P4")

    def run(name, X, tr, va, uu=u, yy=y, C=C4, est=None):
        m = est if est is not None else model(C)
        p = m.fit(X[tr], yy[tr]).predict_proba(X[va])[:, 1]
        ci, _ = game_bootstrap(yy[va], {"x": p}, uu.game_pk.values[va], [], n_boot=1000)
        r = {"sensitivity": name, **metrics(yy[va], p), "auc_lo": ci.lo[0], "auc_hi": ci.hi[0]}
        rows.append(r)
        log(f"{name:45s} AUC={r['auc']:.3f} [{r['auc_lo']:.3f},{r['auc_hi']:.3f}] BA={r['ba']:.3f} n={r['n']}")
        return p

    p_main = run(f"main P4 [{bank}] (reference)", X4, tr, va)
    X4c9, _ = matrix(comp, "C9", "P4")
    run("C9 P4 (reference for C9-only rows below)", X4c9, tr, va, C=Cs[(comp, "C9", "P4")])
    # DTW alignment
    X3, _ = matrix(comp, "C9", "P2")
    M3 = np.load(comp_dir(comp) / "contract/matrices/X_M3.npy")
    dur = X4[:, -1:]
    Sd = shape_aligned(comp, u, "fmpt_c9_shape_dtw.npz")
    run("C9 DTW-aligned trajectory", np.hstack([M3, Sd.reshape(len(Sd), -1), dur]), tr, va, C=Cs[(comp, "C9", "P4")])
    # affine S_trainT
    aff = comp_dir(comp) / "features/sensitivity_affine_S_trainT"
    sc = pd.read_csv(aff / "fmpt_c9_scalar.csv").set_index("video_id").loc[u.video_id]
    m3cols = [f"{n}@pkh" for n in C9_NAMES] + [f"{n}@fs" for n in C9_NAMES] + [f"delta_pkh_to_fs_{n}" for n in C9_NAMES]
    Sa = shape_aligned(comp, u, "fmpt_c9_shape.npz", "features/sensitivity_affine_S_trainT").reshape(len(u), -1)
    run("C9 affine S_trainT camera correction", np.hstack([sc[m3cols].to_numpy(float), Sa, dur]), tr, va, C=Cs[(comp, "C9", "P4")])
    # slow delivery only (evaluation subset)
    slow = (u.delivery_style_proxy == "slow").to_numpy()
    rows.append({"sensitivity": "slow delivery only (eval subset of main P4)",
                 **metrics(y[va & slow], p_main[slow[va]])})
    log(f"slow-only eval AUC={rows[-1]['auc']:.3f} n={rows[-1]['n']}")
    quick = (u.delivery_style_proxy == "quick").to_numpy()
    rows.append({"sensitivity": "quick delivery only (eval subset of main P4)",
                 **metrics(y[va & quick], p_main[quick[va]])})
    # 2019–23 only
    s19 = (u.season >= 2019).to_numpy()
    run("FF–ST 2019–23 only", X4, tr & s19, va & s19)
    # HGB
    run("P4 HistGradientBoosting", X4, tr, va,
        est=HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED))
    # PKH -> BR* full window, same pitches (include_both_windows)
    d = comp_dir(comp) / "contract/matrices_C9_pkh_br"
    ub = pd.read_csv(d / "uid_order.csv")
    Xb = np.load(d / "X_M5.npy")
    both = ub.include_both_windows.astype(bool).to_numpy()
    ub2 = ub[both].set_index("video_id")
    common = [v for v in u.video_id if v in ub2.index]
    ia = u.reset_index().set_index("video_id").loc[common, "index"].values
    ib = ub.reset_index().set_index("video_id").loc[common, "index"].values
    uu = u.iloc[ia].reset_index(drop=True)
    yy = uu.class_id.to_numpy()
    trb, vab = (uu.split == "train").to_numpy(), (uu.split == "validation").to_numpy()
    run("C9 PKH->FS P4 on include_both_windows (reference)", X4c9[ia], trb, vab, uu, yy, C=Cs[(comp, "C9", "P4")])
    run("C9 PKH->BR* full window P4 (same pitches)", Xb[ib], trb, vab, uu, yy, C=Cs[(comp, "C9", "P4")])
    # FF–SL: include_sens_plant within 2019–23
    comp2 = "ff_sl"
    u2 = uid_table(comp2)
    y2 = u2.class_id.to_numpy()
    X2, _ = matrix(comp2, bank, "P4")
    plant = u2.include_sens_plant.astype(bool).to_numpy() & (u2.season >= 2019).to_numpy()
    tr2, va2 = plant & (u2.split == "train").to_numpy(), plant & (u2.split == "validation").to_numpy()
    run("FF–SL include_sens_plant (2019–23)", X2, tr2, va2, u2, y2, C=Cs[(comp2, bank, "P4")])
    pd.DataFrame(rows).to_csv(V / "v6_sensitivity_val.csv", index=False)


# ---------------------------------------------------------------- V7
def v7(Cs, bank):
    lock = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bank": bank,
        "rungs": RUNGS,
        "rung_matrix": {"P1": "M1", "P2": "M2", "P3": "M4", "P4": "M5", "B1": CTX_COLS, "P4+B1": "M5+B1"},
        # B1 (context only) has no bank; use its C9-run C
        "C": {f"{c}|{r}": Cs.get((c, bank, r), Cs[(c, "C9", r)]) for c in COMPS for r in RUNGS[1:]},
        "phase_curve_C": {c: Cs[(c, "C9", "P1")] for c in COMPS},
        "comparisons": {c: {"folder": f, "subset": s} for c, (f, s) in COMPS.items()},
        "model": "SimpleImputer(median) -> StandardScaler -> LogisticRegression(L2, class_weight=balanced)",
        "final_fit": "train+validation games; C from V1 (train-only CV)",
        "metrics": ["roc_auc (primary)", "balanced_accuracy", "f1_macro@0.5", "logloss"],
        "pairs": PAIRS, "bootstrap": {"unit": "game", "n": N_BOOT, "seed": SEED},
        "phase_curve": "per-phase C9 9-feature LR (C9 shape regardless of bank), C = C9 P1 C, fit train+val, eval test",
        "data_sha256": {f"{c}/{BANK_DIR[bank]}/X_{m}.npy": sha256_file(comp_dir(c) / "contract" / BANK_DIR[bank] / f"X_{m}.npy")
                        for c in COMPS for m in ["M1", "M2", "M4", "M5"]}
        | {f"{c}/{BANK_DIR[bank]}/uid_order.csv": sha256_file(comp_dir(c) / "contract" / BANK_DIR[bank] / "uid_order.csv") for c in COMPS}
        | {f"{c}/../features/{f}": sha256_file(comp_dir(c) / "features" / f)
           for c in COMPS for f in ["pitch_context_M0b_full.csv", "fmpt_c9_shape.npz"]},
    }
    lock["config_sha256"] = sha256_json({k: v for k, v in lock.items() if k != "locked_at_utc"})
    (OUT / "lock.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False))
    log(f"\n## V7 locked: bank={bank} sha256={lock['config_sha256'][:16]}…")


def load_Cs():
    df = pd.read_csv(V / "v1_C.csv")
    return {(r.comp, r.bank, r.rung): r.C for r in df.itertuples()}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "lock_only":
    t = pd.read_csv(V / "v2_ladder_val.csv").query("comp=='ff_st' and rung=='P4'").set_index("bank").auc
    v3_bank = "A8" if t["A8"] - t["C9"] > 0.01 else "C9"
    assert sys.argv[2] == v3_bank, f"bank must follow V3 rule ({v3_bank})"
    v7(load_Cs(), v3_bank)
elif __name__ == "__main__":
    v0()
    Cs = v1()
    bank, _ = v2_v3(Cs)
    v4(Cs)
    v5(Cs)
    v6(Cs, bank)
    v7(Cs, bank)
    (V / "validation_log.md").write_text("\n".join(log_lines))
