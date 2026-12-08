"""Exploratory diagnosis: why does FF vs SL (slider) fail on test while FF vs ST works?

Does NOT change any locked result. Uses the locked LR settings (bank A8, lock.json C) only to
recompute validation predictions (train -> val) and reads the saved test predictions.
Output: analysis/rq3_modeling/reports/darvish_v9/sl_diagnosis/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COMPS, OUT, comp_dir, matrix, model, shape_aligned, uid_table  # noqa: E402

D = OUT / "sl_diagnosis"
D.mkdir(parents=True, exist_ok=True)
lock = json.loads((OUT / "lock.json").read_text())
BANK = lock["bank"]
log = []


def say(s=""):
    print(s)
    log.append(str(s))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def within_game_auc(y, s, g):
    """n-weighted mean AUC over games that contain both classes."""
    num = den = 0
    k = 0
    for gg in np.unique(g):
        m = g == gg
        if len(np.unique(y[m])) == 2:
            num += roc_auc_score(y[m], s[m]) * m.sum()
            den += m.sum()
            k += 1
    return num / den if den else np.nan, k


def centred_auc(y, s, g):
    """Label-free game centring: subtract each game's mean score, then pooled AUC."""
    sc = s.copy()
    for gg in np.unique(g):
        m = g == gg
        sc[m] = s[m] - s[m].mean()
    return roc_auc_score(y, sc)


# ------------------------------------------------------------------ data per comparison
data = {}
testp = pd.read_csv(OUT / "test/predictions_test.csv")
for comp, (_, sub) in COMPS.items():
    u = uid_table(comp, BANK)
    m = u[sub].astype(bool).to_numpy()
    y = u.class_id.to_numpy()
    tr = m & (u.split == "train").to_numpy()
    va = m & (u.split == "validation").to_numpy()
    te = m & (u.split == "test").to_numpy()
    scal = pd.read_csv(comp_dir(comp) / "features/fmpt_c9_scalar.csv",
                       usecols=["video_id", "fs_method", "qc_fs_ankle_height", "qc_shape_valid_frac", "d_fs_br_ms"])
    u = u.merge(scal, on="video_id", how="left", validate="one_to_one")
    # validation predictions with locked C (train -> val), test predictions from the locked run
    preds = {"validation": {}, "test": {}}
    for r in ["B1", "P4"]:
        X, _ = matrix(comp, BANK, r)
        preds["validation"][r] = model(lock["C"][f"{comp}|{r}"]).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        tp = testp[testp.comp == comp].set_index("video_id").loc[u.video_id[te], f"p_{r}"].to_numpy()
        preds["test"][r] = tp
    data[comp] = dict(u=u, y=y, tr=tr, va=va, te=te, preds=preds)

# ------------------------------------------------------------------ D1 composition
say("## D1 split composition")
rows = []
for comp, d in data.items():
    u = d["u"]
    for sp, msk in [("train", d["tr"]), ("validation", d["va"]), ("test", d["te"])]:
        x = u[msk]
        gc = x.groupby("game_pk").class_id.agg(["size", "mean"])
        rows.append({"comp": comp, "split": sp, "games": len(gc), "pitches": len(x),
                     "slider_share": x.class_id.mean(),
                     "games_both_classes": int(((gc["mean"] > 0) & (gc["mean"] < 1)).sum()),
                     "games_one_class": int(((gc["mean"] == 0) | (gc["mean"] == 1)).sum()),
                     "pitches_in_one_class_games": int(gc.loc[(gc["mean"] == 0) | (gc["mean"] == 1), "size"].sum()),
                     "quick_share": (x.delivery_style_proxy == "quick").mean(),
                     **{f"season_{s}": int((x.season == s).sum()) for s in range(2019, 2024)}})
comp_df = pd.DataFrame(rows)
comp_df.to_csv(D / "d1_composition.csv", index=False)
say(comp_df.round(3).to_string())

# ------------------------------------------------------------------ D2 pooled vs within-game vs centred
say("\n## D2 pooled vs within-game AUC (LR, locked C)")
rows = []
for comp, d in data.items():
    for sp, msk in [("validation", d["va"]), ("test", d["te"])]:
        y, g = d["y"][msk], d["u"].game_pk.to_numpy()[msk]
        for r in ["B1", "P4"]:
            s = logit(d["preds"][sp][r])
            w, k = within_game_auc(y, s, g)
            # share of score variance that is between games
            gm = pd.Series(s).groupby(g).transform("mean").to_numpy()
            rows.append({"comp": comp, "split": sp, "rung": r, "pooled_auc": roc_auc_score(y, s),
                         "within_game_auc": w, "games_used": k, "game_centred_auc": centred_auc(y, s, g),
                         "between_game_var_share": np.var(gm) / np.var(s)})
d2 = pd.DataFrame(rows)
d2.to_csv(D / "d2_pooled_vs_within.csv", index=False)
say(d2.round(3).to_string())

# ------------------------------------------------------------------ D3 game-level confounding
say("\n## D3 game-level: slider share vs mean P4 score per game")
rows, game_rows = [], []
for comp, d in data.items():
    for sp, msk in [("validation", d["va"]), ("test", d["te"])]:
        y, g = d["y"][msk], d["u"].game_pk.to_numpy()[msk]
        s = logit(d["preds"][sp]["P4"])
        gdf = pd.DataFrame({"g": g, "y": y, "s": s}).groupby("g").agg(n=("y", "size"), share=("y", "mean"),
                                                                       score=("s", "mean"))
        gdf["comp"], gdf["split"] = comp, sp
        game_rows.append(gdf.reset_index())
        rho, p = spearmanr(gdf.share, gdf.score)
        # score shift for FF pitches by game: are FF in some games scored as slider-like?
        ff = pd.DataFrame({"g": g, "y": y, "s": s}).query("y == 0").groupby("g").s.mean()
        rows.append({"comp": comp, "split": sp, "spearman_share_vs_score": rho, "p": p,
                     "sd_of_game_mean_score": gdf.score.std(), "sd_of_FF_game_mean_score": ff.std()})
d3 = pd.DataFrame(rows)
d3.to_csv(D / "d3_game_level.csv", index=False)
pd.concat(game_rows).to_csv(D / "d3_games.csv", index=False)
say(d3.round(3).to_string())

# ------------------------------------------------------------------ D4 effect stability across splits
say("\n## D4 effect stability: within-game standardized difference (SL−FF) per feature, train vs val vs test")
rows = []
for comp, d in data.items():
    u, y = d["u"], d["y"]
    X2, cols2 = matrix(comp, BANK, "P2")
    S = shape_aligned(comp, u, "A8_pkh_fs_shape.npz", "features/variants")
    fn = list(np.load(comp_dir(comp) / "features/variants/A8_pkh_fs_shape.npz", allow_pickle=True)["feature_names"])
    mid = np.nanmean(S[:, 11:23, :], axis=1)
    F = np.hstack([X2, mid])
    names = cols2 + [f"mid_{n}" for n in fn]
    sd = np.nanstd(F[d["tr"]], axis=0)
    eff = {}
    for sp, msk in [("train", d["tr"]), ("validation", d["va"]), ("test", d["te"])]:
        df = pd.DataFrame(F[msk], columns=names)
        df["g"], df["y"] = u.game_pk.to_numpy()[msk], y[msk]
        gm = df.groupby(["g", "y"])[names].mean().unstack("y")
        diffs = []
        for n in names:
            dd = (gm[(n, 1)] - gm[(n, 0)]).dropna()
            diffs.append(dd.mean())
        eff[sp] = np.array(diffs) / sd
    for i, n in enumerate(names):
        rows.append({"comp": comp, "feature": n, **{f"d_{k}": v[i] for k, v in eff.items()}})
    r_tv = np.corrcoef(eff["train"], eff["validation"])[0, 1]
    r_tt = np.corrcoef(eff["train"], eff["test"])[0, 1]
    agree_v = np.mean(np.sign(eff["train"]) == np.sign(eff["validation"]))
    agree_t = np.mean(np.sign(eff["train"]) == np.sign(eff["test"]))
    say(f"[{comp}] effect-vector corr train~val {r_tv:.2f} · train~test {r_tt:.2f} · "
        f"sign agreement train/val {agree_v:.0%} · train/test {agree_t:.0%} · features {len(names)}")
d4 = pd.DataFrame(rows)
d4.to_csv(D / "d4_effect_stability.csv", index=False)

# ------------------------------------------------------------------ D5 extraction artefacts
say("\n## D5 extraction / QC variables (not model inputs) by class and split")
rows = []
for comp, d in data.items():
    u = d["u"]
    for sp, msk in [("train", d["tr"]), ("validation", d["va"]), ("test", d["te"])]:
        x = u[msk]
        for cls, xx in x.groupby("class_id"):
            rows.append({"comp": comp, "split": sp, "class": "FF" if cls == 0 else "SL/ST", "n": len(xx),
                         "ankle_height_med": xx.qc_fs_ankle_height.median(),
                         "valid_frac_med": xx.qc_shape_valid_frac.median(),
                         "fs_br_ms_med": xx.d_fs_br_ms.median(),
                         "fs_method_default_share": (xx.fs_method == xx.fs_method.mode().iloc[0]).mean()})
d5 = pd.DataFrame(rows)
d5.to_csv(D / "d5_extraction.csv", index=False)
say(d5.round(3).to_string())
# does the P4 score track ankle height within class? (artefact learning)
for comp, d in data.items():
    for sp, msk in [("validation", d["va"]), ("test", d["te"])]:
        x = d["u"][msk].assign(s=logit(d["preds"][sp]["P4"]))
        for cls, xx in x.groupby("class_id"):
            rho, _ = spearmanr(xx.s, xx.qc_fs_ankle_height, nan_policy="omit")
            say(f"[{comp} {sp} class {cls}] spearman(P4 score, FS ankle height) = {rho:.2f}")

# ------------------------------------------------------------------ D6 context
say("\n## D6 context: slider share by count, and impossible pre-pitch counts")
rows = []
for comp, d in data.items():
    u = d["u"]
    m = d["tr"] | d["va"] | d["te"]
    x = u[m]
    say(f"[{comp}] max balls by class {x.groupby('class_id').balls.max().to_dict()} · "
        f"max strikes {x.groupby('class_id').strikes.max().to_dict()}")
    for sp, msk in [("train", d["tr"]), ("validation", d["va"]), ("test", d["te"])]:
        xx = u[msk]
        t = xx.groupby(["balls", "strikes"]).class_id.agg(["size", "mean"]).reset_index()
        t["comp"], t["split"] = comp, sp
        rows.append(t)
d6 = pd.concat(rows)
d6.to_csv(D / "d6_count_share.csv", index=False)
piv = d6[d6.comp == "ff_sl"].pivot_table(index=["balls", "strikes"], columns="split", values="mean")
say(piv.round(2).to_string())
(D / "diagnosis_log.md").write_text("\n".join(log))

# ------------------------------------------------------------------ D7 season confound
say("\n## D7 season: slider share by season/split, pose -> season predictability, season-stratified AUC")
rows, srows, prow = [], [], []
for comp, d in data.items():
    u, y = d["u"], d["y"]
    for sp, msk in [("train", d["tr"]), ("validation", d["va"]), ("test", d["te"])]:
        x = u[msk]
        for s_, xx in x.groupby("season"):
            rows.append({"comp": comp, "split": sp, "season": int(s_), "n": len(xx), "slider_share": xx.class_id.mean()})
    for sp, msk in [("validation", d["va"]), ("test", d["te"])]:
        sc = logit(d["preds"][sp]["P4"])
        x = u[msk].assign(s=sc)
        num = den = 0
        for s_, xx in x.groupby("season"):
            if xx.class_id.nunique() == 2:
                a = roc_auc_score(xx.class_id, xx.s)
                srows.append({"comp": comp, "split": sp, "season": int(s_), "n": len(xx), "auc": a,
                              "FF_mean_score": xx.s[xx.class_id == 0].mean(), "SL_mean_score": xx.s[xx.class_id == 1].mean()})
                num += a * len(xx)
                den += len(xx)
        say(f"[{comp} {sp}] pooled P4 AUC {roc_auc_score(x.class_id, x.s):.3f} · season-stratified {num / den:.3f}")
    # can pose (P4 inputs) tell the season? train -> val+test, early season of the comparison vs the rest
    X, _ = matrix(comp, BANK, "P4")
    yy = (u.season == 2019).to_numpy().astype(int)
    ev = d["va"] | d["te"]
    p = model(0.1).fit(X[d["tr"]], yy[d["tr"]]).predict_proba(X[ev])[:, 1]
    prow.append({"comp": comp, "target": "season==2019", "auc": roc_auc_score(yy[ev], p)})
    say(f"[{comp}] pose (P4 inputs) -> season 2019 AUC {prow[-1]['auc']:.3f}")
pd.DataFrame(rows).to_csv(D / "d7_season_share.csv", index=False)
pd.DataFrame(srows).to_csv(D / "d7_season_auc.csv", index=False)
pd.DataFrame(prow).to_csv(D / "d7_pose_predicts_season.csv", index=False)
(D / "diagnosis_log.md").write_text("\n".join(log))
