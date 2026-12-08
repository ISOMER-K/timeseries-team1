"""Post-hoc robustness on development games only (train+val; test unused), all six comparisons:
  R1 learning curve: P4 grouped-CV AUC when games are subsampled (40–100 %)
  R2 runners / set position: P4 grouped-CV AUC on all pitches vs bases-empty pitches only,
     and how well the same motion inputs predict "runner on" itself
  R3 Cueto FF–SI ball-count association: modelling sample vs every FF/SI pitch (incl. excluded ones)
Outputs: reports/multi_v3/robustness/*.csv, figures G14 (R1) and G15 (R2).

  ts_env/bin/python -I analysis/rq3_modeling/multi/run_robustness.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2_contingency  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "axes.unicode_minus": False, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
O = D.OUT / "robustness"
O.mkdir(exist_ok=True)
FIG = D.OUT / "figures"
TITLE = {"darvish_ff_st": "Darvish FF vs ST", "darvish_ff_sl": "Darvish FF vs SL", "darvish_st_sl": "Darvish ST vs SL",
         "cueto_ff_sl": "Cueto FF vs SL", "cueto_ff_si": "Cueto FF vs SI", "cueto_sl_si": "Cueto SL vs SI"}
COL = {"darvish_ff_st": "#2B6CB0", "darvish_ff_sl": "#6FA0D8", "darvish_st_sl": "#7A5195",
       "cueto_ff_sl": "#5F8F6B", "cueto_ff_si": "#DD7A1F", "cueto_sl_si": "#C0504D"}
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]


def lr(C):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def cv(X, y, g, C, seeds=range(5)):
    out = []
    for s in seeds:
        p = np.zeros(len(y))
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, g):
            p[b] = lr(C).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        out.append(roc_auc_score(y, p))
    return float(np.mean(out))


lc_rows, run_rows = [], []
rng = np.random.default_rng(0)
for comp in D.SPECS:
    d = D.load(comp)
    dev = d.tr | d.va
    X, y, g = d.X("P4")[dev], d.y[dev], d.g[dev]
    C = max(C_GRID, key=lambda c: cv(X, y, g, c, range(2)))  # dev-CV choice (post hoc, not the locked C)
    games = np.unique(g)
    for f in [0.4, 0.55, 0.7, 0.85, 1.0]:
        draws = 20 if f < 1 else 1
        for i in range(draws):
            k = np.isin(g, rng.choice(games, int(round(f * len(games))), replace=False)) if f < 1 else np.ones(len(g), bool)
            lc_rows.append({"comp": comp, "frac": f, "draw": i, "n": int(k.sum()),
                            "auc": cv(X[k], y[k], g[k], C, [i] if f < 1 else range(5))})
    on = d.u[["on_1b_pre", "on_2b_pre", "on_3b_pre"]].to_numpy()[dev].sum(1) > 0
    run_rows.append({"comp": comp, "C": C, "n_all": len(y), "n_empty": int((~on).sum()),
                     "auc_all": cv(X, y, g, C), "auc_bases_empty": cv(X[~on], y[~on], g[~on], C),
                     "auc_motion_predicts_runner_on": cv(X, on.astype(int), g, C, range(2)),
                     "runner_on_share_class0": on[y == 0].mean(), "runner_on_share_class1": on[y == 1].mean()})
    print(comp, run_rows[-1], flush=True)
lc = pd.DataFrame(lc_rows)
lc.to_csv(O / "R1_learning_curve_draws.csv", index=False)
lcs = lc.groupby(["comp", "frac"]).agg(n=("n", "mean"), auc=("auc", "mean"), sd=("auc", "std")).reset_index()
lcs.to_csv(O / "R1_learning_curve.csv", index=False)
rr = pd.DataFrame(run_rows)
rr.to_csv(O / "R2_runners.csv", index=False)

# R3 count association, Cueto FF–SI
F = pd.read_csv(D.FEED["cueto"])
pt = pd.read_csv(D.SPECS["cueto_ff_si"]["dir"] / "pitch_table.csv")
d = D.load("cueto_ff_si")
u = d.u[d.tr | d.va]


def assoc(name, b, s, cls):
    y = (pd.Series(cls).values == "SI").astype(int)
    b, s = np.asarray(b, float), np.asarray(s, float)
    c = pd.Series(b.astype(int).astype(str)) + "-" + pd.Series(s.astype(int).astype(str))
    ct = pd.crosstab(c.values, y)
    V = np.sqrt(chi2_contingency(ct)[0] / len(y))
    sh = pd.Series(y).groupby(c.values).mean()
    return {"set": name, "n": len(y), "si_share": y.mean(), "r_balls": np.corrcoef(b, y)[0, 1],
            "r_strikes": np.corrcoef(s, y)[0, 1], "cramers_v": V,
            "v_null_approx": np.sqrt((ct.shape[0] - 1) / len(y)),
            **{f"si_share_{k}": sh.get(k, np.nan) for k in ["0-0", "0-1", "1-0", "1-1", "0-2", "2-0", "2-2", "3-0"]}}


a = pt[["play_id", "pitch_class", "split"]].merge(F[["play_id", "balls_pre", "strikes_pre"]], on="play_id", how="left")
assert a.balls_pre.notna().all()
f = F[F.pitch_type_statsapi.isin(["FF", "SI"])]
r3 = pd.DataFrame([
    assoc("modelling sample (train+val main)", u.balls, u.strikes, u.pitch_class),
    assoc("all FF/SI incl. excluded, train+val games", *[a[a.split.isin(["train", "validation"])][c] for c in ["balls_pre", "strikes_pre", "pitch_class"]]),
    assoc("all FF/SI incl. excluded, all games", a.balls_pre, a.strikes_pre, a.pitch_class),
    assoc("whole statsapi feed FF/SI", f.balls_pre, f.strikes_pre, f.pitch_type_statsapi)])
r3.to_csv(O / "R3_cueto_ff_si_count_association.csv", index=False)
print(r3.round(3).T.to_string())

# ---------------------------------------------------------------- G14 learning curves
fig, ax = plt.subplots(figsize=(10, 6))
for comp in D.SPECS:
    s = lcs[lcs.comp == comp]
    ax.plot(s.n, s.auc, "o-", color=COL[comp], lw=2, ms=6)
    dy = {"darvish_ff_sl": 0.012}.get(comp, 0)  # keep the label off the FF–ST line
    ax.text(s.n.iloc[-1] + 15, s.auc.iloc[-1] + dy, TITLE[comp], va="center", fontsize=10.5, color="#333")
ax.axhline(0.5, color="#B8BCC3", lw=0.9)
ax.set_xlabel("Pitches sampled from train+val games (by game, 40–100%)")
ax.set_ylabel("Motion model P4 AUC (game-grouped 5-fold CV)")
ax.set_xlim(None, lcs.n.max() * 1.28)
ax.set_title("P4 AUC vs amount of data (train+val only, test unused)", fontsize=14, fontweight="bold")
fig.savefig(FIG / "G14_learning_curve.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- G15 runners
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axs[0]
x = np.arange(len(rr))
ax.bar(x - 0.2, rr.auc_all, 0.38, color="#2B6CB0", label="All pitches")
ax.bar(x + 0.2, rr.auc_bases_empty, 0.38, color="#A0A4AB", label="Bases empty only")
for i, r in rr.iterrows():
    ax.text(i - 0.2, r.auc_all + 0.01, f"{r.auc_all:.2f}", ha="center", fontsize=9.5)
    ax.text(i + 0.2, r.auc_bases_empty + 0.01, f"{r.auc_bases_empty:.2f}", ha="center", fontsize=9.5)
ax.set_xticks(x, [TITLE[c].replace(" vs ", "\nvs ") for c in rr.comp], fontsize=10)
ax.axhline(0.5, color="#666", lw=0.9, ls="--")
ax.set_ylim(0.4, 1.0)
ax.set_ylabel("Pitch-type P4 AUC (CV)")
ax.set_title("A. Pitch-type AUC: all pitches vs bases empty", fontsize=13, fontweight="bold")
ax.legend(frameon=False)
ax = axs[1]
ax.barh(x[::-1], rr.auc_motion_predicts_runner_on, color="#7A5195", height=0.6)
for i, r in rr.iterrows():
    ax.text(r.auc_motion_predicts_runner_on + 0.005, len(rr) - 1 - i, f"{r.auc_motion_predicts_runner_on:.2f}", va="center", fontsize=10)
ax.set_yticks(x[::-1], [TITLE[c] for c in rr.comp], fontsize=10)
ax.set_xlim(0.5, 1.02)
ax.set_xlabel("AUC predicting 'runner on' from the same pose inputs")
ax.set_title("B. Runner-on information in the pose", fontsize=13, fontweight="bold")
fig.suptitle("Runners on base (set position) check (train+val only, test unused)", fontsize=15, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(FIG / "G15_runners.png", bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved G14, G15")
