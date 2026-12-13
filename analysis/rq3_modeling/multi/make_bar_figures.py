"""Bar-chart versions of the talk figures (easier to read than dumbbells / violins). Locked test results; no new model runs
except the single-feature AUC count in B3 (train+val only, test unused).
  B1_pose_vs_context.png     R1: context vs pose test AUC, six pairs
  B2_input_steps.png         R2: test AUC as pose inputs are added (P1–P4)
  B3_cueto_ff_si.png         F3: Cueto pairs, context vs pose + number of separating features
  B4_learning_curve_bars.png Appendix: dev-CV AUC with 40% vs 100% of games

  ts_env/bin/python -I analysis/rq3_modeling/multi/make_bar_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as M  # noqa: E402  (rcParams, ladder loader); before data, which puts darvish_v9 on sys.path
import data as D  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

C_CTX, C_POSE = "#A0A4AB", "#2B6CB0"
STEP_COL = ["#C6D7EC", "#8FB1DA", "#2B6CB0", "#173F6E"]  # one hue, light -> dark
# P4 − B1 game-bootstrap CI excludes 0 (PPT_KIT table 4-1)
SIG = {"darvish_ff_st": True, "darvish_ff_sl": False, "darvish_st_sl": True,
       "cueto_ff_sl": True, "cueto_ff_si": False, "cueto_sl_si": True}
L = {c: M.ladder(c, "norm") for c in M.COMPS}


def lab(c):
    p, rest = M.TITLE[c].split(" ", 1)
    return f"{p}\n{rest}"


def grouped(ax, comps, rungs, cols, labels, width, value_fs=10, err=True):
    x = np.arange(len(comps))
    k = len(rungs)
    for j, (r, col, lb) in enumerate(zip(rungs, cols, labels)):
        xs = x + (j - (k - 1) / 2) * width
        df = pd.DataFrame([L[c].loc[r] for c in comps])
        yerr = np.vstack([df.auc - df.auc_lo, df.auc_hi - df.auc]).clip(0) if err else None
        ax.bar(xs, df.auc, width * 0.92, color=col, label=lb, yerr=yerr, capsize=2.5,
               error_kw={"lw": 1, "ecolor": "#555"})
        for xi, a, h in zip(xs, df.auc, df.auc_hi if err else df.auc):
            ax.text(xi, h + 0.01, f"{a:.2f}", ha="center", va="bottom", fontsize=value_fs, fontweight="bold")
    ax.axhline(0.5, color="#666", lw=0.9, ls="--", zorder=0)
    ax.set_xticks(x, [lab(c) for c in comps], fontsize=11.5)
    return x


# ---------------------------------------------------------------- B1 (R1)
order = sorted(M.COMPS, key=lambda c: -L[c].loc["P4", "auc"])
fig, ax = plt.subplots(figsize=(10, 5.6))
grouped(ax, order, ["B1", "P4"], [C_CTX, C_POSE], ["Game context only (count, runners, …)", "Pre-release 2D pose"], 0.38)
for i, c in enumerate(order):
    if SIG[c]:
        ax.text(i, 1.0, "*", ha="center", fontsize=22, fontweight="bold", color=C_POSE)
ax.set_ylim(0.3, 1.07)
ax.set_ylabel("Test ROC-AUC (95% CI)")
ax.legend(frameon=False, fontsize=11.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
ax.set_title("Pitch-type prediction on held-out games: context vs pose", fontsize=15, fontweight="bold", pad=34)
ax.text(0.5, -0.2, "* pose − context CI excludes 0 · dashed line = chance (0.5)", transform=ax.transAxes, ha="center",
        fontsize=10, color="#555")
M.save(fig, "B1_pose_vs_context.png")

# ---------------------------------------------------------------- B2 (R2)
fig, ax = plt.subplots(figsize=(11, 5.6))
grouped(ax, order, ["P1", "P2", "P3", "P4"], STEP_COL,
        ["Foot-strike pose", "+ Peak-knee pose", "+ Movement trajectory", "+ Timing (duration)"], 0.2, value_fs=8, err=False)
ax.set_ylim(0.4, 1.0)
ax.set_ylabel("Test ROC-AUC")
ax.legend(frameon=False, fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
ax.set_title("Test AUC as pose inputs are added (left → right in each pair)", fontsize=15, fontweight="bold", pad=34)
M.save(fig, "B2_input_steps.png")

# ---------------------------------------------------------------- B3 (F3)
cueto = ["cueto_ff_sl", "cueto_sl_si", "cueto_ff_si"]
nsep = {}
for c in cueto:
    d = D.load(c)
    dev = d.tr | d.va
    X, y = d.X("P4")[dev], d.y[dev]
    a = []
    for j in range(X.shape[1]):
        m = ~np.isnan(X[:, j])
        v = roc_auc_score(y[m], X[m, j])
        a.append(max(v, 1 - v))
    nsep[c] = (int((np.array(a) > 0.6).sum()), X.shape[1])
    print(c, nsep[c])
fig, axs = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.25})
ax = axs[0]
grouped(ax, cueto, ["B1", "P4"], [C_CTX, C_POSE], ["Game context only", "Pre-release 2D pose"], 0.38)
ax.set_ylim(0.3, 1.0)
ax.set_ylabel("Test ROC-AUC (95% CI)")
ax.legend(frameon=False, fontsize=11, loc="upper left", ncol=2)
ax.set_title("A. Cueto: context vs pose (held-out games)", fontsize=13.5, fontweight="bold")
ax = axs[1]
v = [nsep[c][0] for c in cueto]
cols = [C_POSE, C_POSE, "#DD7A1F"]
ax.bar(range(3), v, 0.6, color=cols)
for i, n in enumerate(v):
    ax.text(i, n + 2, str(n), ha="center", va="bottom", fontsize=13, fontweight="bold")
ax.set_xticks(range(3), [lab(c) for c in cueto], fontsize=11.5)
ax.set_ylim(0, max(v) * 1.2)
ax.set_ylabel(f"Features with single-feature AUC > 0.6\n(out of {nsep[cueto[0]][1]})")
ax.set_title("B. How many motion features separate the pair", fontsize=13.5, fontweight="bold")
fig.suptitle("Four-seam vs sinker is the one pair that pose cannot separate", fontsize=15, fontweight="bold", y=1.03)
M.save(fig, "B3_cueto_ff_si.png")

# ---------------------------------------------------------------- B4 (appendix: learning curve)
lc = pd.read_csv(M.R / "robustness/R1_learning_curve.csv")
lc = lc[lc.frac.isin([0.4, 1.0])].pivot(index="comp", columns="frac", values="auc")
comps = sorted(lc.index, key=lambda c: -lc.loc[c, 1.0])
fig, ax = plt.subplots(figsize=(10, 5.2))
x = np.arange(len(comps))
for j, (f, col, lb) in enumerate(((0.4, "#8FB1DA", "40% of games"), (1.0, C_POSE, "100% of games"))):
    xs = x + (j - 0.5) * 0.38
    ax.bar(xs, lc[f].loc[comps], 0.35, color=col, label=lb)
    for xi, a in zip(xs, lc[f].loc[comps]):
        ax.text(xi, a + 0.008, f"{a:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.axhline(0.5, color="#666", lw=0.9, ls="--", zorder=0)
ax.set_xticks(x, [lab(c) for c in comps], fontsize=11.5)
ax.set_ylim(0.4, 1.0)
ax.set_ylabel("Pose model AUC (game-grouped 5-fold CV)")
ax.legend(frameon=False, fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
ax.set_title("More data helps only a little (train+val games, test unused)", fontsize=15, fontweight="bold", pad=30)
M.save(fig, "B4_learning_curve_bars.png")
print("saved B1–B4")
