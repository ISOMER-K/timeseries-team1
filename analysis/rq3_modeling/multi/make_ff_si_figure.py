"""G10: evidence that Cueto FF and SI barely differ in posture while SL differs from both.
Development games only (train+val); the test set is not used. Post-hoc figure.

  ts_env/bin/python -I analysis/rq3_modeling/multi/make_ff_si_figure.py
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
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "axes.unicode_minus": False, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
TYPE_COL = {"FF": "#C0504D", "SL": "#5F8F6B", "SI": "#DD7A1F"}
COMP_COL = {"cueto_ff_si": "#DD7A1F", "cueto_ff_sl": "#5F8F6B", "cueto_sl_si": "#2B6CB0"}
COMP_LAB = {"cueto_ff_si": "FF vs SI", "cueto_ff_sl": "FF vs SL", "cueto_sl_si": "SL vs SI"}
C_BEST = {"cueto_ff_si": 0.01, "cueto_ff_sl": 0.1, "cueto_sl_si": 0.03}  # best C from diagnosis/cv_curve.csv
JOINTS = [("lead_knee_angle", "Lead knee angle"), ("throw_shoulder_angle", "Throwing shoulder angle"), ("throw_elbow_angle", "Throwing elbow angle")]
OUT = D.OUT / "figures/G10_cueto_ff_si_evidence.png"


def lr(C):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def cv(X, y, g, C, s):
    p = np.zeros(len(y))
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, g):
        p[b] = lr(C).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    return roc_auc_score(y, p)


def uni_auc(x, y):
    """Rank-based single-feature AUC folded to >= 0.5 (robust to the heavy tails of FF/SI)."""
    m = ~np.isnan(x)
    v = roc_auc_score(y[m], x[m])
    return max(v, 1 - v)


def med_ci(M, n_boot=500):
    """Per-phase median and bootstrap 95% CI of the median."""
    med = np.nanmedian(M, 0)
    b = np.stack([np.nanmedian(M[rng.integers(0, len(M), len(M))], 0) for _ in range(n_boot)])
    return med, np.quantile(b, 0.025, 0), np.quantile(b, 0.975, 0)


rng = np.random.default_rng(0)
dat, stats = {}, {}
for comp in COMP_LAB:
    d = D.load(comp)
    dev = d.tr | d.va
    X, y, g = d.X("P4")[dev], d.y[dev], d.g[dev]
    dat[comp] = (d, dev, X, y, g)
    C = C_BEST[comp]
    real = np.mean([cv(X, y, g, C, s) for s in range(5)])
    null = []
    for i in range(100):
        yp = y.copy()
        for gg in np.unique(g):
            k = np.where(g == gg)[0]
            yp[k] = rng.permutation(yp[k])
        null.append(cv(X, yp, g, C, i))
    games = np.unique(g)
    lc = {}
    for f in [0.4, 0.55, 0.7, 0.85, 1.0]:
        v = []
        for i in range(20 if f < 1 else 5):
            k = np.isin(g, rng.choice(games, int(round(f * len(games))), replace=False)) if f < 1 else np.ones(len(g), bool)
            v.append(cv(X[k], y[k], g[k], C, i))
        lc[int(round(f * len(y)))] = np.mean(v)
    dabs = np.sort([uni_auc(X[:, j], y) for j in range(X.shape[1])])[::-1]
    stats[comp] = dict(real=real, null=np.array(null), lc=lc, d=dabs, p=(np.sum(np.array(null) >= real) + 1) / 101)
    print(comp, f"real {real:.3f} null95 {np.quantile(null, .95):.3f} p {stats[comp]['p']:.3f}", flush=True)

# per-pitch normalised features for FF and SL (from FF–SL) and SI (from FF–SI); same split, same normalisation
cols = dat["cueto_ff_sl"][0].raw["A8"]["M5"][1]
assert cols == dat["cueto_ff_si"][0].raw["A8"]["M5"][1]
assert dat["cueto_ff_sl"][0].means["A8"][1].equals(dat["cueto_ff_si"][0].means["A8"][1]), "different normalisation"
rows = []
for comp, keep in [("cueto_ff_sl", ("FF", "SL")), ("cueto_ff_si", ("SI",))]:
    d, dev, X, y, g = dat[comp]
    cls = d.u.pitch_class.to_numpy()[dev]
    for c in keep:
        rows.append((c, X[cls == c]))
traj = dict(rows)
phase_idx = {j: [cols.index(f"phase{p:02d}_{j}") for p in range(32)] for j, _ in JOINTS}

def panel_b(ax):
    for comp in COMP_LAB:
        dd = stats[comp]["d"]
        ax.plot(np.arange(1, len(dd) + 1), dd, color=COMP_COL[comp], lw=2,
                label=f"{COMP_LAB[comp]}  (> 0.6: {int((dd > 0.6).sum())} features)")
    ax.axhline(0.6, color="#B8BCC3", lw=0.8, ls="--")
    ax.axhline(0.5, color="#B8BCC3", lw=0.8)
    ax.set_xlabel("Feature rank (descending, 281 features)")
    ax.set_ylabel("Single-feature AUC")
    ax.set_title("B. Single-feature separability", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=10)


def panel_c(ax):
    for k, comp in enumerate(COMP_LAB):
        s = stats[comp]
        ax.violinplot(s["null"], positions=[k], vert=False, widths=0.7, showextrema=False)["bodies"][0].set(
            facecolor="#B8BCC3", edgecolor="none", alpha=0.7)
        ax.plot([np.quantile(s["null"], 0.95)] * 2, [k - 0.3, k + 0.3], color="#666", lw=1, ls=":")
        ax.plot(s["real"], k, "o", ms=10, color=COMP_COL[comp], mec="white", mew=1.5, zorder=3)
        ax.text(s["real"] + 0.012, k + 0.22, f"{s['real']:.2f}  (p={s['p']:.2f})", fontsize=10, fontweight="bold")
    ax.set_yticks(range(3), [COMP_LAB[c] for c in COMP_LAB])
    ax.axvline(0.5, color="#B8BCC3", lw=0.8)
    ax.set_xlabel("Motion model P4 AUC (game-grouped 5-fold CV)")
    ax.set_title("C. Real AUC vs shuffled labels (grey)", fontsize=13, fontweight="bold")
    ax.text(0.99, 0.02, "Dashed: 95th percentile of shuffled", transform=ax.transAxes, ha="right", fontsize=9.5, color="#666")


fig = plt.figure(figsize=(17, 10))
gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.26)
x = np.arange(32) / 31 * 100
for i, (j, lab) in enumerate(JOINTS):
    ax = fig.add_subplot(gs[0, i])
    for c in ["FF", "SI", "SL"]:
        M = traj[c][:, phase_idx[j]]
        m, lo, hi = med_ci(M)
        ax.fill_between(x, lo, hi, color=TYPE_COL[c], alpha=0.18, lw=0)
        ax.plot(x, m, color=TYPE_COL[c], lw=2, label=f"{c} (n={len(M)})")
    ax.axhline(0, color="#B8BCC3", lw=0.8)
    ax.set_title(f"A{i + 1}. {lab}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Peak knee height (0%) → foot strike (100%)")
    ax.set_ylabel("Median, relative to game mean (°)" if i == 0 else "")
    if i == 0:
        ax.legend(frameon=False, fontsize=10, loc="best")

panel_b(fig.add_subplot(gs[1, 0]))

panel_c(fig.add_subplot(gs[1, 1]))

ax = fig.add_subplot(gs[1, 2])
for comp in COMP_LAB:
    lc = stats[comp]["lc"]
    ax.plot(list(lc), list(lc.values()), "o-", color=COMP_COL[comp], lw=2, ms=6, label=COMP_LAB[comp])
ax.axhline(0.5, color="#B8BCC3", lw=0.8)
ax.set_ylim(0.45, 0.85)
ax.set_xlabel("Training pitches (sampled by game)")
ax.set_ylabel("Motion model P4 AUC (CV)")
ax.set_title("D. Learning curve", fontsize=13, fontweight="bold")
ax.legend(frameon=False, fontsize=10)

fig.suptitle("Cueto FF · SI · SL pose comparison: trajectories, per-feature AUC, permutation test, learning curve\n(train+val games only, test unused)",
             fontsize=15, fontweight="bold", y=0.985)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("saved", OUT)

# K3: compact two-panel version for the main talk (same numbers as G10 B and C)
fig, axs = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"wspace": 0.3})
panel_b(axs[0])
panel_c(axs[1])
axs[0].set_title("A. Single-feature separability", fontsize=13, fontweight="bold")
axs[1].set_title("B. Real AUC vs shuffled labels (grey)", fontsize=13, fontweight="bold")
fig.suptitle("Cueto pitch pairs: single-feature AUC and permutation test (train+val games only)",
             fontsize=15, fontweight="bold", y=1.03)
fig.savefig(D.OUT / "figures/K3_cueto_ff_si_no_signal.png", bbox_inches="tight", facecolor="white")
print("saved K3")
