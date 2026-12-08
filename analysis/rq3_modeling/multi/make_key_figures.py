"""Three summary figures for the short talk (main slides). Reuses the locked test results; no new model runs.
  K1_headline.png   context (B1) vs pose (P4) test AUC ± 95% CI, six comparisons
  K2_input_ladder.png   test AUC as pose inputs are added (P1 → P4), six comparisons
  (K3 is drawn by make_ff_si_figure.py)

  ts_env/bin/python -I analysis/rq3_modeling/multi/make_key_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as M  # noqa: E402  (ladder loaders, rcParams, TITLE)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COL = {"darvish_ff_st": "#2B6CB0", "darvish_ff_sl": "#6FA0D8", "darvish_st_sl": "#7A5195",
       "cueto_ff_sl": "#5F8F6B", "cueto_ff_si": "#DD7A1F", "cueto_sl_si": "#C0504D"}
# P4 − B1 game-bootstrap CI excludes 0 (PPT_KIT table 4-1 / deltas_norm.csv)
SIG = {"darvish_ff_st": True, "darvish_ff_sl": False, "darvish_st_sl": True,
       "cueto_ff_sl": True, "cueto_ff_si": False, "cueto_sl_si": True}
L = {c: M.ladder(c, "norm") for c in M.COMPS}

# ---------------------------------------------------------------- K1
order = sorted(M.COMPS, key=lambda c: L[c].loc["P4", "auc"])
fig, ax = plt.subplots(figsize=(10, 5.6))
for i, c in enumerate(order):
    b, p = L[c].loc["B1"], L[c].loc["P4"]
    ax.plot([b.auc, p.auc], [i, i], color="#D0D3D8", lw=3, zorder=1)
    for r, col, dy in ((b, "#A0A4AB", -0.12), (p, "#2B6CB0", 0.12)):
        ax.errorbar(r.auc, i + dy, xerr=[[r.auc - r.auc_lo], [r.auc_hi - r.auc]], fmt="o", ms=10, color=col,
                    ecolor=col, elinewidth=1.4, capsize=3, zorder=3)
    d = p.auc - b.auc
    ax.text(1.005, i, f"{d:+.2f}{'*' if SIG[c] else ''}", va="center", fontsize=12,
            fontweight="bold" if SIG[c] else "normal", color="#333")
ax.axvline(0.5, color="#666", lw=0.9, ls="--", zorder=0)
ax.set_yticks(range(len(order)), [M.TITLE[c] for c in order], fontsize=12)
ax.set_xlim(0.3, 1.0)
ax.set_xlabel("Test ROC-AUC (95% game-bootstrap CI)")
ax.text(1.005, len(order) - 0.35, "Pose −\ncontext", fontsize=10.5, color="#555", va="bottom")
ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=10, color="#A0A4AB", label="Game context only (count, runners, …)"),
                   plt.Line2D([], [], marker="o", ls="", ms=10, color="#2B6CB0", label="Pre-release 2D pose")],
          frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=11.5)
ax.set_title("Test AUC: game context vs pre-release pose (held-out games)", fontsize=15, fontweight="bold", pad=38)
ax.text(0.5, -0.17, "* CI of the difference excludes 0. Chance = 0.5.", transform=ax.transAxes, ha="center",
        fontsize=10, color="#555")
M.save(fig, "K1_headline.png")

# ---------------------------------------------------------------- K2
rungs = ["P1", "P2", "P3", "P4"]
lab = ["Foot-strike\npose", "+ Peak-knee\npose", "+ Movement\ntrajectory", "+ Timing\n(duration)"]
fig, ax = plt.subplots(figsize=(10, 5.8))
ax.axvspan(1.5, 2.5, color="#EEF3FA", zorder=0)
for c in sorted(M.COMPS, key=lambda c: -L[c].loc["P4", "auc"]):  # legend in end-value order
    y = L[c].loc[rungs, "auc"].to_numpy()
    ax.plot(range(4), y, "o-", color=COL[c], lw=2.4, ms=8, label=M.TITLE[c])
ax.legend(frameon=False, fontsize=11, loc="center left", bbox_to_anchor=(1.0, 0.5))
ax.axhline(0.5, color="#666", lw=0.9, ls="--", zorder=0)
ax.set_xticks(range(4), lab, fontsize=11.5)
ax.set_xlim(-0.25, 3.25)
ax.set_ylim(0.45, 0.95)
ax.set_ylabel("Test ROC-AUC")
ax.set_title("Test AUC as pose inputs are added (game-normalised LR)", fontsize=15, fontweight="bold")
M.save(fig, "K2_input_ladder.png")

print("saved K1–K2")
