"""F4 (Findings): same pitch type (slider vs four-seam), two pitchers.
  A  slider share by count situation (train+val games)    B  test AUC: context vs pose (locked results)
Exploratory; no new model runs.

  ts_env/bin/python -I analysis/rq3_modeling/multi/make_findings_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as M  # noqa: E402  (rcParams, ladder loader); before data, which puts darvish_v9 on sys.path
import data as D  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PAIRS = {"darvish_ff_sl": ("Darvish", "#7A5195"), "cueto_ff_sl": ("Cueto", "#5F8F6B")}
SIT = ["Pitcher behind\n(balls > strikes)", "Even", "Pitcher ahead\n(strikes > balls)"]

share = {}
for c in PAIRS:
    d = D.load(c)
    dev = d.tr | d.va
    u, y = d.u[dev], d.y[dev]
    assert set(u.pitch_class[y == 1]) == {"SL"}, "class 1 must be the slider"
    b, s = u.balls.to_numpy(), u.strikes.to_numpy()
    masks = [b > s, b == s, s > b]
    share[c] = [(y[m].mean(), int(m.sum())) for m in masks]
    print(c, [(round(v, 2), n) for v, n in share[c]])

fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.28})
ax = axs[0]
x = np.arange(3)
for k, (c, (name, col)) in enumerate(PAIRS.items()):
    v = [a for a, _ in share[c]]
    xs = x + (k - 0.5) * 0.38
    ax.bar(xs, v, 0.36, color=col, label=name)
    for xi, (a, n) in zip(xs, share[c]):
        ax.text(xi, a + 0.015, f"{a * 100:.0f}%", ha="center", fontsize=11, fontweight="bold")
        ax.text(xi, 0.02, f"n={n}", ha="center", fontsize=9, color="white")
ax.set_xticks(x, SIT, fontsize=11)
ax.set_ylim(0, 0.9)
ax.set_yticks([0, 0.25, 0.5, 0.75], ["0%", "25%", "50%", "75%"])
ax.set_ylabel("Slider share (vs four-seam)")
ax.set_title("A. Slider share by count situation (train+val games)", fontsize=13, fontweight="bold")
ax.legend(frameon=False, fontsize=11)

ax = axs[1]
for k, c in enumerate(PAIRS):
    L = M.ladder(c, "norm")
    for j, (rung, col, lab) in enumerate((("B1", "#A0A4AB", "Context only"), ("P4", "#2B6CB0", "Pre-release pose"))):
        r = L.loc[rung]
        xx = k + (j - 0.5) * 0.38
        ax.bar(xx, r.auc, 0.36, color=col, yerr=[[r.auc - r.auc_lo], [r.auc_hi - r.auc]],
               capsize=3, ecolor="#333", label=lab if k == 0 else None)
        ax.text(xx, r.auc_hi + 0.012, f"{r.auc:.2f}", ha="center", fontsize=11, fontweight="bold")
ax.axhline(0.5, color="#666", lw=0.9, ls="--", zorder=0)
ax.set_xticks([0, 1], [f"{PAIRS[c][0]}\nFF vs SL" for c in PAIRS], fontsize=11.5)
ax.set_ylim(0.3, 1.0)
ax.set_ylabel("Test ROC-AUC (95% CI)")
ax.set_title("B. Test AUC: context vs pose", fontsize=13, fontweight="bold")
ax.legend(frameon=False, fontsize=10.5, loc="upper left")
fig.suptitle("Same pitch (slider vs four-seam), two pitchers", fontsize=15, fontweight="bold", y=1.02)
M.save(fig, "F4_slider_two_pitchers.png")
print("saved F4")
