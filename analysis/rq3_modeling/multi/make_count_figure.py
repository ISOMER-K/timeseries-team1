"""G11: Cueto FF vs SI share by ball-strike count (development games only, test unused).

  ts_env/bin/python -I analysis/rq3_modeling/multi/make_count_figure.py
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
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "axes.unicode_minus": False, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
COL = {"FF": "#C0504D", "SI": "#2B6CB0"}  # validated pair (red/orange failed the normal-vision floor)
OUT = D.OUT / "figures/G11_cueto_count_ff_si.png"

d = D.load("cueto_ff_si")
u = d.u[d.tr | d.va]
t = pd.crosstab([u.balls.astype(int), u.strikes.astype(int)], u.pitch_class)
t["n"] = t.FF + t.SI
assert t.n.sum() == len(u)
share = t[["FF", "SI"]].div(t.n, axis=0)
overall_si = (u.pitch_class == "SI").mean()

fig, ax = plt.subplots(figsize=(10, 7.2))
rows = list(t.index)[::-1]  # 0-0 at the top
for i, (b, s) in enumerate(rows):
    ff, si, n = share.loc[(b, s), "FF"], share.loc[(b, s), "SI"], t.loc[(b, s), "n"]
    ax.barh(i, si, color=COL["SI"], height=0.72, edgecolor="white", linewidth=2)
    ax.barh(i, ff, left=si, color=COL["FF"], height=0.72, edgecolor="white", linewidth=2)
    for x0, w, k in [(0, si, "SI"), (si, ff, "FF")]:
        if w >= 0.09:
            ax.text(x0 + w / 2, i, f"{w * 100:.0f}%", ha="center", va="center", color="white", fontsize=11,
                    fontweight="bold")
    ax.text(1.015, i, f"n={n}", va="center", fontsize=10.5, color="#555")
ax.axvline(overall_si, color="#333", lw=1, ls="--")
ax.text(overall_si, len(rows) - 0.35, f"Overall SI share {overall_si * 100:.0f}%", ha="center", fontsize=10, color="#333",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
ax.set_yticks(range(len(rows)), [f"{b}-{s}" for b, s in rows])
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Pitch-type share within each ball-strike count")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in ("SI", "FF")]
ax.legend(handles, ["Sinker (SI)", "Four-seam (FF)"], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Cueto sinker vs four-seam share by ball-strike count", fontsize=15, fontweight="bold", y=1.02)
ax.set_title(f"train+val {u.game_pk.nunique()} games, FF {t.FF.sum()} · SI {t.SI.sum()} pitches (test unused)",
             fontsize=11, color="#555", pad=34)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print(t.assign(SI_share=share.SI.round(2)).to_string())
print("saved", OUT)
