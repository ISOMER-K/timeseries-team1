"""F3 (slide 10): what "pose cannot separate four-seam vs sinker" looks like.
Locked test-set scores of the game-normalised pose model (P4) for Cueto FF–SL (works) vs FF–SI (fails).

  ts_env/bin/python -I analysis/rq3_modeling/multi/make_f3_figure.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as M  # noqa: E402  (rcParams, save); before data
import data as D  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

C_BEST = {"cueto_ff_si": 0.01, "cueto_ff_sl": 0.1}  # same as make_ff_si_figure.py (diagnosis/cv_curve.csv)
NAME = {"FF": "Four-seam", "SL": "Slider", "SI": "Sinker"}
COL = {"FF": "#C0504D", "SL": "#5F8F6B", "SI": "#DD7A1F"}


def oof(comp):
    """Locked test predictions of the game-normalised P4 model (same numbers as the slides)."""
    t = pd.read_csv(M.R / comp / "core/test/predictions.csv")
    y = t.class_id.to_numpy()
    cls = np.where(y == 1, comp.split("_")[-1].upper(), "FF")
    return t["p_norm|P4"].to_numpy(), y, cls


fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True, gridspec_kw={"wspace": 0.08})
xs = np.linspace(0, 1, 300)
for ax, comp, verdict in zip(axs, ["cueto_ff_sl", "cueto_ff_si"], ["separated", "on top of each other"]):
    p, y, cls = oof(comp)
    auc = roc_auc_score(y, p)
    for c in ["FF"] + [c for c in dict.fromkeys(cls) if c != "FF"]:
        k = gaussian_kde(p[cls == c], bw_method=0.3)(xs)
        ax.fill_between(xs, k, color=COL[c], alpha=0.25, lw=0)
        ax.plot(xs, k, color=COL[c], lw=2.5, label=f"{NAME[c]} (n={int((cls == c).sum())})")
    ax.axvline(0.5, color="#666", lw=0.9, ls="--")
    other = [NAME[c] for c in dict.fromkeys(cls) if c != "FF"][0]
    ax.set_title(f"Four-seam vs {other.lower()}: {verdict}\n(AUC {auc:.2f})", fontsize=13.5, fontweight="bold")
    ax.set_xlabel(f"Pose model score  (0 = four-seam, 1 = {other.lower()})")
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    print(comp, f"test AUC {auc:.3f}")
axs[0].set_ylabel("Share of pitches")
fig.suptitle("Cueto: how the pose model scores each pitch in held-out test games", fontsize=15, fontweight="bold", y=1.03)
M.save(fig, "B5_cueto_score_overlap.png")
