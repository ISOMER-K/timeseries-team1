"""FF–SL new-split figures (data only).

fig15_resplit_ladder.png   new split: ladder test AUC, original vs game-normalised (dot + CI)
fig16_split_by_norm.png    FF–SL P4 test AUC for split v2 / new split × original / normalised, with B1,
                           and pooled / season / within-game levels
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

R = Path(__file__).resolve().parents[1] / "reports/darvish_v9"
N = R / "ff_sl_resplit/test"
OUT = R / "figures"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8d8c86", "#e6e5e0", "#ffffff"
C_ORIG, C_NORM, C_CTX = "#8d8c86", "#2a78d6", "#eb6834"
plt.rcParams.update({
    "font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False, "font.size": 12.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 200})
RUNGS = ["B1", "P1", "P2", "P3", "P4", "P4+B1"]
LAB = {"B1": "B1 상황", "P1": "P1 착지 자세", "P2": "P2 자세 2장", "P3": "P3 +궤적", "P4": "P4 +시간",
       "P4+B1": "P4+B1 모션+상황"}


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


def head(ax, title, sub):
    ax.set_title(f"{title}\n", loc="left", fontsize=14, fontweight="bold", color=INK)
    ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=11, color=INK2)


lad = pd.read_csv(N / "test_ladder.csv")

# ---------------------------------------------------------------- bar style (same as fig1, make_figures.py)
C_MOTION, C_BASE, C_COMB, C_GREY = "#2B6CB0", "#A0A4AB", "#DD7A1F", "#B8BCC3"
plt.rcParams.update({"axes.spines.left": True, "font.size": 13})
RUNGS7 = ["B0", "B1", "P1", "P2", "P3", "P4", "P4+B1"]
LAB7 = {"B0": "B0\n우연", "B1": "B1\n상황", "P1": "P1\n착지 자세", "P2": "P2\n2장 자세",
        "P3": "P3\n+궤적", "P4": "P4\n+시간", "P4+B1": "P4+B1\n모션+상황"}
EBAR = dict(capsize=4, ecolor="#333", error_kw={"lw": 1.3})


def bar_labels(ax, xs, vals, his):
    for x, v, h in zip(xs, vals, his):
        ax.text(x, (h if np.isfinite(h) else v) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=11,
                fontweight="bold")


# ---------------------------------------------------------------- fig15 (grouped bars per rung)
fig, ax = plt.subplots(figsize=(12, 5.5))
x = np.arange(len(RUNGS7))
w = 0.38
for k, (arm, colr, lab) in enumerate([("original", C_GREY, "원래 입력"), ("normalised", C_MOTION, "경기 단위 정규화")]):
    d = lad[lad.arm == arm].set_index("rung").loc[RUNGS7]
    xs = x + (k - 0.5) * w
    ax.bar(xs, d.auc, width=w, color=colr, label=lab,
           yerr=[d.auc - d.auc_lo, d.auc_hi - d.auc], **EBAR)
    bar_labels(ax, xs, d.auc, d.auc_hi)
ax.axhline(0.5, ls="--", c="#555", lw=1)
ax.set_xticks(x)
ax.set_xticklabels([LAB7[r] for r in RUNGS7], fontsize=10.5)
ax.set_ylim(0.4, 1.05)
ax.set_ylabel("Test ROC-AUC")
ax.set_title("FF vs SL (슬라이더, 2019–23) · 새 split — test 120투구 / 16경기", fontsize=13)
ax.legend(frameon=False, loc="upper left")
fig.suptitle("새 split 모델 사다리: Test ROC-AUC (경기 단위 95% CI)", fontsize=16, fontweight="bold")
fig.tight_layout()
save(fig, "fig15_resplit_ladder.png")

# ---------------------------------------------------------------- fig16 (split × normalisation, bars)
old_o = pd.read_csv(R / "test/ladder_test.csv").query("comp == 'ff_sl'").set_index("rung")
old_n = pd.read_csv(R / "game_norm/test/test_ladder.csv").query("comp == 'ff_sl'").set_index("rung")
new_o = lad[lad.arm == "original"].set_index("rung")
new_n = lad[lad.arm == "normalised"].set_index("rung")
lv_new = pd.read_csv(N / "test_levels.csv").set_index("arm")
lv_old_o = pd.read_csv(R / "sl_diagnosis/d2_pooled_vs_within.csv").query("comp=='ff_sl' and split=='test' and rung=='P4'").iloc[0]
sa = pd.read_csv(R / "sl_diagnosis/d7_season_auc.csv").query("comp=='ff_sl' and split=='test'")
lv_old_o_season = np.average(sa.auc, weights=sa.n)
lv_old_n = pd.read_csv(R / "game_norm/test/test_levels.csv").set_index("comp").loc["ff_sl"]

fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axs[0]
groups = [("기존 split v2", old_o, old_n), ("새 split", new_o, new_n)]
bars = [("B1 상황", C_COMB, lambda o, n: o.loc["B1"]), ("P4 원래", C_GREY, lambda o, n: o.loc["P4"]),
        ("P4 정규화", C_MOTION, lambda o, n: n.loc["P4"])]
x = np.arange(len(groups))
w = 0.26
for k, (lab, colr, get) in enumerate(bars):
    rows = [get(o, n) for _, o, n in groups]
    v = np.array([r.auc for r in rows])
    lo = np.array([r.auc_lo for r in rows])
    hi = np.array([r.auc_hi for r in rows])
    xs = x + (k - 1) * w
    ax.bar(xs, v, width=w, color=colr, label=lab, yerr=[v - lo, hi - v], **EBAR)
    bar_labels(ax, xs, v, hi)
ax.axhline(0.5, ls="--", c="#555", lw=1)
ax.set_xticks(x)
ax.set_xticklabels([g[0] for g in groups])
ax.set_ylim(0.4, 1.05)
ax.set_ylabel("Test ROC-AUC")
ax.set_title("split × 정규화 (경기 단위 95% CI)", fontsize=13)
ax.legend(frameon=False, loc="upper left", fontsize=11)
ax = axs[1]
LEVL = ["전체", "시즌 내", "경기 내"]
vals = {("기존 split v2", "원래"): [lv_old_o.pooled_auc, lv_old_o_season, lv_old_o.within_game_auc],
        ("기존 split v2", "정규화"): [lv_old_n.pooled, lv_old_n.season_stratified, lv_old_n.within_game],
        ("새 split", "원래"): [lv_new.loc["original", k] for k in ["pooled", "season_stratified", "within_game"]],
        ("새 split", "정규화"): [lv_new.loc["normalised", k] for k in ["pooled", "season_stratified", "within_game"]]}
x = np.array([0, 1, 2, 3.6, 4.6, 5.6])
w = 0.38
for k, (arm, colr) in enumerate([("원래", C_GREY), ("정규화", C_MOTION)]):
    v = np.array(vals[("기존 split v2", arm)] + vals[("새 split", arm)])
    xs = x + (k - 0.5) * w
    ax.bar(xs, v, width=w, color=colr, label=f"P4 {arm}")
    bar_labels(ax, xs, v, v)
ax.set_xticks(x)
ax.set_xticklabels(LEVL + LEVL, fontsize=11)
for cx, lab in [(1, "기존 split v2"), (4.6, "새 split")]:
    ax.text(cx, -0.13, lab, transform=ax.get_xaxis_transform(), ha="center", fontsize=12, fontweight="bold")
ax.axhline(0.5, ls="--", c="#555", lw=1)
ax.set_ylim(0.4, 1.05)
ax.set_title("평가 단위별 P4 ROC-AUC", fontsize=13)
ax.legend(frameon=False, loc="upper left", fontsize=11)
fig.suptitle("FF vs SL: split과 정규화에 따른 Test ROC-AUC", fontsize=16, fontweight="bold")
fig.tight_layout()
save(fig, "fig16_split_by_norm.png")
print("ok")
