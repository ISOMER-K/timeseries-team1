"""Game-normalisation figures (data only; read-only on result CSVs).

fig13_norm_ladder.png   ladder test AUC, original vs game-normalised (dot + CI), both comparisons
fig14_norm_delta.png    left: ΔAUC normalised − original per rung (paired game bootstrap);
                        right: P4 pooled / season-stratified / within-game AUC, original vs normalised
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

R = Path(__file__).resolve().parents[1] / "reports/darvish_v9"
G = R / "game_norm/test"
OUT = R / "figures"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8d8c86", "#e6e5e0", "#ffffff"
C_ORIG, C_NORM = "#8d8c86", "#2a78d6"  # original = neutral, normalised = blue
plt.rcParams.update({
    "font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False, "font.size": 12.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 200})
COMPS = {"ff_st": ("FF vs ST (스위퍼)", "주 분석 · test 232투구 / 25경기"),
         "ff_sl": ("FF vs SL (슬라이더, 2019–23)", "재현 · test 135투구 / 17경기")}
RUNGS = ["B1", "P1", "P2", "P3", "P4", "P4+B1"]
LAB = {"B1": "B1 상황", "P1": "P1 착지 자세", "P2": "P2 자세 2장", "P3": "P3 +궤적", "P4": "P4 +시간",
       "P4+B1": "P4+B1 모션+상황"}


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


def head(ax, title, sub):
    ax.set_title(f"{title}\n", loc="left", fontsize=14, fontweight="bold", color=INK)
    ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=11, color=INK2)


orig = pd.read_csv(R / "test/ladder_test.csv")
norm = pd.read_csv(G / "test_ladder.csv")

# ---------------------------------------------------------------- fig13
fig, axs = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, (c, (title, sub)) in zip(axs, COMPS.items()):
    o = orig[orig.comp == c].set_index("rung")
    n = norm[norm.comp == c].set_index("rung")
    for i, r in enumerate(RUNGS):
        y = len(RUNGS) - 1 - i
        for dy, t, colr in [(0.17, o, C_ORIG), (-0.17, n, C_NORM)]:
            ax.plot([t.loc[r, "auc_lo"], t.loc[r, "auc_hi"]], [y + dy, y + dy], color=colr, lw=2.2,
                    solid_capstyle="round", zorder=2)
            ax.scatter(t.loc[r, "auc"], y + dy, s=95, color=colr, edgecolor=SURF, lw=1.8, zorder=3)
            ax.text(0.995, y + dy, f"{t.loc[r, 'auc']:.2f}", transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=11, color=INK if colr == C_NORM else INK2,
                    fontweight="bold" if colr == C_NORM else "normal")
    ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.set_xlim(0.4, 1.0)
    ax.set_yticks(range(len(RUNGS)), [LAB[r] for r in RUNGS][::-1])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Test ROC-AUC")
    head(ax, title, sub)
fig.legend(handles=[Line2D([], [], marker="o", color=C_ORIG, lw=2.2, ms=9, mec=SURF, label="원래 (잠금 결과)"),
                    Line2D([], [], marker="o", color=C_NORM, lw=2.2, ms=9, mec=SURF, label="경기 단위 정규화")],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=11.5)
fig.suptitle("모델 사다리 Test ROC-AUC: 원래 vs 경기 단위 정규화 (경기 단위 95% CI)", x=0.06, ha="left", y=1.05,
             fontsize=16.5, fontweight="bold", color=INK)
save(fig, "fig13_norm_ladder.png")

# ---------------------------------------------------------------- fig14
vo = pd.read_csv(G / "test_vs_original.csv")
lev_n = pd.read_csv(G / "test_levels.csv").set_index("comp")
lev_o = pd.read_csv(R / "sl_diagnosis/d2_pooled_vs_within.csv").query("split == 'test' and rung == 'P4'").set_index("comp")
sa = pd.read_csv(R / "sl_diagnosis/d7_season_auc.csv").query("split == 'test'")
strat_o = sa.groupby("comp").apply(lambda x: np.average(x.auc, weights=x.n), include_groups=False)
CC = {"ff_st": "#2a78d6", "ff_sl": "#eb6834"}
CL = {"ff_st": "FF vs ST", "ff_sl": "FF vs SL"}
fig, axs = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw={"wspace": 0.35, "width_ratios": [1.1, 1]})
ax = axs[0]
rows = ["P1", "P2", "P3", "P4"]
for i, r in enumerate(rows):
    for c, off in [("ff_st", 0.15), ("ff_sl", -0.15)]:
        q = vo[(vo.comp == c) & (vo.a == f"{r}_norm") & (vo.b == f"{r}_orig")].iloc[0]
        y = len(rows) - 1 - i + off
        sig = q.lo > 0 or q.hi < 0
        ax.plot([q.lo, q.hi], [y, y], color=CC[c], lw=2.2, solid_capstyle="round")
        ax.scatter(q.delta_auc, y, s=95, color=CC[c] if sig else SURF, edgecolor=CC[c], lw=2, zorder=3)
        ax.text(0.24, y, f"{q.delta_auc:+.3f}", ha="right", va="center", fontsize=10.5, color=INK)
ax.axvline(0, color=INK, lw=1.1)
ax.set_xlim(-0.1, 0.25)
ax.set_yticks(range(len(rows)), [LAB[r] for r in rows][::-1])
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_xlabel("ΔAUC (정규화 – 원래, 같은 test 투구)")
head(ax, "칸별 ΔAUC", "경기 단위 paired bootstrap 95% CI · ● CI가 0 제외")
ax = axs[1]
KIND = [("pooled", "전체"), ("season", "시즌 내"), ("within", "경기 내")]
for j, c in enumerate(["ff_st", "ff_sl"]):
    ov = [lev_o.loc[c, "pooled_auc"], strat_o[c], lev_o.loc[c, "within_game_auc"]]
    nv = [lev_n.loc[c, "pooled"], lev_n.loc[c, "season_stratified"], lev_n.loc[c, "within_game"]]
    for k, (key, lab) in enumerate(KIND):
        y = -(j * 4 + k)
        ax.plot([ov[k], nv[k]], [y, y], color=GRID, lw=5, solid_capstyle="round", zorder=1)
        ax.scatter(ov[k], y, s=90, color=C_ORIG, edgecolor=SURF, lw=1.6, zorder=3)
        ax.scatter(nv[k], y, s=90, color=CC[c], edgecolor=SURF, lw=1.6, zorder=3)
        ax.text(max(ov[k], nv[k]) + 0.01, y, f"{ov[k]:.2f} → {nv[k]:.2f}", va="center", fontsize=10.5, color=INK)
ax.set_yticks([-(j * 4 + k) for j in range(2) for k in range(3)],
              [f"{CL[c]} · {lab}" for c in ["ff_st", "ff_sl"] for _, lab in KIND])
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.6, 1.0)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_xlabel("Test ROC-AUC (LR P4)")
head(ax, "평가 단위별 AUC", "회색 = 원래 · 색 = 정규화")
fig.legend(handles=[Line2D([], [], marker="o", ls="-", color=CC["ff_st"], ms=9, lw=2.2, label="FF vs ST"),
                    Line2D([], [], marker="o", ls="-", color=CC["ff_sl"], ms=9, lw=2.2, label="FF vs SL"),
                    Line2D([], [], marker="o", ls="", color=C_ORIG, ms=9, label="원래")],
           loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08), fontsize=11.5)
fig.suptitle("경기 단위 정규화 효과 (test)", x=0.06, ha="left", y=1.06, fontsize=16.5, fontweight="bold", color=INK)
save(fig, "fig14_norm_delta.png")
print("ok")
