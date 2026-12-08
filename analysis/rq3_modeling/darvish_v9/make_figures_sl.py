"""FF–SL diagnosis figures (data only; read-only on sl_diagnosis CSVs).

fig10_auc_levels.png       pooled vs season-stratified vs within-game AUC (LR P4), validation & test
fig11_season_share.png     slider/sweeper share by season in each split
fig12_game_scores.png      per game: class share vs mean P4 score (FF–SL), validation vs test
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

R = Path(__file__).resolve().parents[1] / "reports/darvish_v9"
D = R / "sl_diagnosis"
OUT = R / "figures"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8d8c86", "#e6e5e0", "#ffffff"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"  # dataviz categorical slots 1–3 (all-pairs safe)
plt.rcParams.update({
    "font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False, "font.size": 12.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 200})
COMPS = {"ff_st": ("FF vs ST (스위퍼)", "주 분석"), "ff_sl": ("FF vs SL (슬라이더, 2019–23)", "재현")}


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


def head(ax, c, extra=""):
    ax.set_title(f"{COMPS[c][0]}\n", loc="left", fontsize=14, fontweight="bold", color=INK)
    ax.text(0, 1.015, COMPS[c][1] + extra, transform=ax.transAxes, fontsize=11, color=INK2)


# ---------------------------------------------------------------- fig10
d2 = pd.read_csv(D / "d2_pooled_vs_within.csv").query("rung == 'P4'")
sa = pd.read_csv(D / "d7_season_auc.csv")
strat = sa.groupby(["comp", "split"]).apply(lambda x: np.average(x.auc, weights=x.n), include_groups=False)
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, gridspec_kw={"wspace": 0.08})
KINDS = [("pooled_auc", "전체 (pooled)", C1, "o"), ("season", "시즌 내 (season-stratified)", C2, "s"),
         ("within_game_auc", "경기 내 (within-game)", C3, "D")]
ROWY = {}
for i, sp in enumerate(["validation", "test"]):
    for j in range(3):
        ROWY[(sp, j)] = -(i * 4 + j)
for ax, c in zip(axs, COMPS):
    for sp in ["validation", "test"]:
        r = d2[(d2.comp == c) & (d2.split == sp)].iloc[0]
        vals = [r.pooled_auc, strat[(c, sp)], r.within_game_auc]
        for j, (v, (_, lab, colr, mk)) in enumerate(zip(vals, KINDS)):
            y = ROWY[(sp, j)]
            ax.plot([0.6, v], [y, y], color=GRID, lw=1.2, zorder=1)
            ax.scatter(v, y, s=120, marker=mk, color=colr, edgecolor=SURF, lw=1.8, zorder=3)
            ax.text(v + 0.008, y, f"{v:.2f}", va="center", ha="left", fontsize=11, color=INK)
    ax.set_yticks([ROWY[(sp, j)] for sp in ["validation", "test"] for j in range(3)],
                  [f"{'Validation' if sp == 'validation' else 'Test'} · {KINDS[j][1].split(' (')[0]}"
                   for sp in ["validation", "test"] for j in range(3)])
    ax.set_xlim(0.6, 0.95)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("ROC-AUC (LR P4)")
    head(ax, c)
fig.legend(handles=[Line2D([], [], marker=mk, ls="", color=colr, ms=10, label=lab) for _, lab, colr, mk in KINDS],
           loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08), fontsize=11.5)
fig.suptitle("평가 단위별 ROC-AUC", x=0.06, ha="left", y=1.06, fontsize=16.5, fontweight="bold", color=INK)
save(fig, "fig10_auc_levels.png")

# ---------------------------------------------------------------- fig11
ss = pd.read_csv(D / "d7_season_share.csv")
SPL = [("train", "Train", C1), ("validation", "Validation", C2), ("test", "Test", C3)]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, gridspec_kw={"wspace": 0.08,
                                                                             "width_ratios": [8, 5]})
for ax, c in zip(axs, COMPS):
    x = ss[ss.comp == c]
    seasons = sorted(x.season.unique())
    for k, (sp, lab, colr) in enumerate(SPL):
        t = x[x.split == sp].set_index("season").reindex(seasons)
        off = (k - 1) * 0.12
        small = (t.n < 5).to_numpy()  # n < 5: hollow marker, not joined by the line
        line = t.slider_share.where(~small)
        ax.plot(np.array(seasons) + off, line, color=colr, lw=1.6, alpha=0.9, zorder=2)
        xs = np.array(seasons) + off
        ax.scatter(xs[~small], t.slider_share[~small], s=12 + t.n[~small] * 1.1, color=colr, edgecolor=SURF,
                   lw=1.2, zorder=3)
        ax.scatter(xs[small], t.slider_share[small], s=40, facecolor=SURF, edgecolor=colr, lw=1.4, zorder=3)
    ax.set_xticks(seasons)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("시즌")
    head(ax, c, " · 점 크기 = 투구 수 · 빈 점 = 5투구 미만")
axs[0].set_ylabel("변화구(ST/SL) 비율")
fig.legend(handles=[Line2D([], [], marker="o", color=colr, lw=1.6, ms=9, mec=SURF, label=lab) for _, lab, colr in SPL],
           loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08), fontsize=11.5)
fig.suptitle("시즌별 변화구 비율 (split별)", x=0.06, ha="left", y=1.07, fontsize=16.5, fontweight="bold", color=INK)
save(fig, "fig11_season_share.png")

# ---------------------------------------------------------------- fig12
gm = pd.read_csv(D / "d3_games.csv").query("comp == 'ff_sl'")
u_season = pd.read_csv(D / "d7_season_share.csv")  # only for legend context
# season per game from predictions + uid
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import uid_table  # noqa: E402
gs = uid_table("ff_sl", "A8").drop_duplicates("game_pk").set_index("game_pk").season
gm["season"] = gm.g.map(gs)
fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, sp in zip(axs, ["validation", "test"]):
    x = gm[gm.split == sp]
    is19 = x.season == 2019
    for msk, colr, lab in [(~is19, C1, "2020–23 경기"), (is19, C2, "2019 경기")]:
        ax.scatter(x.share[msk], x.score[msk], s=25 + x.n[msk] * 9, color=colr, alpha=0.85,
                   edgecolor=SURF, lw=1.5, zorder=3, label=lab)
    ax.axhline(0, color=MUTED, lw=1, zorder=1)
    ax.set_xlim(-0.05, 1.05)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("경기 내 슬라이더 비율")
    ax.set_title(f"FF vs SL · {'Validation' if sp == 'validation' else 'Test'}\n", loc="left",
                 fontsize=14, fontweight="bold", color=INK)
    ax.text(0, 1.015, f"{len(x)}경기 · 점 크기 = 투구 수", transform=ax.transAxes, fontsize=11, color=INK2)
axs[0].set_ylabel("경기 평균 P4 점수 (logit, 높을수록 SL)")
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C1, ms=10, label="2020–23 경기"),
                    Line2D([], [], marker="o", ls="", color=C2, ms=10, label="2019 경기")],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.08), fontsize=11.5)
fig.suptitle("경기별 슬라이더 비율과 평균 예측 점수 (LR P4)", x=0.06, ha="left", y=1.07, fontsize=16.5,
             fontweight="bold", color=INK)
save(fig, "fig12_game_scores.png")
print("ok")
