"""Figures for the extra-model comparison (read-only on result CSVs).

fig6_model_comparison.png  dot + 95% CI per model (test), validation as hollow marker, LR CI band
fig7_delta_vs_lr.png       ΔAUC vs LR (test filled, validation hollow) + order control (P3 – M7)
fig8_confusion_models.png  appendix: confusion matrices (test, threshold 0.5) for every model

Palette (dataviz reference, light): LR = blue #2a78d6 (reference), order control M7 = orange #eb6834,
other models = neutral ink #52514e (named on the axis, so colour is never the only cue).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

R = Path(__file__).resolve().parents[1] / "reports/darvish_v9"
E = R / "extra_models"
OUT = R / "figures"

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8d8c86", "#e6e5e0"
BLUE, ORANGE, SURF = "#2a78d6", "#eb6834", "#ffffff"
plt.rcParams.update({
    "font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False, "font.size": 12.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 200})

COMPS = {"ff_st": ("FF vs ST (스위퍼)", "주 분석 · test 232투구 / 25경기"),
         "ff_sl": ("FF vs SL (슬라이더, 2019–23)", "재현 · test 135투구 / 17경기")}
ORDER = ["LR_P4", "MR", "LSTM", "LGBM", "M7"]
LABEL = {"LR_P4": "로지스틱 회귀\n(P4)", "MR": "MiniRocket + LR", "LSTM": "LSTM\n(seed 5개 평균)",
         "LGBM": "LightGBM", "M7": "M7\n(순서 제거 요약)"}
COLOR = {"LR_P4": BLUE, "M7": ORANGE}


def col(m):
    return COLOR.get(m, INK2)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


test = pd.read_csv(E / "test/test_models.csv")
val = pd.read_csv(E / "val_models.csv")

# ---------------------------------------------------------------- fig6
fig, axs = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, (c, (title, sub)) in zip(axs, COMPS.items()):
    t = test[test.comp == c].set_index("model")
    v = val[val.comp == c].set_index("model")
    lr = t.loc["LR_P4"]
    ax.axvspan(lr.auc_lo, lr.auc_hi, color=BLUE, alpha=0.08, lw=0, zorder=0)
    ax.axvline(lr.auc, color=BLUE, lw=1.2, ls=(0, (4, 3)), alpha=0.8, zorder=1)
    for i, m in enumerate(ORDER):
        y = len(ORDER) - 1 - i
        r, cm = t.loc[m], col(m)
        ax.plot([r.auc_lo, r.auc_hi], [y, y], color=cm, lw=2.2, solid_capstyle="round", zorder=3)
        ax.plot([v.loc[m, "auc"], r.auc], [y, y], color=MUTED, lw=1, ls=":", zorder=2)
        ax.scatter(v.loc[m, "auc"], y, s=70, marker="D", facecolor=SURF, edgecolor=MUTED, lw=1.6, zorder=4)
        ax.scatter(r.auc, y, s=110, color=cm, edgecolor=SURF, lw=2, zorder=5)
        if m == "LSTM":
            seeds = json.loads(r.lstm_seed_auc)
            ax.scatter(seeds, [y - 0.22] * len(seeds), s=18, marker="|", color=INK2, lw=1.4, zorder=4)
        ax.text(0.995, y, f"{r.auc:.2f}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=12.5, color=INK, fontweight="bold" if m == "LR_P4" else "normal")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(-0.7, len(ORDER) - 0.4)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([LABEL[m] for m in ORDER][::-1])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("ROC-AUC")
    ax.set_title(f"{title}\n", loc="left", fontsize=14, fontweight="bold", color=INK)
    ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=11, color=INK2)
handles = [Line2D([], [], marker="o", ls="-", color=INK2, ms=9, lw=2.2, label="Test AUC · 경기 단위 95% CI"),
           Line2D([], [], marker="D", ls="", mfc=SURF, mec=MUTED, mew=1.6, ms=7, label="Validation AUC"),
           Line2D([], [], marker="|", ls="", color=INK2, ms=9, mew=1.4, label="LSTM seed별 test"),
           plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.15, label="LR 기준 95% CI")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=11.5)
fig.suptitle("모델별 ROC-AUC (경기 단위 95% CI)",
             x=0.06, ha="left", y=1.04, fontsize=16.5, fontweight="bold", color=INK)
save(fig, "fig6_model_comparison.png")

# ---------------------------------------------------------------- fig7
td = pd.read_csv(E / "test/test_deltas.csv")
vd = pd.read_csv(E / "val_deltas.csv")
ROWS = [("LGBM", "LR_P4", "LightGBM – LR"), ("MR", "LR_P4", "MiniRocket – LR"), ("LSTM", "LR_P4", "LSTM – LR"),
        ("LR_P3", "M7", "LR P3 – M7")]
fig, axs = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, (c, (title, sub)) in zip(axs, COMPS.items()):
    for i, (a, b, lab) in enumerate(ROWS):
        y = len(ROWS) - 1 - i + (0 if i < 3 else -0.35)
        r = td[(td.comp == c) & (td.a == a) & (td.b == b)].iloc[0]
        q = vd[(vd.comp == c) & (vd.a == a) & (vd.b == b)].iloc[0]
        cm = ORANGE if b == "M7" else INK2
        sig = r.lo > 0 or r.hi < 0
        ax.plot([r.lo, r.hi], [y, y], color=cm, lw=2.2, solid_capstyle="round", zorder=3)
        ax.plot([q.delta_auc, r.delta_auc], [y, y], color=MUTED, lw=1, ls=":", zorder=2)
        ax.scatter(q.delta_auc, y, s=70, marker="D", facecolor=SURF, edgecolor=MUTED, lw=1.6, zorder=4)
        ax.scatter(r.delta_auc, y, s=110, color=cm if sig else SURF, edgecolor=cm, lw=2, zorder=5)
        ax.text(0.995, y, f"{r.delta_auc:+.3f}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=12, color=INK)
    ax.axvline(0, color=INK, lw=1.1, zorder=1)
    ax.axhline(0.32, color=GRID, lw=1)
    ax.set_xlim(-0.22, 0.22)
    ax.set_yticks([3, 2, 1, -0.35])
    ax.set_yticklabels([r[2] for r in ROWS])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("ΔAUC")
    ax.set_title(f"{title}\n", loc="left", fontsize=14, fontweight="bold", color=INK)
    ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=11, color=INK2)
handles = [Line2D([], [], marker="o", ls="-", color=INK2, ms=9, lw=2.2, label="Test Δ · CI가 0 제외"),
           Line2D([], [], marker="o", ls="-", mfc=SURF, color=INK2, ms=9, lw=2.2, label="Test Δ · CI가 0 포함"),
           Line2D([], [], marker="D", ls="", mfc=SURF, mec=MUTED, mew=1.6, ms=7, label="Validation Δ")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=11.5)
fig.suptitle("모델 간 ΔAUC (경기 단위 paired bootstrap 95% CI)",
             x=0.06, ha="left", y=1.04, fontsize=16.5, fontweight="bold", color=INK)
save(fig, "fig7_delta_vs_lr.png")

# ---------------------------------------------------------------- fig8 (appendix)
P = pd.read_csv(E / "test/predictions_test.csv")
fig, axs = plt.subplots(2, 5, figsize=(15, 6.6), gridspec_kw={"wspace": 0.12, "hspace": 0.62})
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue1", ["#f1f6fd", "#2a78d6", "#0d3f7f"])
for row, c in enumerate(COMPS):
    d = P[P.comp == c]
    other = "ST" if c == "ff_st" else "SL"
    for j, m in enumerate(ORDER):
        ax = axs[row, j]
        yhat = (d[f"p_{m}"] >= 0.5).astype(int)
        cm = pd.crosstab(d.class_id, yhat).reindex(index=[0, 1], columns=[0, 1], fill_value=0).to_numpy()
        pct = cm / cm.sum(1, keepdims=True)
        ax.imshow(pct, cmap=cmap, vmin=0, vmax=1)
        for (i, k), n in np.ndenumerate(cm):
            ax.text(k, i, f"{pct[i, k]:.0%}\n({n})", ha="center", va="center", fontsize=11.5,
                    color=SURF if pct[i, k] >= 0.40 else INK)
        ax.set_xticks([0, 1], ["FF", other])
        ax.set_yticks([0, 1], ["FF", other] if j == 0 else ["", ""])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(LABEL[m].replace("\n", " "), fontsize=11, color=INK2, pad=6)
        if j == 0:
            ax.set_ylabel("실제", fontsize=11, color=INK2)
            ax.text(-0.62, 1.24, COMPS[c][0], transform=ax.transAxes, fontsize=13, fontweight="bold", color=INK)
        if row == 1:
            ax.set_xlabel("예측", fontsize=11, color=INK2)
fig.suptitle("모델별 혼동행렬 (test, 임계값 0.5, 행 기준 %)", x=0.06, ha="left", y=1.0,
             fontsize=16, fontweight="bold", color=INK)
save(fig, "fig8_confusion_models.png")

# ---------------------------------------------------------------- fig9 LSTM seeds
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, gridspec_kw={"wspace": 0.14})
for ax, (c, (title, sub)) in zip(axs, COMPS.items()):
    sv = pd.read_csv(E / f"lstm_seeds_val_{c}.csv").sort_values("seed")
    st = json.loads(test[(test.comp == c) & (test.model == "LSTM")].iloc[0].lstm_seed_auc)
    ens_t = test[(test.comp == c) & (test.model == "LSTM")].iloc[0].auc
    ens_v = val[(val.comp == c) & (val.model == "LSTM")].iloc[0].auc
    lr_t = test[(test.comp == c) & (test.model == "LR_P4")].iloc[0].auc
    x = sv.seed.to_numpy()
    ax.plot(x, sv.val_auc, color=MUTED, lw=1.5, marker="D", ms=7, mfc=SURF, mew=1.6)
    ax.plot(x, st, color=INK2, lw=2, marker="o", ms=8, mec=SURF, mew=1.5)
    lines = sorted([(ens_v, MUTED, (0, (2, 2))), (ens_t, INK2, (0, (5, 3))), (lr_t, BLUE, "-")], key=lambda t: t[0])
    ty = [t[0] for t in lines]
    for i in range(1, len(ty)):  # dodge labels at least 0.012 apart
        ty[i] = max(ty[i], ty[i - 1] + 0.012)
    for (yv, cc, ls), yt in zip(lines, ty):
        ax.axhline(yv, color=cc, lw=1.2, ls=ls)
        ax.text(4.32, yt, f"{yv:.3f}", va="center", ha="left", fontsize=10.5, color=cc if cc != MUTED else INK2)
    ax.set_xticks(x, [f"seed {i}" for i in x])
    ax.set_xlim(-0.3, 4.3)
    ax.set_ylim(0.6, 0.95)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(True)
    ax.set_title(f"{title}\n", loc="left", fontsize=14, fontweight="bold", color=INK)
    ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=11, color=INK2)
handles = [Line2D([], [], color=MUTED, lw=1.5, marker="D", ms=7, mfc=SURF, mew=1.6, label="Validation (seed별)"),
           Line2D([], [], color=INK2, lw=2, marker="o", ms=8, mec=SURF, label="Test (seed별)"),
           Line2D([], [], color=MUTED, lw=1.2, ls=(0, (2, 2)), label="Validation · 5개 평균 예측"),
           Line2D([], [], color=INK2, lw=1.2, ls=(0, (5, 3)), label="Test · 5개 평균 예측"),
           Line2D([], [], color=BLUE, lw=1.2, label="LR P4 test")]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.08), fontsize=11)
axs[0].set_ylabel("ROC-AUC")
fig.suptitle("LSTM seed별 ROC-AUC", x=0.06, ha="left", y=1.06, fontsize=16.5, fontweight="bold", color=INK)
save(fig, "fig9_lstm_seeds.png")
print("ok")
