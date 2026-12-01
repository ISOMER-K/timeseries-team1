"""Presentation figures for Darvish RQ3 (read-only on CSVs)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

R = Path("/Users/changmin/Desktop/projects/timeseries-team1/analysis/rq3_modeling/reports/darvish_v9")
OUT = R / "figures"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "AppleGothic", "axes.unicode_minus": False,
                     "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "figure.dpi": 100})
C_MOTION, C_BASE, C_COMB = "#2B6CB0", "#A0A4AB", "#DD7A1F"
C_VAL = "#5A5A5A"
COMPS = {"ff_st": "FF vs ST (스위퍼) — 주 분석", "ff_sl": "FF vs SL (슬라이더, 2019–23) — 재현"}
RUNGS = ["B0", "B1", "P1", "P2", "P3", "P4", "P4+B1"]
LAB = {"B0": "B0\n우연", "B1": "B1\n상황", "P1": "P1\n착지 자세", "P2": "P2\n2장 자세",
       "P3": "P3\n+궤적", "P4": "P4\n+시간", "P4+B1": "P4+B1\n모션+상황"}
def rc(r): return C_BASE if r in ("B0", "B1") else (C_COMB if r == "P4+B1" else C_MOTION)
def save(fig, n): fig.savefig(OUT / n, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# 1 ladder
L = pd.read_csv(R / "test/ladder_test.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
for ax, (c, t) in zip(axs, COMPS.items()):
    d = L[L.comp == c].set_index("rung").loc[RUNGS]
    x = np.arange(len(RUNGS))
    ax.bar(x, d.auc, color=[rc(r) for r in RUNGS], width=0.65,
           yerr=[d.auc - d.auc_lo, d.auc_hi - d.auc], capsize=4, ecolor="#333", error_kw={"lw": 1.3})
    ax.axhline(0.5, ls="--", c="#555", lw=1)
    for xi, (a, hi) in enumerate(zip(d.auc, d.auc_hi)):
        ax.text(xi, hi + 0.015, f"{a:.2f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([LAB[r] for r in RUNGS], fontsize=10.5)
    ax.set_title(t, fontsize=13); ax.set_ylim(0.4, 1.05)
axs[0].set_ylabel("Test ROC-AUC")
fig.suptitle("모델 사다리: Test ROC-AUC (경기 단위 95% CI)", fontsize=16, fontweight="bold")
fig.tight_layout(); save(fig, "fig1_ladder_auc.png")

# 2 forest
D = pd.read_csv(R / "test/deltas_test.csv")
pairs = list(dict.fromkeys(zip(D.a, D.b)))
fig, ax = plt.subplots(figsize=(12, 5.5))
cc = {"ff_st": C_MOTION, "ff_sl": C_COMB}; off = {"ff_st": -0.17, "ff_sl": 0.17}
for c in COMPS:
    for i, (a, b) in enumerate(pairs):
        r = D[(D.comp == c) & (D.a == a) & (D.b == b)].iloc[0]
        y = len(pairs) - 1 - i + off[c]
        sig = r.lo > 0 or r.hi < 0
        ax.errorbar(r.delta_auc, y, xerr=[[r.delta_auc - r.lo], [r.hi - r.delta_auc]], fmt="o",
                    color=cc[c], mfc=cc[c] if sig else "white", mew=1.8, ms=8, capsize=3, lw=1.8,
                    label=("FF vs ST" if c == "ff_st" else "FF vs SL") if i == 0 else None)
ax.axvline(0, c="#333", lw=1.2)
ax.set_yticks(range(len(pairs))); ax.set_yticklabels([f"{a} – {b}" for a, b in pairs][::-1])
ax.set_xlabel("ΔAUC (95% 경기 단위 CI)   ● CI가 0 제외 / ○ CI가 0 포함")
ax.set_title("한 칸 올릴 때 AUC 변화", fontsize=16, fontweight="bold")
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2); ax.grid(axis="x", alpha=.25)
fig.tight_layout(); save(fig, "fig2_delta_auc.png")

# 3 phase curve
T = pd.read_csv(R / "test/phase_curve_test.csv"); V = pd.read_csv(R / "val/v5_phase_curve_val.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
for ax, (c, t) in zip(axs, COMPS.items()):
    ax.axvspan(11, 22, color="#EEE6D0", alpha=.7, lw=0)
    ax.text(16.5, 0.985, "중반 (RQ2)", ha="center", va="top", fontsize=11, color="#7a6a3a")
    d = T[T.comp == c].sort_values("phase"); v = V[V.comp == c].sort_values("phase")
    ax.fill_between(d.phase, d.lo, d.hi, color=C_MOTION, alpha=.2, lw=0)
    ax.plot(d.phase, d.auc, c=C_MOTION, lw=2.5, label="Test (95% CI)")
    ax.plot(v.phase, v.auc, c=C_VAL, lw=1.2, ls="--", label="Validation")
    ax.axhline(0.5, ls=":", c="#555", lw=1)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 31]); ax.set_xticklabels(["PKH", 5, 10, 15, 20, 25, "FS"])
    ax.set_xlim(0, 31); ax.set_ylim(0.4, 1.0); ax.set_xlabel("위상 (PKH → FS)"); ax.set_title(t, fontsize=13)
    ax.legend(frameon=False, loc="upper left", fontsize=11)
axs[0].set_ylabel("단일 위상 ROC-AUC")
fig.suptitle("위상별 AUC: 동작의 어느 구간에서 구종이 갈리나", fontsize=16, fontweight="bold")
fig.tight_layout(); save(fig, "fig3_phase_curve.png")

# 4 confusion
K = pd.read_csv(R / "test/confusion_test.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 5.5))
for ax, (c, nm) in zip(axs, [("ff_st", "ST"), ("ff_sl", "SL")]):
    r = K[(K.comp == c) & (K.rung == "P4")].iloc[0]
    M = np.array([[r.tn, r.fp], [r.fn, r.tp]], float); P = M / M.sum(1, keepdims=True)
    ax.imshow(P, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(M[i,j])}\n{P[i,j]*100:.0f}%", ha="center", va="center", fontsize=20,
                    fontweight="bold", color="white" if P[i, j] > .45 else "#222")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["FF", nm]); ax.set_yticks([0, 1]); ax.set_yticklabels(["FF", nm])
    ax.set_xlabel("예측"); ax.set_ylabel("실제"); ax.set_title(f"FF vs {nm}  (P4, n={int(M.sum())})", fontsize=14)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
fig.suptitle("P4 혼동행렬 (Test, 행 기준 %)", fontsize=16, fontweight="bold")
fig.tight_layout(); save(fig, "fig4_confusion.png")

# 5 sensitivity
S = pd.read_csv(R / "val/v6_sensitivity_val.csv")
fig, ax = plt.subplots(figsize=(12, 5.5))
n = len(S)
for i, r in S.iterrows():
    y = n - 1 - i; ref = "reference" in r.sensitivity
    col = C_BASE if ref else C_MOTION
    if pd.notna(r.auc_lo):
        ax.errorbar(r.auc, y, xerr=[[r.auc - r.auc_lo], [r.auc_hi - r.auc]], fmt="D" if ref else "o",
                    color=col, ms=9, capsize=3, lw=1.8)
    else:
        ax.plot(r.auc, y, "D" if ref else "o", color=col, ms=9, mfc="white", mew=2)
    ax.text(1.0, y, f"{r.auc:.2f} (n={int(r.n)})", va="center", fontsize=10.5, color="#333")
main = S.loc[S.sensitivity.str.startswith("main"), "auc"].iloc[0]
ax.axvline(main, c=C_BASE, ls="--", lw=1); ax.axvline(0.5, c="#555", ls=":", lw=1)
lab = [s.replace("->", "→").replace(" (reference)", " ◆").replace("(reference for C9-only rows below)", "◆") for s in S.sensitivity]
ax.set_yticks(range(n)); ax.set_yticklabels(lab[::-1], fontsize=10.5)
ax.set_xlim(0.45, 1.12); ax.set_xticks([.5, .6, .7, .8, .9, 1.0])
ax.set_xlabel("Validation ROC-AUC (95% CI)   ◆ 기준(reference) / 속이 빈 점: CI 없음")
ax.set_title("민감도 분석 (validation)", fontsize=16, fontweight="bold")
ax.grid(axis="x", alpha=.25)
fig.tight_layout(); save(fig, "fig5_sensitivity.png")
