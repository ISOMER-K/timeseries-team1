"""Final result figures (bar style of fig1), before vs after game-level normalisation.

Final configuration: FF–ST split v2, FF–SL new split, bank A8, LR ladder, game normalisation.
Output: analysis/rq3_modeling/reports/darvish_v9/final/figures/
  F1_ladder_before_after.png     ladder test AUC, original vs normalised (both comparisons)
  F2_delta_ladder.png            ΔAUC of adjacent rungs, original vs normalised
  F3_phase_before_after.png      phase-resolved AUC, original vs normalised
  F4_eval_levels.png             P4 AUC pooled / season / within-game, original vs normalised
  F5_models_final.png            model comparison on normalised inputs (final config)
  F6_confusion_before_after.png  P4 confusion matrices, original vs normalised
  A1_season_share.png, A2_game_scores.png   appendix: why normalise (copied diagnosis figures)
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

R = Path(__file__).resolve().parents[1] / "reports/darvish_v9"
FIN = R / "final"
OUT = FIN / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False, "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
C_MOTION, C_BASE, C_COMB, C_GREY = "#2B6CB0", "#A0A4AB", "#DD7A1F", "#B8BCC3"
EBAR = dict(capsize=4, ecolor="#333", error_kw={"lw": 1.3})
COMPS = {"ff_st": "FF vs ST (스위퍼) — 주 분석 · split v2 · test 232투구 / 25경기",
         "ff_sl": "FF vs SL (슬라이더, 2019–23) — 재현 · 새 split · test 120투구 / 16경기"}
SHORT = {"ff_st": "FF vs ST", "ff_sl": "FF vs SL"}
RUNGS = ["B0", "B1", "P1", "P2", "P3", "P4", "P4+B1"]
LAB = {"B0": "B0\n우연", "B1": "B1\n상황", "P1": "P1\n착지 자세", "P2": "P2\n2장 자세", "P3": "P3\n+궤적",
       "P4": "P4\n+시간", "P4+B1": "P4+B1\n모션+상황"}
ARMS = [("original", C_GREY, "정규화 전"), ("normalised", C_MOTION, "경기 단위 정규화 후")]


def save(fig, n):
    fig.savefig(OUT / n, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def labels(ax, xs, v, top, fs=10.5):
    for x, a, t in zip(xs, v, top):
        ax.text(x, (t if np.isfinite(t) else a) + 0.012, f"{a:.2f}", ha="center", va="bottom", fontsize=fs,
                fontweight="bold")


# ---------------------------------------------------------------- sources
def ladder(comp, arm):
    if comp == "ff_st":
        f = R / ("test/ladder_test.csv" if arm == "original" else "game_norm/test/test_ladder.csv")
        d = pd.read_csv(f).query("comp == 'ff_st'")
    else:
        d = pd.read_csv(R / "ff_sl_resplit/test/test_ladder.csv").query("arm == @arm")
    return d.set_index("rung")


def deltas(comp, arm):
    if comp == "ff_st":
        f = R / ("test/deltas_test.csv" if arm == "original" else "game_norm/test/test_deltas.csv")
        return pd.read_csv(f).query("comp == 'ff_st'")
    return pd.read_csv(R / "ff_sl_resplit/test/test_deltas.csv").query("arm == @arm")


def phase(comp, arm):
    if arm == "normalised":
        return pd.read_csv(FIN / comp / "test/phase_curve_normalised.csv")
    if comp == "ff_st":
        return pd.read_csv(R / "test/phase_curve_test.csv").query("comp == 'ff_st'")
    return pd.read_csv(R / "ff_sl_resplit/test/phase_curve_test.csv")


def p4_preds(comp, arm):
    if comp == "ff_st":
        f = R / ("test/predictions_test.csv" if arm == "original" else "game_norm/test/predictions_test.csv")
        d = pd.read_csv(f).query("comp == 'ff_st'")
        return d.class_id.to_numpy(), d.p_P4.to_numpy(), d.game_pk.to_numpy(), d.video_id.to_numpy()
    d = pd.read_csv(R / "ff_sl_resplit/test/predictions_test.csv")
    col = "p_P4_orig" if arm == "original" else "p_P4_norm"
    return d.class_id.to_numpy(), d[col].to_numpy(), d.game_pk.to_numpy(), d.video_id.to_numpy()


def levels(comp, arm):
    if comp == "ff_st":
        if arm == "original":
            r = pd.read_csv(R / "sl_diagnosis/d2_pooled_vs_within.csv").query("comp=='ff_st' and split=='test' and rung=='P4'").iloc[0]
            sa = pd.read_csv(R / "sl_diagnosis/d7_season_auc.csv").query("comp=='ff_st' and split=='test'")
            return [r.pooled_auc, np.average(sa.auc, weights=sa.n), r.within_game_auc]
        r = pd.read_csv(R / "game_norm/test/test_levels.csv").set_index("comp").loc["ff_st"]
        return [r.pooled, r.season_stratified, r.within_game]
    r = pd.read_csv(R / "ff_sl_resplit/test/test_levels.csv").set_index("arm").loc[arm]
    return [r.pooled, r.season_stratified, r.within_game]


# ---------------------------------------------------------------- F1 ladder before/after
fig, axs = plt.subplots(2, 1, figsize=(12, 10))
for ax, (c, title) in zip(axs, COMPS.items()):
    x = np.arange(len(RUNGS))
    w = 0.38
    for k, (arm, col, lab) in enumerate(ARMS):
        d = ladder(c, arm).loc[RUNGS]
        xs = x + (k - 0.5) * w
        ax.bar(xs, d.auc, width=w, color=col, label=lab, yerr=[d.auc - d.auc_lo, d.auc_hi - d.auc], **EBAR)
        labels(ax, xs, d.auc, d.auc_hi)
    ax.axhline(0.5, ls="--", c="#555", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([LAB[r] for r in RUNGS], fontsize=10.5)
    ax.set_ylim(0.4, 1.08)
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title(title, fontsize=13, loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=11)
fig.suptitle("모델 사다리 Test ROC-AUC: 정규화 전 vs 후 (경기 단위 95% CI)", fontsize=16, fontweight="bold")
fig.tight_layout()
save(fig, "F1_ladder_before_after.png")

# ---------------------------------------------------------------- F2 adjacent ΔAUC
PAIRS = [("B1", "B0"), ("P1", "B1"), ("P2", "P1"), ("P3", "P2"), ("P4", "P3"), ("P4+B1", "P4")]
PL = {("B1", "B0"): "우연 → 상황", ("P1", "B1"): "상황 → 착지 자세", ("P2", "P1"): "자세 1장 → 2장",
      ("P3", "P2"): "자세 2장 → 궤적", ("P4", "P3"): "궤적 → +시간", ("P4+B1", "P4"): "모션 → +상황"}
fig, axs = plt.subplots(2, 1, figsize=(12, 9.5), sharey=True)
for ax, c in zip(axs, COMPS):
    x = np.arange(len(PAIRS))
    w = 0.38
    for k, (arm, col, lab) in enumerate(ARMS):
        dd = deltas(c, arm).set_index(["a", "b"]).loc[PAIRS]
        xs = x + (k - 0.5) * w
        ax.bar(xs, dd.delta_auc, width=w, color=col, label=lab,
               yerr=[dd.delta_auc - dd.lo, dd.hi - dd.delta_auc], **EBAR)
        for xi, (v, lo, hi) in zip(xs, zip(dd.delta_auc, dd.lo, dd.hi)):
            star = "*" if (lo > 0 or hi < 0) else ""
            ax.text(xi, (hi if v >= 0 else lo) + (0.012 if v >= 0 else -0.012), f"{v:+.2f}{star}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=10.5, fontweight="bold")
    ax.axhline(0, c="#333", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([PL[p] for p in PAIRS], fontsize=11)
    ax.set_ylabel("ΔAUC (paired)")
    ax.set_title(SHORT[c], fontsize=14, fontweight="bold", loc="left")
    ax.set_ylim(-0.45, 0.45)
axs[0].legend(frameon=False, loc="upper right", fontsize=11)
fig.suptitle("한 칸 올릴 때 Test AUC 변화 (경기 단위 paired bootstrap 95% CI, * = CI가 0 제외)", fontsize=15,
             fontweight="bold")
fig.tight_layout()
save(fig, "F2_delta_ladder.png")

# ---------------------------------------------------------------- F3 phase before/after
fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, c in zip(axs, COMPS):
    for arm, col, lab in ARMS:
        p = phase(c, arm)
        ax.plot(p.phase, p.auc, color=col, lw=2.2, label=lab)
        ax.fill_between(p.phase, p.lo, p.hi, color=col, alpha=0.15, lw=0)
    ax.axvspan(11, 22, color="#F2EAD3", alpha=0.6, lw=0, zorder=0)
    ax.text(16.5, 0.97, "중반 (RQ2)", ha="center", va="top", fontsize=10.5, color="#7A6A3A")
    ax.axhline(0.5, ls="--", c="#555", lw=1)
    ax.set_xlim(0, 31)
    ax.set_ylim(0.35, 1.0)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 31], ["PKH", "5", "10", "15", "20", "25", "FS"])
    ax.set_xlabel("상대 시점 (PKH → FS, 32구간)")
    ax.set_title(SHORT[c], fontsize=14, fontweight="bold", loc="left")
axs[0].set_ylabel("한 시점만 쓴 Test ROC-AUC (C9 9개)")
axs[0].legend(frameon=False, loc="lower left", fontsize=11)
fig.suptitle("시점별 Test AUC: 정규화 전 vs 후 (띠 = 경기 단위 95% CI)", fontsize=16, fontweight="bold")
fig.tight_layout()
save(fig, "F3_phase_before_after.png")

# ---------------------------------------------------------------- F4 evaluation levels
fig, ax = plt.subplots(figsize=(12, 5.2))
LEV = ["전체", "시즌 내", "경기 내"]
x = np.array([0, 1, 2, 3.6, 4.6, 5.6])
w = 0.38
for k, (arm, col, lab) in enumerate(ARMS):
    v = np.array(levels("ff_st", arm) + levels("ff_sl", arm))
    xs = x + (k - 0.5) * w
    ax.bar(xs, v, width=w, color=col, label=lab)
    labels(ax, xs, v, v)
ax.set_xticks(x)
ax.set_xticklabels(LEV + LEV)
for cx, c in [(1, "ff_st"), (4.6, "ff_sl")]:
    ax.text(cx, -0.13, SHORT[c], transform=ax.get_xaxis_transform(), ha="center", fontsize=13, fontweight="bold")
ax.axhline(0.5, ls="--", c="#555", lw=1)
ax.set_ylim(0.4, 1.05)
ax.set_ylabel("Test ROC-AUC (LR P4)")
ax.legend(frameon=False, loc="upper left", fontsize=11)
fig.suptitle("평가 단위별 P4 AUC: 정규화 전 vs 후", fontsize=16, fontweight="bold")
fig.tight_layout()
save(fig, "F4_eval_levels.png")

# ---------------------------------------------------------------- F5 models (final config)
ORDER = ["LR", "LSTM", "LGBM", "MR", "M7"]
MLAB = {"LR": "로지스틱 회귀\n(P4)", "LSTM": "LSTM\n(seed 5개)", "LGBM": "LightGBM", "MR": "MiniRocket\n+LR",
        "M7": "M7\n순서 제거"}
MCOL = {"LR": C_MOTION, "LSTM": C_COMB, "LGBM": C_COMB, "MR": C_COMB, "M7": C_BASE}
fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
for ax, c in zip(axs, COMPS):
    t = pd.read_csv(FIN / c / "test/models.csv").set_index("model").loc[ORDER]
    x = np.arange(len(ORDER))
    ax.bar(x, t.auc, width=0.62, color=[MCOL[m] for m in ORDER], yerr=[t.auc - t.auc_lo, t.auc_hi - t.auc], **EBAR)
    labels(ax, x, t.auc, t.auc_hi, fs=11)
    seeds = json.loads(t.loc["LSTM", "lstm_seed_auc"])
    ax.scatter(np.full(len(seeds), 1) + np.linspace(-0.15, 0.15, len(seeds)), seeds, s=18, color="#222", zorder=4,
               label="LSTM seed별")
    ax.axhline(t.loc["LR", "auc"], color=C_MOTION, ls=":", lw=1.3)
    ax.axhline(0.5, ls="--", c="#555", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([MLAB[m] for m in ORDER], fontsize=10.5)
    ax.set_ylim(0.4, 1.05)
    ax.set_title(SHORT[c], fontsize=14, fontweight="bold", loc="left")
axs[0].set_ylabel("Test ROC-AUC")
axs[0].legend(frameon=False, loc="upper right", fontsize=10.5)
fig.suptitle("모델 비교 (경기 단위 정규화 입력, 최종 구성, 경기 단위 95% CI)", fontsize=16, fontweight="bold")
fig.tight_layout()
save(fig, "F5_models_final.png")

# ---------------------------------------------------------------- F6 confusion before/after
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f1f6fd", "#2B6CB0", "#0d3f7f"])
fig, axs = plt.subplots(2, 2, figsize=(10, 9))
for i, c in enumerate(COMPS):
    other = "ST" if c == "ff_st" else "SL"
    for j, (arm, _, lab) in enumerate(ARMS):
        y, p, _, _ = p4_preds(c, arm)
        cm = confusion_matrix(y, (p >= 0.5).astype(int), labels=[0, 1])
        pct = cm / cm.sum(1, keepdims=True)
        ax = axs[i, j]
        ax.imshow(pct, cmap=cmap, vmin=0, vmax=1)
        for (a, b), n in np.ndenumerate(cm):
            ax.text(b, a, f"{pct[a, b]:.0%}\n({n})", ha="center", va="center", fontsize=13,
                    color="white" if pct[a, b] >= 0.4 else "#111")
        ax.set_xticks([0, 1], ["FF", other])
        ax.set_yticks([0, 1], ["FF", other])
        ax.set_xlabel("예측")
        ax.set_ylabel("실제")
        ax.set_title(f"{SHORT[c]} · {lab}", fontsize=12.5)
        for s in ax.spines.values():
            s.set_visible(False)
fig.suptitle("LR P4 혼동행렬: 정규화 전 vs 후 (test, 임계값 0.5, 행 기준 %)", fontsize=15, fontweight="bold")
fig.tight_layout()
save(fig, "F6_confusion_before_after.png")

# ---------------------------------------------------------------- appendix (diagnosis)
shutil.copy(R / "figures/fig11_season_share.png", OUT / "A1_season_share.png")
shutil.copy(R / "figures/fig12_game_scores.png", OUT / "A2_game_scores.png")
print("ok")

# ---------------------------------------------------------------- A3 downsampling + count pattern (robustness)
DS = FIN / "downsample"
if (DS / "summary_ff_sl.csv").exists():
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parent))
    import common as _c
    _nm = pd.read_csv(R / "ff_sl_resplit/game_assignment.csv").set_index("game_pk").split_new.to_dict()
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.6), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    SCH = [("none (full)", "전체 사용"), ("global 1:1", "전체 1:1"), ("within-game 1:1", "경기 내 1:1")]
    MOD = [("B1", C_COMB, "B1 상황"), ("P4_orig", C_GREY, "P4 정규화 전"), ("P4_norm", C_MOTION, "P4 정규화 후")]
    for ax, c in zip(axs[:2], ["ff_st", "ff_sl"]):
        s = pd.read_csv(DS / f"summary_{c}.csv").set_index(["scheme", "model"])
        x = np.arange(len(SCH))
        w = 0.26
        for k, (mk, col, lab) in enumerate(MOD):
            v = np.array([s.loc[(sc, mk), "auc"] for sc, _ in SCH])
            lo = np.array([s.loc[(sc, mk), "auc_lo"] for sc, _ in SCH])
            hi = np.array([s.loc[(sc, mk), "auc_hi"] for sc, _ in SCH])
            xs = x + (k - 1) * w
            ax.bar(xs, v, width=w, color=col, label=lab, yerr=[v - lo, hi - v], **EBAR)
            labels(ax, xs, v, hi, fs=10)
        ax.axhline(0.5, ls="--", c="#555", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lab}\n(test FF {s.loc[(sc, 'B1'), 'test_ff_share']:.0%})" for sc, lab in SCH], fontsize=10.5)
        ax.set_ylim(0.4, 1.05)
        ax.set_title(SHORT[c], fontsize=14, fontweight="bold", loc="left")
    axs[0].set_ylabel("Test ROC-AUC (200회 평균, 막대 = 2.5–97.5%)")
    axs[0].legend(frameon=False, loc="upper left", fontsize=10.5)
    ax = axs[2]
    states = [("behind", "투수 불리\n(볼 > 스트라이크)"), ("even", "같음"), ("ahead", "투수 유리\n(스트라이크 > 볼)")]
    for k, (c, col) in enumerate([("ff_st", C_BASE), ("ff_sl", C_COMB)]):
        u = _c.uid_table(c, "A8")
        if c == "ff_sl":
            u["split"] = [_nm.get(g, s_) for g, s_ in zip(u.game_pk, u.split)]
        x_ = u[u[_c.COMPS[c][1]] == 1]
        st = np.where(x_.balls > x_.strikes, "behind", np.where(x_.balls < x_.strikes, "ahead", "even"))
        sh = [x_.class_id[st == s_].mean() for s_, _ in states]
        n_ = [(st == s_).sum() for s_, _ in states]
        xs = np.arange(3) + (k - 0.5) * 0.38
        ax.bar(xs, sh, width=0.38, color=col, label=f"{SHORT[c]} ({'ST' if c == 'ff_st' else 'SL'} 비율)")
        for xi, v, n in zip(xs, sh, n_):
            ax.text(xi, v + 0.015, f"{v:.0%}\n(n={n})", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels([lab for _, lab in states], fontsize=10.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("변화구 비율")
    ax.set_title("볼카운트 상황별 변화구 비율", fontsize=14, fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=10.5)
    fig.suptitle("다운샘플링 점검과 볼카운트 패턴 (test, 200회 무작위 추출)", fontsize=16, fontweight="bold")
    fig.tight_layout()
    save(fig, "A3_downsampling_count.png")
    print("A3 ok")
