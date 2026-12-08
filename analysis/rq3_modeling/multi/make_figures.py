"""Figures for the 6-comparison RQ3 run (PLAN F). fig1 bar style, data-only titles.

  ts_env/bin/python -I analysis/rq3_modeling/multi/make_figures.py
Output: analysis/rq3_modeling/reports/multi_v3/figures/
  G1_ladder_all.png         normalised LR ladder, test AUC ± 95% CI, six comparisons
  G2_before_after.png       raw vs game-normalised, B1 / P2 / P4
  G3_baselines.png          T0 timing · S0 season · H1 previous pitch · B1 context · P4 motion
  G4_prev_pitch_delta.png   ΔAUC from adding the previous pitch (B1+H1–B1, P4+B1+H1–P4+B1)
  G5_count_ablation.png     validation AUC: B1 · B1 without count · count only
  G6_trajectories_<pitcher>.png  aligned C9 joint angles PKH→FS, mean ± IQR by pitch type (train main)
  G7_effect_size.png        |Cohen d| per C9 feature × phase (train main)
  G8_phase_curve.png        phase-resolved test AUC (normalised C9)
  G9_models.png             LR P4 · LR P3 · M7 · LightGBM (+ MiniRocket · LSTM for Darvish FF pairs)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

R = D.OUT
DV = D.REPO / "analysis/rq3_modeling/reports/darvish_v9"
OUT = R / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "axes.unicode_minus": False, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
C_MOTION, C_BASE, C_COMB, C_GREY = "#2B6CB0", "#A0A4AB", "#DD7A1F", "#B8BCC3"
C_TIME, C_SEASON, C_PREV = "#7A5195", "#5F8F6B", "#C0504D"
TYPE_COL = {"FF": "#C0504D", "ST": "#2B6CB0", "SL": "#5F8F6B", "SI": "#DD7A1F"}
COMPS = list(D.SPECS)
TITLE = {"darvish_ff_st": "Darvish FF vs ST", "darvish_ff_sl": "Darvish FF vs SL",
         "darvish_st_sl": "Darvish ST vs SL", "cueto_ff_sl": "Cueto FF vs SL",
         "cueto_ff_si": "Cueto FF vs SI", "cueto_sl_si": "Cueto SL vs SI"}
RUNGS = ["B0", "B1", "P1", "P2", "P3", "P4", "P4+B1"]
RLAB = {"B0": "B0\nchance", "B1": "B1\ncontext", "P1": "P1\nFS pose", "P2": "P2\n2 poses", "P3": "P3\ntrajectory",
        "P4": "P4\n+timing", "P4+B1": "P4+B1"}
EB = dict(capsize=3, ecolor="#333", error_kw={"lw": 1.1})


def save(fig, n):
    fig.savefig(OUT / n, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bars(ax, xs, df, cols, width=0.8, fs=9):
    yerr = np.vstack([df.auc - df.auc_lo, df.auc_hi - df.auc]).clip(0)
    ax.bar(xs, df.auc, width, color=cols, yerr=yerr, **EB)
    for x, a, h in zip(xs, df.auc, df.auc_hi):
        ax.text(x, (h if np.isfinite(h) else a) + 0.012, f"{a:.2f}", ha="center", va="bottom", fontsize=fs, fontweight="bold")


def chance(ax):
    ax.axhline(0.5, color="#666", lw=0.9, ls="--", zorder=0)


def test_n(comp):
    d = ladder(comp, "norm")
    return int(d.loc["B0", "n"]), int(d.loc["B0", "n_pos"])


# ---------------------------------------------------------------- sources
def ladder(comp, arm):
    """Test ladder indexed by rung; arm 'norm' or 'raw'."""
    if comp == "darvish_ff_st":
        f = DV / ("game_norm/test/test_ladder.csv" if arm == "norm" else "test/ladder_test.csv")
        return pd.read_csv(f).query("comp == 'ff_st'").set_index("rung")
    if comp == "darvish_ff_sl":
        a = "normalised" if arm == "norm" else "original"
        return pd.read_csv(DV / "ff_sl_resplit/test/test_ladder.csv").query("arm == @a").set_index("rung")
    return pd.read_csv(R / comp / f"core/test/ladder_{arm}.csv").set_index("model")


def extra(comp):
    return pd.read_csv(R / comp / "extra/test/test.csv").set_index("model")


def models(comp):
    if comp.startswith("darvish_ff"):
        d = pd.read_csv(DV / f"final/{D.SPECS[comp]['locked']}/test/models.csv").set_index("model")
        return d.rename(index={"LR": "LR_P4"})
    d = pd.read_csv(R / comp / "core/test/models.csv").set_index("model")
    m2 = R / comp / "models2/test/models.csv"  # MiniRocket / LSTM (PLAN_models2)
    if m2.exists():
        d = pd.concat([d, pd.read_csv(m2).set_index("model").loc[["MR", "LSTM"]]])
    return d


def phase(comp):
    if comp.startswith("darvish_ff"):
        return pd.read_csv(DV / f"final/{D.SPECS[comp]['locked']}/test/phase_curve_normalised.csv")
    return pd.read_csv(R / comp / "core/test/phase_curve_normalised.csv")


# ---------------------------------------------------------------- G1
def g1():
    fig, axs = plt.subplots(2, 3, figsize=(17, 8.6), sharey=True)
    for ax, c in zip(axs.flat, COMPS):
        d = ladder(c, "norm").loc[RUNGS]
        cols = [C_GREY, C_BASE] + [C_MOTION] * 4 + [C_COMB]
        bars(ax, np.arange(7), d, cols)
        chance(ax)
        n, k = test_n(c)
        ax.set_title(f"{TITLE[c]}  (test {n})", fontsize=13, fontweight="bold")
        ax.set_xticks(range(7), [RLAB[r] for r in RUNGS], fontsize=9.5)
        ax.set_ylim(0.3, 1.05)
    for ax in axs[:, 0]:
        ax.set_ylabel("test ROC-AUC")
    fig.tight_layout()
    save(fig, "G1_ladder_all.png")


# ---------------------------------------------------------------- G2
def g2():
    rs = ["B1", "P2", "P4"]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    for ax, c in zip(axs.flat, COMPS):
        for j, (arm, col, lab) in enumerate((("raw", C_GREY, "Raw"), ("norm", C_MOTION, "Game-normalised"))):
            d = ladder(c, arm).loc[rs]
            bars(ax, np.arange(3) + (j - 0.5) * 0.38, d, col, width=0.36, fs=8.5)
            ax.add_patch(plt.Rectangle((0, 0), 0, 0, facecolor=col, label=lab))
        chance(ax)
        ax.set_title(TITLE[c], fontsize=13, fontweight="bold")
        ax.set_xticks(range(3), [RLAB[r].replace("\n", " ") for r in rs])
        ax.set_ylim(0.3, 1.05)
    axs[0, 0].legend(frameon=False, loc="upper left", fontsize=10)
    for ax in axs[:, 0]:
        ax.set_ylabel("test ROC-AUC")
    fig.tight_layout()
    save(fig, "G2_before_after.png")


# ---------------------------------------------------------------- G3
def g3():
    ms = [("T0", C_TIME, "T0 timing only"), ("S0", C_SEASON, "S0 season only"), ("H1", C_PREV, "H1 previous pitch"),
          ("B1", C_BASE, "B1 context"), ("P4", C_MOTION, "P4 motion")]
    fig, ax = plt.subplots(figsize=(17, 5.6))
    w = 0.16
    for j, (m, col, lab) in enumerate(ms):
        d = pd.DataFrame([extra(c).loc[m] for c in COMPS])
        bars(ax, np.arange(6) + (j - 2) * w, d, col, width=w * 0.95, fs=8)
        ax.add_patch(plt.Rectangle((0, 0), 0, 0, facecolor=col, label=lab))
    chance(ax)
    ax.set_xticks(range(6), [TITLE[c] for c in COMPS])
    ax.set_ylabel("test ROC-AUC")
    ax.set_ylim(0.2, 1.05)
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    save(fig, "G3_baselines.png")


# ---------------------------------------------------------------- G4
def g4():
    rows = []
    for c in COMPS:
        d = pd.read_csv(R / c / "extra/test/deltas.csv")
        for a, b, lab in (("B1+H1", "B1", "context + prev. pitch − context"), ("P4+B1+H1", "P4+B1", "motion+context + prev. pitch − motion+context")):
            r = d.query("a == @a and b == @b").iloc[0]
            rows.append({"comp": c, "lab": lab, "d": r.delta_auc, "lo": r.lo, "hi": r.hi})
    df = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, (lab, g) in zip(axs, df.groupby("lab", sort=False)):
        ys = np.arange(len(g))[::-1]
        ax.errorbar(g.d, ys, xerr=[g.d - g.lo, g.hi - g.d], fmt="o", color=C_PREV, ecolor="#333", capsize=3, ms=7)
        for y_, v in zip(ys, g.d):
            ax.text(v, y_ + 0.18, f"{v:+.3f}", ha="center", fontsize=9.5, fontweight="bold")
        ax.axvline(0, color="#666", lw=0.9, ls="--")
        ax.set_yticks(ys, [TITLE[c] for c in g.comp])
        ax.set_title(lab, fontsize=13, fontweight="bold")
        ax.set_xlabel("ΔAUC (test, game bootstrap 95% CI)")
    fig.tight_layout()
    save(fig, "G4_prev_pitch_delta.png")


# ---------------------------------------------------------------- G5
def g5():
    ms = [("B1", C_BASE, "B1 full context"), ("B1-cnt", "#D9DCE1", "B1 without count"), ("cnt", C_COMB, "Count only")]
    fig, ax = plt.subplots(figsize=(15, 5.2))
    w = 0.26
    for j, (m, col, lab) in enumerate(ms):
        d = pd.DataFrame([pd.read_csv(R / c / "extra/val.csv").set_index("model").loc[m] for c in COMPS])
        bars(ax, np.arange(6) + (j - 1) * w, d, col, width=w * 0.95, fs=8.5)
        ax.add_patch(plt.Rectangle((0, 0), 0, 0, facecolor=col, label=lab))
    chance(ax)
    ax.set_xticks(range(6), [TITLE[c] for c in COMPS])
    ax.set_ylabel("validation ROC-AUC")
    ax.set_ylim(0.2, 1.0)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    save(fig, "G5_count_ablation.png")


# ---------------------------------------------------------------- G6 / G7 (train main, raw C9 degrees)
JOINTS = [("lead_knee_angle", "Lead knee angle"), ("throw_elbow_angle", "Throwing elbow angle"),
          ("throw_shoulder_angle", "Throwing shoulder angle"), ("lead_hip_angle", "Lead hip angle")]


def c9_phase(d):
    X, cols = d.raw["C9"]["M4"]
    assert cols[27].startswith("phase00_")
    names = [c.split("_", 1)[1] for c in cols[27:36]]
    return X[:, 27:].reshape(len(d.u), 32, 9), names


def g6():
    for pitcher, comps in (("darvish", ["darvish_ff_st", "darvish_st_sl"]), ("cueto", ["cueto_ff_sl", "cueto_ff_si"])):
        by_type = {}
        for c in comps:
            d = D.load(c, banks=("C9",))
            S, names = c9_phase(d)
            for t in D.SPECS[c]["cls"]:
                m = d.tr & (d.u.pitch_class == t).to_numpy()
                lab = "ST" if (c == "darvish_ff_st" and t == "SL") else t
                by_type.setdefault(lab, S[m])
        fig, axs = plt.subplots(1, 4, figsize=(18, 4.6))
        x = np.linspace(0, 100, 32)
        for ax, (j, jl) in zip(axs, JOINTS):
            k = names.index(j)
            for t, S in by_type.items():
                v = S[:, :, k]
                with np.errstate(all="ignore"):
                    med, q1, q3 = np.nanmedian(v, 0), np.nanpercentile(v, 25, 0), np.nanpercentile(v, 75, 0)
                ax.plot(x, med, color=TYPE_COL[t], lw=2.2, label=f"{t} (n={len(v)})")
                ax.fill_between(x, q1, q3, color=TYPE_COL[t], alpha=0.15, lw=0)
            ax.set_title(jl, fontsize=13, fontweight="bold")
            ax.set_xlabel("PKH → FS progress (%)")
            ax.set_xticks([0, 50, 100], ["PKH", "50", "FS"])
        axs[0].set_ylabel("Angle (°)")
        axs[-1].legend(frameon=False, fontsize=10)
        fig.suptitle({"darvish": "Darvish", "cueto": "Cueto"}[pitcher], fontsize=14, fontweight="bold")
        fig.tight_layout()
        save(fig, f"G6_trajectories_{pitcher}.png")


def g7():
    fig, axs = plt.subplots(2, 3, figsize=(17, 7.2))
    for ax, c in zip(axs.flat, COMPS):
        d = D.load(c, banks=("C9",))
        S, names = c9_phase(d)
        a, b = S[d.tr & (d.y == 0)], S[d.tr & (d.y == 1)]
        with np.errstate(all="ignore"):
            sp = np.sqrt((np.nanvar(a, 0) * (len(a) - 1) + np.nanvar(b, 0) * (len(b) - 1)) / (len(a) + len(b) - 2))
            es = np.abs(np.nanmean(b, 0) - np.nanmean(a, 0)) / sp
        im = ax.imshow(es.T, aspect="auto", cmap="Blues", vmin=0, vmax=1.0, origin="upper")
        ax.set_yticks(range(9), names if ax in axs[:, 0] else [], fontsize=9.5)
        ax.set_xticks([0, 15.5, 31], ["PKH", "50%", "FS"])
        ax.set_title(TITLE[c], fontsize=13, fontweight="bold")
    fig.subplots_adjust(wspace=0.08, hspace=0.3)
    fig.colorbar(im, ax=axs, shrink=0.8, label="|Cohen d| (train)")
    save(fig, "G7_effect_size.png")


# ---------------------------------------------------------------- G8
def g8():
    fig, axs = plt.subplots(2, 3, figsize=(17, 7.6), sharey=True)
    for ax, c in zip(axs.flat, COMPS):
        p = phase(c)
        x = np.linspace(0, 100, len(p))
        ax.fill_between(x, p.lo, p.hi, color=C_MOTION, alpha=0.18, lw=0)
        ax.plot(x, p.auc, color=C_MOTION, lw=2.2)
        i = int(p.auc.idxmax())
        ax.plot(x[i], p.auc[i], "o", color=C_COMB, ms=7)
        ax.text(x[i], p.auc[i] + 0.03, f"{p.auc[i]:.2f}", ha="center", fontsize=10, fontweight="bold")
        chance(ax)
        ax.set_title(TITLE[c], fontsize=13, fontweight="bold")
        ax.set_xticks([0, 50, 100], ["PKH", "50%", "FS"])
        ax.set_ylim(0.3, 1.0)
    for ax in axs[:, 0]:
        ax.set_ylabel("test ROC-AUC (single phase)")
    fig.tight_layout()
    save(fig, "G8_phase_curve.png")


# ---------------------------------------------------------------- G9
def g9():
    ms = [("LR_P4", C_MOTION, "LR P4"), ("LR_P3", "#6FA0D8", "LR P3"), ("M7", C_GREY, "M7 order removed"),
          ("LGBM", C_COMB, "LightGBM"), ("MR", C_TIME, "MiniRocket"), ("LSTM", C_SEASON, "LSTM")]
    fig, axs = plt.subplots(2, 3, figsize=(17, 8), sharey=True)
    for ax, c in zip(axs.flat, COMPS):
        d = models(c)
        have = [m for m in ms if m[0] in d.index]
        bars(ax, np.arange(len(have)), d.loc[[m[0] for m in have]], [m[1] for m in have], fs=9)
        chance(ax)
        ax.set_xticks(range(len(have)), [m[2] for m in have], fontsize=9.5, rotation=20)
        ax.set_title(TITLE[c], fontsize=13, fontweight="bold")
        ax.set_ylim(0.2, 1.05)
    for ax in axs[:, 0]:
        ax.set_ylabel("test ROC-AUC")
    fig.tight_layout()
    save(fig, "G9_models.png")


def g13():
    """Validation-only sensitivities S1–S5 (PLAN_models2): AUC minus the main P4 val AUC."""
    lab = {"S1 C9 bank P4 normalised": "C9 feature bank (9)",
           "S2 normalisation pool = two compared types only": "Norm. pool = compared types only",
           "S3b raw A8 PKH->BR* full window P4 (same pitches)": "Window to release (vs to FS)",
           "S4 C9 DTW-aligned trajectory (raw)": "DTW-aligned trajectory",
           "S5 cohort include_sens_all": "Cohort: relaxed QC",
           "S5 cohort include_sens_causal": "Cohort: causal",
           "S5 cohort include_sens_plant": "Cohort: plant",
           "S5 cohort include_sens_rescued": "Cohort: rescued"}
    new = [c for c in COMPS if (R / c / "models2/val_sensitivity.csv").exists()]
    fig, axs = plt.subplots(1, len(new), figsize=(4.3 * len(new), 5.6), sharey=True)
    for ax, c in zip(axs, new):
        s = pd.read_csv(R / c / "models2/val_sensitivity.csv").set_index("sensitivity")
        ref = s.auc.iloc[0]
        s3a = s.loc["S3a raw A8 PKH->FS P4 on include_both_windows (reference)", "auc"]
        rows = [(lab[k], s.loc[k, "auc"] - (s3a if k.startswith("S3b") else ref)) for k in lab if k in s.index and np.isfinite(s.loc[k, "auc"])]
        ys = np.arange(len(rows))[::-1]
        for y_, (_, v) in zip(ys, rows):
            ax.barh(y_, v, color=C_MOTION if abs(v) <= 0.05 else C_COMB, height=0.65)
            ax.text(v + (0.008 if v >= 0 else -0.008), y_, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=9.5)
        ax.axvline(0, color="#333", lw=0.9)
        for x in (-0.05, 0.05):
            ax.axvline(x, color="#B8BCC3", lw=0.8, ls="--")
        ax.set_yticks(ys, [r[0] for r in rows], fontsize=10)
        ax.set_xlim(-0.2, 0.32)
        ax.set_title(f"{TITLE[c]}\n(main val {ref:.2f})", fontsize=12, fontweight="bold")
        ax.set_xlabel("val AUC difference vs main")
    fig.suptitle("Sensitivity checks (validation set only): orange = differs from main by > 0.05", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "G13_sensitivity.png")


if __name__ == "__main__":
    only = sys.argv[1:]
    for f in (g1, g2, g3, g4, g5, g6, g7, g8, g9, g13):
        if not only or f.__name__ in only:
            f()
            print("ok", f.__name__)
