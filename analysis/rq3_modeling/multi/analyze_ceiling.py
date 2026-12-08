"""Pitch-pair ceiling analysis on cleaned 2D poses (exploratory; no locked result changes).
Same method as darvish_v9/analyze_sl_ceiling.py, generalised to any pitcher / pitch pair:
poses resampled PKH -> FS to 32 phases, game-centred (each game's mean pose removed, grand mean added),
then per pair: standardised difference by phase (|mean diff| / pooled within-type SD, joints x coords),
mean joint displacement (torso units), within-type spread, and one typical pitch per type from one game.

  ts_env/bin/python -I analysis/rq3_modeling/multi/analyze_ceiling.py
Outputs: reports/multi_v3/ceiling/*.csv, figures C0 (all pairs) and C1–C3 per pitcher.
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "axes.unicode_minus": False, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
O = D.OUT / "ceiling"
O.mkdir(exist_ok=True)
FIG = D.OUT / "figures"
NPH = 32
TYPE_COL = {"FF": "#C0504D", "ST": "#2B6CB0", "SL": "#5F8F6B", "SI": "#DD7A1F"}
NAME = {"FF": "FF four-seam", "ST": "ST sweeper", "SL": "SL slider", "SI": "SI sinker"}
W = D.REPO / "data/work"
PITCHERS = {
    "cueto": dict(run=W / "cueto_v3/data/runs/johnny_cueto_fmpt_r3",
                  src=[("cueto_ff_sl", ("FF", "SL")), ("cueto_ff_si", ("SI",))],
                  pairs=[("FF", "SL"), ("FF", "SI"), ("SL", "SI")], label="Cueto"),
    "darvish": dict(run=W / "darvish_v11_st_vs_sl/data/runs/yu_darvish_fmpt_v11",
                    src=[("darvish_st_sl", ("ST", "SL"))], pairs=[("ST", "SL")], label="Darvish"),
}
EDGES = [("glove_shoulder", "throw_shoulder"), ("throw_shoulder", "throw_elbow"), ("throw_elbow", "throw_wrist"),
         ("glove_shoulder", "glove_elbow"), ("glove_elbow", "glove_wrist"), ("glove_shoulder", "lead_hip"),
         ("throw_shoulder", "back_hip"), ("lead_hip", "back_hip"), ("lead_hip", "lead_knee"),
         ("lead_knee", "lead_ankle"), ("back_hip", "back_knee"), ("back_knee", "back_ankle")]
JKO = {"glove_shoulder": "glove shoulder", "throw_shoulder": "throwing shoulder", "glove_elbow": "glove elbow",
       "throw_elbow": "throwing elbow", "glove_wrist": "glove wrist", "throw_wrist": "throwing wrist", "lead_hip": "lead hip",
       "back_hip": "back hip", "lead_knee": "lead knee", "back_knee": "back knee", "lead_ankle": "lead ankle", "back_ankle": "back ankle"}
SHOW = [0, 5, 10, 15, 19, 23, 27, 31]


def phase_label(ph):
    return "Peak knee" if ph == 0 else ("Foot strike" if ph == NPH - 1 else f"{ph / (NPH - 1):.0%}")


def pitches(spec):
    parts = []
    for comp, keep in spec["src"]:
        d = D.load(comp)
        m = d.u[D.SPECS[comp]["sub"]].astype(bool)
        u = d.u[m & d.u.pitch_class.isin(keep)][["video_id", "game_pk", "season", "pitch_class"]]
        parts.append(u)
    return pd.concat(parts).drop_duplicates("video_id").reset_index(drop=True)


summary_rows = []
for key, spec in PITCHERS.items():
    P = pitches(spec)
    pz = np.load(spec["run"] / "pose.npz", allow_pickle=True)
    vid = {v: i for i, v in enumerate(pz["video_id"])}
    off = np.r_[0, np.cumsum(pz["length"])]
    JN = list(pz["joint_names"])
    ev = pd.read_csv(spec["run"] / "s4_events.csv").set_index("video_id")
    P = P[P.video_id.isin(vid) & P.video_id.isin(ev.index)].reset_index(drop=True)

    def resample(v):
        k = vid[v]
        A = pz["A"][off[k]:off[k + 1]].astype(float)
        t = np.linspace(ev.loc[v, "pkh_idx"], ev.loc[v, "fs_idx"], NPH)
        return np.stack([[np.interp(t, np.arange(len(A)), A[:, j, c]) for c in range(2)] for j in range(12)]).transpose(2, 0, 1)

    S = np.stack([resample(v) for v in P.video_id])  # (n, 32, 12, 2)
    assert np.isfinite(S).all(), "NaN in resampled poses"
    gm = pd.DataFrame(S.reshape(len(P), -1)).groupby(P.game_pk.values).transform("mean").to_numpy().reshape(S.shape)
    Sc = S - gm + S.mean(0, keepdims=True)
    types = sorted(P.pitch_class.unique(), key=list(TYPE_COL).index)
    tm = {t: Sc[(P.pitch_class == t).to_numpy()].mean(0) for t in types}
    counts = P.pitch_class.value_counts().to_dict()
    spread = {t: float(np.sqrt(Sc[(P.pitch_class == t).to_numpy()].var(0).sum(-1)).mean()) for t in types}
    ph_rows, j_rows = [], []
    for a, b in spec["pairs"]:
        ma, mb = (P.pitch_class == a).to_numpy(), (P.pitch_class == b).to_numpy()
        psd = np.sqrt((Sc[ma].var(0) + Sc[mb].var(0)) / 2)
        diff = tm[b] - tm[a]
        eff = np.abs(diff) / psd
        disp = np.linalg.norm(diff, axis=2)
        for ph in range(NPH):
            ph_rows.append({"pitcher": key, "pair": f"{a}-{b}", "phase": ph, "mean_abs_d": eff[ph].mean(),
                            "max_abs_d": eff[ph].max(), "mean_disp_torso": disp[ph].mean()})
        for j, jn in enumerate(JN):
            j_rows.append({"pitcher": key, "pair": f"{a}-{b}", "joint": jn, "mean_disp_torso": disp[:, j].mean(),
                           "mean_abs_d": eff[:, j].mean()})
        summary_rows.append({"pitcher": key, "pair": f"{a}-{b}", "n_a": counts[a], "n_b": counts[b],
                             "games": P[ma | mb].game_pk.nunique(), "mean_abs_d": eff.mean(),
                             "peak_phase_mean_abs_d": eff.mean((1, 2)).max(),
                             "mean_disp_torso": disp.mean(), "spread_a": spread[a], "spread_b": spread[b]})
    pdf, jdf = pd.DataFrame(ph_rows), pd.DataFrame(j_rows)
    pdf.to_csv(O / f"{key}_difference_by_phase.csv", index=False)
    jdf.to_csv(O / f"{key}_difference_by_joint.csv", index=False)
    print(key, counts, "spread", {k: round(v, 3) for k, v in spread.items()}, flush=True)

    EI = [(JN.index(x), JN.index(y_)) for x, y_ in EDGES]

    def draw(ax, pose, col, alpha=0.9):
        for i, j in EI:
            ax.plot(pose[[i, j], 0], pose[[i, j], 1], color=col, lw=2.2, alpha=alpha, solid_capstyle="round")
        ax.scatter(pose[:, 0], pose[:, 1], s=12, color=col, alpha=alpha, zorder=3)

    def strip(row, poses):
        for ax, ph in zip(row, SHOW):
            for t, pose in poses.items():
                draw(ax, pose[ph], TYPE_COL[t])
            ax.set_aspect("equal")
            ax.set_xlim(-1.3, 1.3)
            ax.set_ylim(-1.75, 1.75)
            ax.axis("off")
            ax.set_title(phase_label(ph), fontsize=10.5)

    # C1 mean pose strip per pair
    pr = spec["pairs"]
    fig, axs = plt.subplots(len(pr), len(SHOW), figsize=(18, 3.9 * len(pr) + 0.6), squeeze=False)
    for r, (a, b) in enumerate(pr):
        strip(axs[r], {a: tm[a], b: tm[b]})
        axs[r, 0].text(-0.3, 0.5, f"{a} vs {b}", transform=axs[r, 0].transAxes, rotation=90, va="center",
                       fontsize=13, fontweight="bold")
    fig.legend(handles=[plt.Line2D([], [], color=TYPE_COL[t], lw=3, label=f"{NAME[t]} mean (n={counts[t]})") for t in types],
               loc="lower center", ncol=len(types), frameon=False, fontsize=12, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"{spec['label']} mean 2D pose by pitch type (peak knee → foot strike, game-normalised, torso-length units)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / f"C1_{key}_mean_pose_strip.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # C3 one game, typical pitch per type (raw 2D)
    tsets = P.groupby("game_pk").pitch_class.agg(set)
    cand = [g_ for g_, s_ in tsets.items() if set(types) <= s_]
    if cand:
        gsel = max(cand, key=lambda g_: (P.game_pk == g_).sum())
        picks = {}
        for t in types:
            ii = np.flatnonzero((P.game_pk == gsel).to_numpy() & (P.pitch_class == t).to_numpy())
            m_ = S[ii].mean(0)
            picks[t] = ii[np.argmin([np.mean((S[i] - m_) ** 2) for i in ii])]
        fig, axs = plt.subplots(len(types) + 1, len(SHOW), figsize=(18, 3.1 * (len(types) + 1)))
        for r, t in enumerate(types):
            strip(axs[r], {t: S[picks[t]]})
            axs[r, 0].text(-0.3, 0.5, NAME[t], transform=axs[r, 0].transAxes, rotation=90, va="center", fontsize=12,
                           fontweight="bold", color=TYPE_COL[t])
        strip(axs[-1], {t: S[picks[t]] for t in types})
        axs[-1, 0].text(-0.3, 0.5, "Overlay", transform=axs[-1, 0].transAxes, rotation=90, va="center", fontsize=12,
                        fontweight="bold")
        season = int(P[P.game_pk == gsel].season.iloc[0])
        fig.suptitle(f"{spec['label']} representative pitch per type in one game ({gsel}, {season}): 2D joint positions", fontsize=15, fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG / f"C3_{key}_same_game.png", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        pd.Series({t: P.video_id.iloc[i] for t, i in picks.items()} | {"game_pk": gsel}).to_csv(O / f"{key}_C3_picks.csv")

summ = pd.DataFrame(summary_rows)
# Darvish FF–ST / FF–SL from the existing v9 ceiling analysis (same metric, pooled SD over FF/ST/SL)
dv = pd.read_csv(D.REPO / "analysis/rq3_modeling/reports/darvish_v9/final/sl_ceiling/difference_by_phase.csv")
dvj = pd.read_csv(D.REPO / "analysis/rq3_modeling/reports/darvish_v9/final/sl_ceiling/difference_by_joint.csv")
for t, lab in [("ST", "FF-ST"), ("SL", "FF-SL")]:
    e = dv[dv.type == t]
    summ = pd.concat([summ, pd.DataFrame([{"pitcher": "darvish", "pair": lab, "mean_abs_d": e.mean_abs_d.mean(),
                                           "peak_phase_mean_abs_d": e.mean_abs_d.max(),
                                           "mean_disp_torso": e.mean_disp_torso.mean(), "source": "darvish_v9 sl_ceiling"}])])
summ.to_csv(O / "summary.csv", index=False)
print(summ.round(3).to_string())

# C2 difference size by phase, all pairs (Cueto + Darvish ST–SL; Darvish FF pairs from v9)
PAIR_COL = {"cueto FF-SL": "#5F8F6B", "cueto FF-SI": "#DD7A1F", "cueto SL-SI": "#C0504D", "darvish ST-SL": "#7A5195",
            "darvish FF-ST": "#2B6CB0", "darvish FF-SL": "#6FA0D8"}
fig, axs = plt.subplots(1, 2, figsize=(16, 5.6), gridspec_kw={"width_ratios": [1.3, 1]})
ax = axs[0]
curves = []
for key in PITCHERS:
    pdf = pd.read_csv(O / f"{key}_difference_by_phase.csv")
    for pair, e in pdf.groupby("pair"):
        curves.append((f"{key} {pair}", e.phase.values, e.mean_abs_d.values))
for t, lab in [("ST", "FF-ST"), ("SL", "FF-SL")]:
    e = dv[dv.type == t]
    curves.append((f"darvish {lab}", e.phase.values, e.mean_abs_d.values))
for name, x, v in curves:
    ax.plot(x, v, color=PAIR_COL[name], lw=2.2, label=name.replace("cueto", "Cueto").replace("darvish", "Darvish").replace("-", " vs "))
ax.set_xticks([0, 8, 16, 24, 31], ["Peak knee", "25%", "50%", "75%", "Foot strike"])
ax.set_ylabel("Mean |diff| / within-type SD")
ax.set_ylim(0, None)
ax.set_title("A. Pose difference by phase", fontsize=13, fontweight="bold")
ax.legend(frameon=False, fontsize=10, ncol=2)
ax = axs[1]
test_auc = {"cueto FF-SL": "cueto_ff_sl", "cueto FF-SI": "cueto_ff_si", "cueto SL-SI": "cueto_sl_si",
            "darvish ST-SL": "darvish_st_sl", "darvish FF-ST": "darvish_ff_st", "darvish FF-SL": "darvish_ff_sl"}
xs, ys = [], []
for name, comp in test_auc.items():
    p, q = name.split()
    md = summ[(summ.pitcher == p) & (summ.pair == q)].mean_abs_d.iloc[0]
    if comp.startswith("darvish_ff"):
        f = D.REPO / f"analysis/rq3_modeling/reports/darvish_v9/final/{D.SPECS[comp]['locked']}/test/models.csv"
        auc = pd.read_csv(f).set_index("model").loc["LR", "auc"]
    else:
        auc = pd.read_csv(D.OUT / comp / "core/test/models.csv").set_index("model").loc["LR_P4", "auc"]
    ax.scatter(md, auc, s=90, color=PAIR_COL[name], edgecolor="white", linewidth=1.5, zorder=3)
    ax.annotate(name.replace("cueto", "Cueto").replace("darvish", "Darvish").replace("-", " vs "), (md, auc),
                xytext=(7, 4), textcoords="offset points", fontsize=10)
    xs.append(md)
    ys.append(auc)
ax.set_xlabel("Pose difference (mean |d| over phases and joints)")
ax.set_ylabel("test AUC (LR P4, game-normalised)")
ax.axhline(0.5, color="#B8BCC3", lw=0.9)
ax.set_title(f"B. Pose difference vs test AUC (r = {np.corrcoef(xs, ys)[0, 1]:.2f})", fontsize=13, fontweight="bold")
ax.set_xlim(min(xs) * 0.8, max(xs) * 1.35)
fig.suptitle("2D pose difference by pitch-type pair (game-normalised, peak knee → foot strike)", fontsize=15, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(FIG / "C0_difference_size_all_pairs.png", bbox_inches="tight", facecolor="white")
plt.close(fig)
pd.DataFrame({"pair": list(test_auc), "mean_abs_d": xs, "test_auc": ys}).to_csv(O / "difference_vs_auc.csv", index=False)
print("saved C0–C3")
