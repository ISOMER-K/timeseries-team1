"""Why does FF vs SL stay below ~0.80 while FF vs ST reaches ~0.90? (exploratory, no locked result changes)

Uses cleaned 2D poses (runs/yu_darvish_fmpt_v9/pose.npz: A = (xy − pelvis)/torso, y up) and the PKH/FS events.
Outputs -> reports/darvish_v9/final/sl_ceiling/ and figures S1–S5 in final/figures/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

REPO = common.REPO
RUN = common.DATA_ROOT / "extracted/darvish_v9/data/runs/yu_darvish_fmpt_v9"
OUT = common.OUT / "final/sl_ceiling"
FIG = common.OUT / "final/figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False, "font.size": 12.5,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
COL = {"FF": "#2B6CB0", "ST": "#DD7A1F", "SL": "#2F9E66"}
NAME = {"FF": "FF 포심", "ST": "ST 스위퍼", "SL": "SL 슬라이더"}
EBAR = dict(capsize=4, ecolor="#333", error_kw={"lw": 1.3})
NPH = 32
log = []


def say(s):
    print(s, flush=True)
    log.append(str(s))


def save(fig, n):
    fig.savefig(FIG / n, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- pitches in the analysis sets
ust = common.uid_table("ff_st", "C9")
usl = common.uid_table("ff_sl", "C9")
a = ust[ust.include_main == 1][["video_id", "game_pk", "season", "pitch_class", "split"]].copy()
a["ptype"] = a.pitch_class.map({"FF": "FF", "SL": "ST"})
b = usl[usl.include_main_same_season == 1][["video_id", "game_pk", "season", "pitch_class", "split"]].copy()
b = b[b.pitch_class == "SL"].assign(ptype="SL")
P = pd.concat([a, b]).drop_duplicates("video_id").reset_index(drop=True)
P = P[P.season.between(2019, 2023)].reset_index(drop=True)  # same era for all three types
say(f"pitches 2019–23: {P.ptype.value_counts().to_dict()} · games {P.game_pk.nunique()}")

# ---------------------------------------------------------------- phase-resampled 2D poses
pz = np.load(RUN / "pose.npz", allow_pickle=True)
vid = {v: i for i, v in enumerate(pz["video_id"])}
off = np.r_[0, np.cumsum(pz["length"])]
JN = list(pz["joint_names"])
ev = pd.read_csv(RUN / "s4_events.csv").set_index("video_id")


def resample(v, n=NPH):
    k = vid[v]
    A = pz["A"][off[k]:off[k + 1]].astype(float)
    i0, i1 = ev.loc[v, "pkh_idx"], ev.loc[v, "fs_idx"]
    t = np.linspace(i0, i1, n)
    out = np.empty((n, 12, 2))
    for j in range(12):
        for d in range(2):
            out[:, j, d] = np.interp(t, np.arange(len(A)), A[:, j, d])
    return out


S = np.stack([resample(v) for v in P.video_id])  # (n, 32, 12, 2)
# game-centring (same idea as the model's normalisation): remove each game's mean pose, add the grand mean
gm = pd.DataFrame(S.reshape(len(P), -1)).groupby(P.game_pk.values).transform("mean").to_numpy().reshape(S.shape)
Sc = S - gm + S.mean(0, keepdims=True)

# ---------------------------------------------------------------- 1) how big are the pose differences?
def type_mean(arr, t):
    return arr[(P.ptype == t).to_numpy()].mean(0)


pooled_sd = np.sqrt(np.mean([Sc[(P.ptype == t).to_numpy()].var(0) for t in ["FF", "ST", "SL"]], axis=0))
rows = []
for t in ["ST", "SL"]:
    d = type_mean(Sc, t) - type_mean(Sc, "FF")  # (32, 12, 2)
    disp = np.linalg.norm(d, axis=2)  # torso units
    eff = np.abs(d) / pooled_sd  # standardised per coordinate
    for ph in range(NPH):
        rows.append({"type": t, "phase": ph, "mean_disp_torso": disp[ph].mean(), "max_disp_torso": disp[ph].max(),
                     "mean_abs_d": eff[ph].mean()})
eff_df = pd.DataFrame(rows)
eff_df.to_csv(OUT / "difference_by_phase.csv", index=False)
summ = eff_df.groupby("type")[["mean_disp_torso", "mean_abs_d"]].mean()
say("mean over phases (game-centred, 2019–23):\n" + summ.round(3).to_string())
jrows = []
for t in ["ST", "SL"]:
    d = type_mean(Sc, t) - type_mean(Sc, "FF")
    for j, jn in enumerate(JN):
        jrows.append({"type": t, "joint": jn, "mean_disp_torso": np.linalg.norm(d[:, j, :], axis=1).mean()})
jdf = pd.DataFrame(jrows).pivot(index="joint", columns="type", values="mean_disp_torso")
jdf.to_csv(OUT / "difference_by_joint.csv")
say("by joint (torso units, mean over phases):\n" + jdf.round(3).sort_values("ST", ascending=False).to_string())
# within-class spread (does SL vary more pitch to pitch?)
spread = {t: float(np.sqrt(Sc[(P.ptype == t).to_numpy()].var(0).sum(-1)).mean()) for t in ["FF", "ST", "SL"]}
say(f"within-type spread (torso units, mean over joints×phases): {spread}")

# ---------------------------------------------------------------- 2) where do sliders fall on the FF↔ST axis?
import run_game_norm as rgn  # noqa: E402

lockn = json.loads((common.OUT / "game_norm/lock_norm.json").read_text())["settings"]["ff_st"]["C"]
rgn.BANK = "A8"
X_st = rgn.norm_matrix("ff_st", "P4", rgn.game_means("all"))
u8 = common.uid_table("ff_st", "A8")
mst = u8.include_main.astype(bool).to_numpy()
fit = mst & u8.split.isin(["train", "validation"]).to_numpy()
mdl = common.model(lockn["P4"]).fit(X_st[fit], u8.class_id.values[fit])
X_sl = rgn.norm_matrix("ff_sl", "P4", rgn.game_means("all"))
u8l = common.uid_table("ff_sl", "A8")
msl = (u8l.include_main_same_season == 1).to_numpy() & (u8l.pitch_class == "SL").to_numpy()
te = mst & (u8.split == "test").to_numpy()
sc = {"FF": mdl.decision_function(X_st[te & (u8.class_id.values == 0)]),
      "ST": mdl.decision_function(X_st[te & (u8.class_id.values == 1)]),
      "SL": mdl.decision_function(X_sl[msl])}
proj = {k: {"median": float(np.median(v)), "n": int(len(v))} for k, v in sc.items()}
auc_ff_sl_on_st_axis = roc_auc_score(np.r_[np.zeros(len(sc["FF"])), np.ones(len(sc["SL"]))], np.r_[sc["FF"], sc["SL"]])
say(f"FF–ST model scores (median): {proj} · AUC FF(test) vs SL on the FF–ST axis = {auc_ff_sl_on_st_axis:.3f}")
json.dump({"projection": proj, "auc_ff_vs_sl_on_ff_st_axis": auc_ff_sl_on_st_axis}, open(OUT / "projection.json", "w"), indent=1)

# ---------------------------------------------------------------- 3) controls on FF–ST: sample size, era
y8 = u8.class_id.values
tei = np.flatnonzero(te)
fiti = np.flatnonzero(fit)
n_sl_fit = 737
ctl = []
for r in range(50):
    rng = np.random.default_rng(r)
    sub = rng.choice(fiti, n_sl_fit, replace=False)
    p = common.model(lockn["P4"]).fit(X_st[sub], y8[sub]).predict_proba(X_st[tei])[:, 1]
    ctl.append({"control": "FF–ST, train size = FF–SL (737)", "draw": r, "auc": roc_auc_score(y8[tei], p)})
era = u8.season.between(2019, 2023).to_numpy()
fe, tee = fit & era, te & era
p = common.model(lockn["P4"]).fit(X_st[fe], y8[fe]).predict_proba(X_st[tee])[:, 1]
ctl.append({"control": "FF–ST, 2019–23 only", "draw": -1, "auc": roc_auc_score(y8[tee], p), "n_test": int(tee.sum())})
p = mdl.predict_proba(X_st[tei])[:, 1]
ctl.append({"control": "FF–ST, final (reference)", "draw": -1, "auc": roc_auc_score(y8[tei], p)})
cdf = pd.DataFrame(ctl)
cdf.to_csv(OUT / "controls.csv", index=False)
say("controls:\n" + cdf.groupby("control").auc.agg(["mean", "min", "max", "count"]).round(3).to_string())

# ---------------------------------------------------------------- 4) FS (foot-strike) quality: plant-verified subset
pr = pd.read_csv(common.OUT / "ff_sl_resplit/test/predictions_test.csv")
pr = pr.merge(usl[["video_id", "include_sens_plant"]], on="video_id", how="left")
fsq = []
for lab, m_ in [("plant-verified FS", pr.include_sens_plant == 1), ("other", pr.include_sens_plant != 1)]:
    x = pr[m_]
    if x.class_id.nunique() == 2:
        fsq.append({"subset": lab, "n": len(x), "auc_P4_norm": roc_auc_score(x.class_id, x.p_P4_norm)})
say("FF–SL test by FS quality: " + str(fsq))
json.dump(fsq, open(OUT / "fs_quality.json", "w"), indent=1)

# ---------------------------------------------------------------- figures
EDGES = [("glove_shoulder", "throw_shoulder"), ("throw_shoulder", "throw_elbow"), ("throw_elbow", "throw_wrist"),
         ("glove_shoulder", "glove_elbow"), ("glove_elbow", "glove_wrist"), ("glove_shoulder", "lead_hip"),
         ("throw_shoulder", "back_hip"), ("lead_hip", "back_hip"), ("lead_hip", "lead_knee"),
         ("lead_knee", "lead_ankle"), ("back_hip", "back_knee"), ("back_knee", "back_ankle")]
EI = [(JN.index(a_), JN.index(b_)) for a_, b_ in EDGES]
SHOW = [0, 5, 10, 15, 19, 23, 27, 31]


def draw(ax, pose, col, lw=2.2, alpha=1.0, dots=True):
    for i, j in EI:
        ax.plot(pose[[i, j], 0], pose[[i, j], 1], color=col, lw=lw, alpha=alpha, solid_capstyle="round")
    if dots:
        ax.scatter(pose[:, 0], pose[:, 1], s=14, color=col, alpha=alpha, zorder=3)


def strip(ax_row, poses_by_type, title_fn):
    for ax, ph in zip(ax_row, SHOW):
        for t, pose in poses_by_type.items():
            draw(ax, pose[ph], COL[t], alpha=0.9)
        ax.set_aspect("equal")
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.75, 1.75)
        ax.axis("off")
        ax.set_title(title_fn(ph), fontsize=11)


def phase_label(ph):
    return "PKH" if ph == 0 else ("FS" if ph == NPH - 1 else f"{ph / (NPH - 1):.0%}")


# S1 mean skeleton strip (game-centred, 2019–23)
fig, axs = plt.subplots(2, len(SHOW), figsize=(18, 7.6))
strip(axs[0], {"FF": type_mean(Sc, "FF"), "ST": type_mean(Sc, "ST")}, phase_label)
strip(axs[1], {"FF": type_mean(Sc, "FF"), "SL": type_mean(Sc, "SL")}, phase_label)
axs[0, 0].text(-0.25, 0.5, "FF vs ST", transform=axs[0, 0].transAxes, rotation=90, va="center", fontsize=14, fontweight="bold")
axs[1, 0].text(-0.25, 0.5, "FF vs SL", transform=axs[1, 0].transAxes, rotation=90, va="center", fontsize=14, fontweight="bold")
fig.legend(handles=[plt.Line2D([], [], color=COL[t], lw=3, label=f"{NAME[t]} 평균 ({(P.ptype == t).sum()}투구)") for t in COL],
           loc="lower center", ncol=3, frameon=False, fontsize=12, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("구종별 평균 2D 자세 (PKH → FS, 2019–23, 경기 단위 정규화, 몸통 길이 단위)", fontsize=16, fontweight="bold")
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "S1_mean_pose_strip.png")

# S2 size of the difference by phase + by joint
fig, axs = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.2, 1]})
ax = axs[0]
for t in ["ST", "SL"]:
    e = eff_df[eff_df.type == t]
    ax.plot(e.phase, e.mean_abs_d, color=COL[t], lw=2.4, label=f"{NAME[t]} vs FF 포심")
ax.set_xticks([0, 5, 10, 15, 20, 25, 31], ["PKH", "5", "10", "15", "20", "25", "FS"])
ax.set_xlabel("상대 시점 (PKH → FS)")
ax.set_ylabel("평균 |차이| / 구종 내 표준편차")
ax.set_title("시점별 자세 차이 크기 (효과 크기, 관절·좌표 평균)", fontsize=13, loc="left")
ax.legend(frameon=False)
ax.set_ylim(0, None)
ax = axs[1]
order = jdf.sort_values("ST", ascending=True).index
y = np.arange(len(order))
ax.barh(y + 0.2, jdf.loc[order, "ST"], height=0.38, color=COL["ST"], label="ST vs FF")
ax.barh(y - 0.2, jdf.loc[order, "SL"], height=0.38, color=COL["SL"], label="SL vs FF")
ax.set_yticks(y, order)
ax.set_xlabel("평균 위치 차이 (몸통 길이 단위)")
ax.set_title("관절별 평균 위치 차이", fontsize=13, loc="left")
ax.legend(frameon=False, loc="lower right")
fig.suptitle("포심 대비 자세 차이의 크기: 스위퍼 vs 슬라이더 (2019–23, 경기 단위 정규화)", fontsize=16, fontweight="bold")
fig.tight_layout()
save(fig, "S2_difference_size.png")

# S3 projection on the FF↔ST axis
fig, ax = plt.subplots(figsize=(11, 4.8))
bins = np.linspace(-8, 8, 41)
for t in ["FF", "SL", "ST"]:
    ax.hist(sc[t], bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=COL[t],
            label=f"{NAME[t]} (n={len(sc[t])}, 중앙값 {np.median(sc[t]):+.2f})")
    ax.axvline(np.median(sc[t]), color=COL[t], lw=2)
ax.axvline(0, color="#333", lw=1, ls="--")
ax.set_xlabel("FF–ST 모델 점수 (logit, 높을수록 스위퍼 같음)")
ax.set_ylabel("밀도")
ax.legend(frameon=False, fontsize=11)
fig.suptitle(f"FF–ST로 학습한 모델의 점수 분포: 포심·슬라이더·스위퍼 (FF vs SL AUC {auc_ff_sl_on_st_axis:.2f})", fontsize=15,
             fontweight="bold")
fig.tight_layout()
save(fig, "S3_projection_ff_st_axis.png")

# S4 controls
fig, ax = plt.subplots(figsize=(10, 5))
c_ref = cdf[cdf.control.str.contains("reference")].auc.iloc[0]
c_n = cdf[cdf.control.str.contains("737")].auc
c_era = cdf[cdf.control.str.contains("2019")].auc.iloc[0]
sl_final = pd.read_csv(common.OUT / "ff_sl_resplit/test/test_ladder.csv").query("arm=='normalised' and rung=='P4'").auc.iloc[0]
vals = [c_ref, c_n.mean(), c_era, sl_final]
errs = [[0, c_n.mean() - c_n.quantile(0.025), 0, 0], [0, c_n.quantile(0.975) - c_n.mean(), 0, 0]]
labs = ["FF–ST\n최종", "FF–ST\n학습 표본을 FF–SL 크기로\n(737투구, 50회)", "FF–ST\n2019–23만", "FF–SL\n최종"]
cols = [COL["ST"], COL["ST"], COL["ST"], COL["SL"]]
ax.bar(range(4), vals, color=cols, width=0.6, yerr=errs, **EBAR)
for i, v in enumerate(vals):
    ax.text(i, v + errs[1][i] + 0.015, f"{v:.2f}", ha="center", fontweight="bold")
ax.axhline(0.5, ls="--", c="#555", lw=1)
ax.set_xticks(range(4), labs, fontsize=10.5)
ax.set_ylim(0.4, 1.05)
ax.set_ylabel("Test ROC-AUC (LR P4, 정규화)")
fig.suptitle("FF–ST를 FF–SL 조건(표본 크기·시즌)에 맞췄을 때 Test AUC", fontsize=15, fontweight="bold")
fig.tight_layout()
save(fig, "S4_controls.png")

# S5 one game, three pitches side by side (raw 2D, same camera)
both = P.groupby("game_pk").ptype.agg(lambda s: set(s))
cand = [g_ for g_, s_ in both.items() if {"FF", "ST", "SL"} <= s_]
gsel = max(cand, key=lambda g_: (P.game_pk == g_).sum()) if cand else None
if gsel is not None:
    G = P[P.game_pk == gsel]
    picks = {}
    for t in ["FF", "ST", "SL"]:
        ii = np.flatnonzero((P.game_pk == gsel).to_numpy() & (P.ptype == t).to_numpy())
        m_ = S[ii].mean(0)
        picks[t] = ii[np.argmin([np.nanmean((S[i] - m_) ** 2) for i in ii])]  # most typical pitch of that type
    fig, axs = plt.subplots(4, len(SHOW), figsize=(18, 12))
    for r_, t in enumerate(["FF", "ST", "SL"]):
        strip(axs[r_], {t: S[picks[t]]}, phase_label)
        axs[r_, 0].text(-0.25, 0.5, NAME[t], transform=axs[r_, 0].transAxes, rotation=90, va="center", fontsize=13,
                        fontweight="bold", color=COL[t])
    strip(axs[3], {t: S[picks[t]] for t in ["FF", "ST", "SL"]}, phase_label)
    axs[3, 0].text(-0.25, 0.5, "겹쳐 보기", transform=axs[3, 0].transAxes, rotation=90, va="center", fontsize=13,
                   fontweight="bold")
    season = int(G.season.iloc[0])
    fig.suptitle(f"같은 경기({gsel}, {season})의 대표 투구 3개: 추출한 2D 관절 위치 (PKH → FS)", fontsize=16, fontweight="bold")
    fig.tight_layout()
    save(fig, "S5_same_game_pitches.png")
    json.dump({"game_pk": int(gsel), "season": season, "video_id": {t: P.video_id.iloc[i] for t, i in picks.items()}},
              open(OUT / "S5_picks.json", "w"), indent=1, ensure_ascii=False)
    say(f"S5 game {gsel} picks {[P.video_id.iloc[i] for i in picks.values()]}")
(OUT / "log.md").write_text("\n".join(log))
