"""
정렬 방법 비교 (A8): 같은 투구·같은 template 축(길이 L, 이벤트 위치 tev)에서 세 가지 시간 정렬을 비교한다.

  dba        단계 7 DBA path (현재 주 정렬)
  piecewise  이벤트 기준 구간별 선형: template 의 onset·PKH·FS·BR* 위치 ↔ 투구의 같은 이벤트 행 번호를 꼭짓점으로 선형 대응.
             첫 이벤트 이전·마지막 이벤트 이후는 1:1 (두 축 모두 30fps 격자)
  linear     전체 선형 정규화: onset ↔ onset, BR* ↔ BR* 두 점만 맞추고 사이를 선형 (Dobos 식 시간 정규화와 같은 발상).
             onset 이전·BR* 이후는 1:1
비교 지표 (main_FF_2022_23 & dtw_ok & onset·FS 이벤트 타당한 투구, 모든 방법에 같은 투구)
  sd_by_phase.csv     template phase 별 '투구 간 SD 의 평균' (feature 별). RQ1 분산 패턴이 정렬법에 따라 바뀌는지
  sd_profile_corr.csv 정렬 지점별 SD 곡선의 방법 간 상관 (release 이전 구간)
  event_error.csv     각 방법에서 투구의 PKH·FS·BR* 가 template 이벤트 위치에서 몇 frame 떨어져 대응되는지
                      (piecewise 는 꼭짓점이라 0, linear 는 PKH·FS 가 자유, dba 는 모두 자유)
  alignment_compare.png
해석 주의: 정렬이 궤적을 '맞추는' 과정이므로 SD 가 작다고 더 좋은 정렬은 아니다. 핵심은 (1) 이벤트가 같은 지점에 대응되는지,
(2) 분산 증가 지점·phase 순위가 방법에 따라 뒤바뀌는지다. 뒤바뀌면 그 패턴의 해석을 보류한다.
출력: data/runs/<name>/alignment_compare/
사용법: python compare_alignment.py <config.yaml>
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from config import load_config
import ts_common as tc
import s8_features as s8

FEATS = ["throw_elbow_angle", "lead_knee_angle", "throw_shoulder_angle", "proj_trunk_tilt_deg",
         "bc_throw_wrist_x", "bc_throw_wrist_y", "shoulder_dx", "spd_throw_wrist"]
PH = {0: "pre_onset", 1: "windup", 2: "stride", 3: "arm_action", 4: "follow_through"}


def interp_rows(X, rows):
    """소수 행 번호에서 선형 보간 (이웃 중 NaN 이 있거나 범위 밖이면 NaN)"""
    T = len(X); out = np.full((len(rows), X.shape[1]), np.nan)
    ok = (rows >= 0) & (rows <= T - 1)
    r = rows[ok]; i0 = np.floor(r).astype(int); i1 = np.minimum(i0 + 1, T - 1); w = (r - i0)[:, None]
    out[ok] = X[i0] * (1 - w) + X[i1] * w
    return out


def piecewise_rows(L, t_anchor, c_anchor):
    """template 지점 0..L-1 → 투구 행 번호 (꼭짓점 사이 선형, 밖은 1:1)"""
    k = np.arange(L, dtype=float)
    rows = np.interp(k, t_anchor, c_anchor)
    rows[k < t_anchor[0]] = c_anchor[0] - (t_anchor[0] - k[k < t_anchor[0]])
    rows[k > t_anchor[-1]] = c_anchor[-1] + (k[k > t_anchor[-1]] - t_anchor[-1])
    return rows


def main(cfg):
    P = tc.run_paths(cfg); O = P["base"] / "alignment_compare"; O.mkdir(exist_ok=True)
    log = []; say = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))
    ev = pd.read_csv(P["s4_events"]).set_index("video_id")
    summ = pd.read_csv(P["align_dir"] / "dba_summary.csv").set_index("video_id")
    Xts, names, _ = tc.load_features_ts(P["feat_dir"] / "features_ts.npz")
    with np.load(P["align_dir"] / "dba_path.npz") as z:
        paths = tc.unpack_concat({k: z[k] for k in z.files}, "path")
    with np.load(P["align_dir"] / "templates.npz") as z:
        pid = str(z["pitchers"][0]); L = len(z["template_0"])
        tev = dict(zip([str(e) for e in z["event_names"]], z["events_0"].tolist()))
    fi = [s8.TS_IDX[f] for f in FEATS]
    sel = summ[(summ.analysis_set == "main_FF_2022_23") & summ.dtw_ok.astype(bool)].index
    e = ev.loc[[v for v in sel if v in Xts]]
    e = e[e.onset_idx.notna() & e.ok_fs.astype(bool) & e.fs_idx.notna()]
    ids = list(e.index)
    say(f"비교 대상 {len(ids)}개 (main_FF_2022_23, dtw_ok, onset·FS 타당) | template 길이 {L}, 이벤트 {tev}")
    tA = np.array([tev["onset"], tev["pkh"], tev["fs"], tev["br"]], float)
    stacks = {"dba": [], "piecewise": [], "linear": []}; err = []
    for v in ids:
        X = Xts[v][:, fi].astype(np.float64); r = e.loc[v]
        cA = np.array([r.onset_idx, r.pkh_idx, r.fs_idx, r.br_idx], float)
        p = paths[v].astype(int)
        stacks["dba"].append(X[p])
        stacks["piecewise"].append(interp_rows(X, piecewise_rows(L, tA, cA)))
        lin_rows = piecewise_rows(L, tA[[0, 3]], cA[[0, 3]])
        stacks["linear"].append(interp_rows(X, lin_rows))
        for k, name in ((1, "pkh"), (2, "fs"), (3, "br")):                 # 투구 이벤트가 template 축 어디로 가는지
            err.append(dict(video_id=v, event=name, method="linear", err=float(np.argmin(np.abs(lin_rows - cA[k])) - tA[k])))
            err.append(dict(video_id=v, event=name, method="piecewise", err=0.0))
            err.append(dict(video_id=v, event=name, method="dba", err=float(summ.loc[v, f"{name}_ref_err"])))
    S = {m: np.stack(x) for m, x in stacks.items()}
    tph = tc.phase_labels(L, tev["onset"], tev["pkh"], tev["fs"], tev["br"], True)
    rows = []; prof = {}
    for m, Z in S.items():
        sd = np.nanstd(Z, axis=0, ddof=1); prof[m] = sd
        for code, pname in PH.items():
            mk = tph == code
            for j, f in enumerate(FEATS):
                rows.append(dict(method=m, phase=pname, feature=f, mean_sd=float(np.nanmean(sd[mk, j])),
                                 n_valid_min=int(np.isfinite(Z[:, mk, j]).sum(0).min()) if mk.any() else 0))
    sdp = pd.DataFrame(rows); sdp.to_csv(O / "sd_by_phase.csv", index=False, float_format="%.5g")
    wide = sdp.pivot_table(index=["feature", "phase"], columns="method", values="mean_sd")
    wide["piecewise/dba"] = wide.piecewise / wide.dba; wide["linear/dba"] = wide.linear / wide.dba
    pre = tph <= 3
    cr = [dict(feature=f, corr_piecewise_dba=float(np.corrcoef(prof["piecewise"][pre, j], prof["dba"][pre, j])[0, 1]),
               corr_linear_dba=float(np.corrcoef(prof["linear"][pre, j], prof["dba"][pre, j])[0, 1]))
          for j, f in enumerate(FEATS)]
    cr = pd.DataFrame(cr); cr.to_csv(O / "sd_profile_corr.csv", index=False, float_format="%.4f")
    # phase 순위가 바뀌는가 (release 이전 phase 의 SD 순위)
    rank_rows = []
    for f in FEATS:
        rk = {m: sdp[(sdp.method == m) & (sdp.feature == f) & sdp.phase.isin(["windup", "stride", "arm_action"])]
              .sort_values("mean_sd", ascending=False).phase.tolist() for m in S}
        rank_rows.append(dict(feature=f, **{f"order_{m}": ">".join(x) for m, x in rk.items()},
                              same_order=len({tuple(x) for x in rk.values()}) == 1))
    rk = pd.DataFrame(rank_rows); rk.to_csv(O / "phase_rank.csv", index=False)
    er = pd.DataFrame(err); er.to_csv(O / "event_error_by_pitch.csv", index=False)
    es = er.groupby(["method", "event"]).err.agg(median_abs=lambda x: x.abs().median(), within_2=lambda x: (x.abs() <= 2).mean(),
                                                 p90_abs=lambda x: x.abs().quantile(.9)).reset_index()
    es.to_csv(O / "event_error.csv", index=False, float_format="%.4f")
    say("\n[template phase 별 투구 간 SD 평균 — 방법 비교]\n" + wide.round(3).to_string())
    say("\n[SD 곡선 상관 (release 이전)]\n" + cr.round(3).to_string(index=False))
    say("\n[release 이전 phase 의 SD 순위]\n" + rk.to_string(index=False))
    say("\n[이벤트 대응 오차 (template frame)]\n" + es.round(3).to_string(index=False))
    tc.write_log(O / "compare_log.txt", log)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    fnt = [x for x in fm.findSystemFonts() if "Nanum" in x or ("Noto" in x and "CJK" in x)]
    if fnt:
        fm.fontManager.addfont(fnt[0]); plt.rcParams["font.family"] = fm.FontProperties(fname=fnt[0]).get_name()
    fig, ax = plt.subplots(2, 4, figsize=(17, 7))
    col = {"dba": "#1f3b5c", "piecewise": "#c0392b", "linear": "#7f8c8d"}
    for a_, (j, f) in zip(ax.ravel(), enumerate(FEATS)):
        for m in S:
            a_.plot(prof[m][:, j], color=col[m], lw=1.6 if m == "dba" else 1.1, label=m)
        for k in tA:
            a_.axvline(k, color="#999", ls="--", lw=.7)
        a_.set_title(f"{f}: 투구 간 SD"); a_.set_xlabel("template 지점")
    ax[0, 0].legend()
    fig.suptitle(f"{pid}: 정렬 방법별 투구 간 SD ({len(ids)}개, 점선 = template onset·PKH·FS·BR*)")
    fig.tight_layout(); fig.savefig(O / "alignment_compare.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    main(load_config(sys.argv[1]))
