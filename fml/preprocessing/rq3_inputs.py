"""
RQ3 입력 만들기 (C2): cutoff 이벤트 '이전 frame 만' 으로 계산한 입력 묶음. 모델은 만들지 않는다 (RQ3 담당자 몫).

설계 문서의 static → temporal 비교 4수준 + DTW timing variant 를 모두 만들어 둔다. 어느 것을 주 비교에 쓸지는 RQ3 담당자가 정한다.
  S  static snapshot       cutoff frame 1개의 시계열 feature 전부                      (S_<feature>)
  U  unordered summary     [관측 시작, cutoff] 구간의 mean / sd / min / max (순서 정보 없음) (U_<feature>_<stat>)
  T  temporal summary      cutoff 까지 끝난 이벤트 구간 duration, 이벤트 사이 변화량, 구간 기울기, 속도 peak 시각
  Q  ordered sequence      cutoff 직전 sequence_sec 구간의 시계열 (N, W+1, F) + valid/interp mask + 상대 시각
  P  prefix DTW timing     template 을 template 의 cutoff 지점까지 자르고, 투구도 cutoff 까지만 잘라 다시 DTW
                           → prefix time map 요약, prefix 정렬 비용, prefix cons_rmse  (전체 path 를 자른 값이 아님)

반드시 알아야 할 범위 (각 파일 열 이름과 rq3_inputs_dictionary.csv 에 기록)
  - 이벤트(onset, PKH, FS, BR*)는 전체 클립을 보고 검출했다 → 'retrospective pre-release' 설정. online 예측 아님.
  - 정규화 원점(PKH 골반)과 L(준비 자세)은 cutoff 이전 정보다 (cutoff 가 fs·br 일 때).
  - P 의 template 은 기본값이 단계 7 template (fit_scope = all_data: 평가 game 투구도 member 에 포함).
    독립 평가에는 rq3.template_ids_file (학습 game 목록) 로 template 을 다시 만든 결과를 써야 한다 (fit_scope = training_only).
  - S·U·T·Q 는 template 을 쓰지 않는다 (fit_scope = none). Scaling·imputation 은 모델 쪽에서 학습 fold 안에서 할 것.

입력: data/runs/<name>/ pose.npz, s4_events.csv, features/features_ts.npz, alignment_dba/templates.npz, s5_ref_align/
출력: data/runs/<name>/features/rq3_inputs/<scope>/cutoff_<ev>/  S.csv U.csv T.csv Q.npz P_prefix_dtw.csv
      data/runs/<name>/features/rq3_inputs/<scope>/rq3_inputs_dictionary.csv, rq3_log.txt
      <scope> = all_data | training_only
사용법: python rq3_inputs.py <config.yaml> [--template-ids <csv>]
"""
import sys, argparse, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from config import load_config, frames, resolve
from skeletons import RJ
import ts_common as tc
import s8_features as s8

DEFAULT_SUMMARY = ["throw_elbow_angle", "throw_shoulder_angle", "glove_elbow_angle", "lead_knee_angle", "back_knee_angle",
                   "lead_hip_angle", "back_hip_angle", "proj_trunk_tilt_deg", "trunk_len", "shoulder_dx", "hip_dx",
                   "bc_throw_wrist_x", "bc_throw_wrist_y", "bc_throw_elbow_x", "bc_throw_elbow_y", "wrist_rel_shoulder_x",
                   "wrist_rel_shoulder_y", "pelvis_x", "pelvis_y", "ankle_dist", "spd_throw_wrist", "spd_pelvis",
                   "angvel_throw_elbow", "angvel_lead_knee"]
EV_ORDER = ["onset", "pkh", "fs", "br"]
_G = {}


def _init(g):
    _G.update(g)


def one(args):
    vid, r, e, X, vm, im = args
    cut, feats, W, tmpl, tev, maxstep = _G["cut"], _G["feats"], _G["W"], _G["tmpl"], _G["tev"], _G["maxstep"]
    c_idx = e[f"{cut}_idx"]
    if not np.isfinite(c_idx) or (cut == "fs" and not bool(e["ok_fs"])):
        return None
    c = int(c_idx); t = r["timestamps_sec"]; A = r["A"]
    keep = np.flatnonzero(r["frame_keep"]); k0 = int(keep[0])
    if c < k0:
        return None
    fi = [s8.TS_IDX[f] for f in feats]
    base = dict(video_id=vid, cutoff=cut, cutoff_idx=c, t_cutoff=float(t[c]), obs_start_idx=k0,
                obs_sec=float(t[c] - t[k0]))
    # ---- S
    S = dict(base, **{f"S_{n}": float(X[c, k]) for k, n in enumerate(s8.TS_NAMES)})
    S["S_interp_frac"] = float(im[c].sum() / max(1, vm[c].sum()))
    # ---- U (순서 없는 요약, [k0, c])
    U = dict(base); seg = X[k0:c + 1][:, fi]
    with np.errstate(all="ignore"):
        for j, n in enumerate(feats):
            x = seg[:, j]; ok = np.isfinite(x).sum()
            U[f"U_{n}_mean"] = float(np.nanmean(x)) if ok else np.nan
            U[f"U_{n}_sd"] = float(np.nanstd(x, ddof=1)) if ok > 1 else np.nan
            U[f"U_{n}_min"] = float(np.nanmin(x)) if ok else np.nan
            U[f"U_{n}_max"] = float(np.nanmax(x)) if ok else np.nan
    U["U_n_frames"] = int(c - k0 + 1)
    # ---- T (temporal summary: cutoff 까지 끝난 이벤트만)
    Tt = dict(base)
    evs = {k: (int(e[f"{k}_idx"]) if np.isfinite(e[f"{k}_idx"]) else None) for k in EV_ORDER}
    if not bool(e["ok_fs"]):
        evs["fs"] = None
    upto = EV_ORDER[:EV_ORDER.index(cut) + 1]
    for a_, b_ in zip(upto[:-1], upto[1:]):
        ia, ib = evs[a_], evs[b_]
        Tt[f"T_dur_{a_}_{b_}_ms"] = float((t[ib] - t[ia]) * 1000) if ia is not None and ib is not None else np.nan
        for j, n in enumerate(feats):                          # 이벤트 사이 변화량과 평균 기울기 (원래 시간 기준)
            if ia is None or ib is None or ib <= ia:
                Tt[f"T_delta_{a_}_{b_}_{n}"] = np.nan; Tt[f"T_slope_{a_}_{b_}_{n}"] = np.nan; continue
            d = X[ib, fi[j]] - X[ia, fi[j]]
            Tt[f"T_delta_{a_}_{b_}_{n}"] = float(d); Tt[f"T_slope_{a_}_{b_}_{n}"] = float(d / (t[ib] - t[ia]))
    for a_ in upto[:-1]:                                       # 각 이벤트 → cutoff 까지 시간
        Tt[f"T_time_{a_}_to_cutoff_ms"] = float((t[c] - t[evs[a_]]) * 1000) if evs[a_] is not None else np.nan
    if evs["pkh"] is not None and c > evs["pkh"]:
        for f in ("spd_throw_wrist", "spd_pelvis", "spd_throw_elbow"):
            x = X[evs["pkh"]:c + 1, s8.TS_IDX[f]]
            if np.isfinite(x).sum() >= 3:
                k = evs["pkh"] + int(np.nanargmax(x))
                Tt[f"T_peak_{f}"] = float(X[k, s8.TS_IDX[f]]); Tt[f"T_tpeak_{f}_ms"] = float((t[k] - t[c]) * 1000)
            else:
                Tt[f"T_peak_{f}"] = np.nan; Tt[f"T_tpeak_{f}_ms"] = np.nan
    # ---- Q (ordered sequence)
    idx = np.arange(c - W, c + 1); inside = idx >= k0
    Q = np.full((W + 1, X.shape[1]), np.nan, np.float32); Q[inside] = X[idx[inside]]
    Qv = np.zeros((W + 1, X.shape[1]), bool); Qv[inside] = vm[idx[inside]]
    Qi = np.zeros((W + 1, X.shape[1]), bool); Qi[inside] = im[idx[inside]]
    Qt = np.full(W + 1, np.nan); Qt[inside] = t[idx[inside]] - t[c]
    # ---- P (prefix DTW: template 도 투구도 cutoff 까지)
    Pp = dict(base)
    tc_idx = tev.get(cut, -1)
    if tc_idx is not None and tc_idx > 2:
        R = tmpl[:tc_idx + 1].reshape(tc_idx + 1, -1)
        Qx = tc.fill_nan_time(A[k0:c + 1].reshape(c - k0 + 1, -1))
        # 비대칭 DTW 는 0-step 연속을 막으므로 투구 prefix 가 template prefix 의 절반보다 짧으면 경로가 존재하지 않는다
        Pp["P_too_short"] = bool(len(Qx) < (tc_idx + 2) // 2 + 1)
        if not Pp["P_too_short"]:
            path, cost = tc.dtw_subseq(R, Qx, maxstep); path = path + k0
            tau = t[path]
            Pp["P_cost"] = cost; Pp["P_end_gap_frames"] = int(c - path[-1]); Pp["P_start_idx"] = int(path[0])
            tph = tc.phase_labels(tc_idx + 1, tev["onset"] if tev["onset"] >= 0 else None, tev["pkh"],
                                  tev["fs"] if tev["fs"] <= tc_idx else None, tev["br"] if tev["br"] <= tc_idx else tc_idx + 10**6, True)
            for code, pname in {1: "windup", 2: "stride", 3: "arm_action"}.items():
                f = np.flatnonzero(tph == code)
                Pp[f"P_tmap_{pname}_ms"] = float((tau[min(f[-1] + 1, len(path) - 1)] - tau[f[0]]) * 1000) if len(f) >= 2 else np.nan
            k_s = tev["onset"] if tev["onset"] >= 0 else tev["pkh"]
            if tc_idx > k_s and tau[tc_idx] > tau[k_s]:
                kk = np.arange(k_s, tc_idx + 1)
                dev = (tau[kk] - tau[k_s]) / (tau[tc_idx] - tau[k_s]) - (kk - k_s) / (tc_idx - k_s)
                for code, pname in {1: "windup", 2: "stride", 3: "arm_action"}.items():
                    m = tph[kk] == code
                    Pp[f"P_warp_dev_{pname}"] = float(dev[m].mean()) if m.any() else np.nan
            Aal = A[path]
            for gname, joints in tc.JOINT_GROUPS.items():
                jj = [RJ[j] for j in joints]
                d = (Aal[:, jj] - tmpl[:tc_idx + 1][:, jj]) ** 2
                Pp[f"P_cons_rmse_{gname}"] = float(np.sqrt(np.nanmean(d))) if np.isfinite(d).any() else np.nan
    return S, U, Tt, (Q, Qv, Qi, Qt), Pp


def dictionary(scope_fit):
    rows = []
    add = lambda **k: rows.append(k)
    common = "cutoff 이전 frame 만 사용. 이벤트 위치는 전체 클립으로 검출(retrospective)"
    add(family="S_", level="S static", definition="cutoff frame 의 시계열 feature 값 (이름은 feature_dictionary 참고)",
        available_at="cutoff", alignment_scope="none", fit_scope="none", note=common)
    add(family="U_<f>_<mean|sd|min|max>", level="U unordered", definition="[관측 시작(frame_keep 첫 행), cutoff] 구간 요약. 순서 정보 없음",
        available_at="cutoff", alignment_scope="none", fit_scope="none", note=common)
    add(family="T_dur_*, T_delta_*, T_slope_*, T_time_*_to_cutoff_ms, T_peak_*, T_tpeak_*", level="T temporal summary",
        definition="cutoff 까지 끝난 이벤트 구간의 실제 duration(원래 timestamp), 이벤트 사이 변화량·평균 기울기, 이벤트→cutoff 시간, [PKH, cutoff] 속도 peak 와 시각",
        available_at="cutoff", alignment_scope="none", fit_scope="none", note=common)
    add(family="Q.npz (X, valid_mask, interp_mask, t_rel_sec)", level="Q ordered sequence",
        definition="cutoff 직전 sequence_sec 구간의 시계열 feature 전부 (관측 시작 이전은 NaN, mask False)",
        available_at="cutoff", alignment_scope="none", fit_scope="none", note=common)
    add(family="P_*", level="P prefix DTW timing (variant)",
        definition="template 을 template cutoff 지점까지, 투구를 cutoff 까지 잘라 다시 DTW. P_tmap_* = phase 별 대응 시간, P_warp_dev_* = warp profile, P_cons_rmse_* = prefix template RMSE, P_cost/P_end_gap_frames = QC",
        available_at="cutoff", alignment_scope="prefix", fit_scope=scope_fit,
        note=common + ("" if scope_fit == "training_only" else ". template 에 평가 game 이 포함됨 → 독립 평가용으로 쓰지 말 것"))
    return pd.DataFrame(rows)


def run(cfg, template_ids=None, pose=None, feat_dir=None):
    """pose: 미리 읽은 pose dict (없으면 pose.npz). feat_dir: features_ts.npz 가 있는 폴더이자 출력 상위 폴더 (없으면 features/)"""
    P = tc.run_paths(cfg); q = cfg["rq3"]
    log = []; say = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))
    pose = pose if pose is not None else tc.load_pose(P["pose"])
    FD = feat_dir or P["feat_dir"]
    ev = pd.read_csv(P["s4_events"]).set_index("video_id")
    Xd, names, extra = tc.load_features_ts(FD / "features_ts.npz")
    with np.load(FD / "features_ts.npz") as z:
        vmd = tc.unpack_concat({k: z[k] for k in ("video_id", "length", "valid_mask")}, "valid_mask")
        imd = tc.unpack_concat({k: z[k] for k in ("video_id", "length", "interp_mask")}, "interp_mask")
    if names != s8.TS_NAMES:
        raise ValueError("features_ts.npz 의 feature 순서가 s8_features.TS_NAMES 와 다르다 → 단계 8 을 다시 실행할 것")
    feats = q.get("summary_feats") or DEFAULT_SUMMARY
    ids = [v for v in pose if v in Xd]
    tid = template_ids or q.get("template_ids_file")
    scope = "training_only" if tid else "all_data"
    # template: 투수별. training_only 면 지정 목록으로 다시 만든다 (s7.make_template)
    with np.load(P["align_dir"] / "templates.npz") as z:
        tpl = {str(pid): (z[f"template_{i}"].astype(np.float64),
                          dict(zip([str(e) for e in z["event_names"]], z[f"events_{i}"].tolist()))) for i, pid in enumerate(z["pitchers"])}
    if tid:
        import s7_dba_align as s7
        ref = pd.read_csv(P["s5_dir"] / "ref_summary.csv").set_index("video_id")
        with np.load(P["s5_dir"] / "ref_path.npz") as z:
            ref_path = tc.unpack_concat({k: z[k] for k in z.files}, "path")
        evp = ev.loc[[v for v in ev.index if v in pose]]
        p7 = {**cfg["stage7"], "member_ids_file": tid}         # 단계 7 과 같은 member 규칙(member_query) + 학습 목록 제한
        for pid, g in evp.groupby("pitcher_id"):
            mem = s7.select_members(g, ref.loc[g.index, "ref_dtw_ok"].astype(bool), p7, say)
            say(f"[{pid}] training_only template member {len(mem)}개 ({tid}, member_query = {p7.get('member_query')})")
            tmpl, tev, _, _ = s7.make_template(pose, mem, ev, ref_path, cfg, say)
            tpl[str(pid)] = (tmpl, tev)
    out_root = FD / "rq3_inputs" / scope
    for cut in q["cutoffs"]:
        D = out_root / f"cutoff_{cut}"; D.mkdir(parents=True, exist_ok=True)
        W = frames(q["sequence_sec"], cfg["stage2"]["target_fps"])
        res_all = []
        for pid in sorted({str(ev.loc[v, "pitcher_id"]) for v in ids}):
            pv = [v for v in ids if str(ev.loc[v, "pitcher_id"]) == pid]
            tmpl, tev = tpl[pid]
            g = dict(cut=cut, feats=feats, W=W, tmpl=tmpl, tev=tev, maxstep=cfg["stage5"]["maxstep"])
            res = tc.pmap(one, [(v, pose[v], ev.loc[v], Xd[v], vmd[v], imd[v]) for v in pv], initializer=_init, initargs=(g,))
            res_all += [(v, r) for v, r in zip(pv, res) if r is not None]
        vids = [v for v, _ in res_all]
        meta = ev.loc[vids, ["pitch_uid", "pitcher_id", "game_id", "analysis_set", "season", "pitch_type"]].reset_index()
        for k, name in ((0, "S"), (1, "U"), (2, "T"), (4, "P_prefix_dtw")):
            df = meta.merge(pd.DataFrame([r[k] for _, r in res_all]), on="video_id")
            df.to_csv(D / f"{name}.csv", index=False, float_format="%.5g")
        np.savez_compressed(D / "Q.npz", video_id=np.array(vids), feature_names=np.array(s8.TS_NAMES),
                            X=np.stack([r[3][0] for _, r in res_all]), valid_mask=np.stack([r[3][1] for _, r in res_all]),
                            interp_mask=np.stack([r[3][2] for _, r in res_all]), t_rel_sec=np.stack([r[3][3] for _, r in res_all]),
                            rel_frame=np.arange(-W, 1), cutoff=np.array(cut))
        pp = pd.DataFrame([r[4] for _, r in res_all])
        say(f"[cutoff {cut} | template {scope}] 투구 {len(vids)} (전체 {len(ids)}) | Q 길이 {W + 1} | "
            f"P 계산 {int(pp.P_cost.notna().sum()) if 'P_cost' in pp else 0}, P 끝 차이 중앙값 {pp.P_end_gap_frames.median() if 'P_end_gap_frames' in pp else np.nan} frame")
    dictionary("training_only" if tid else "all_data").to_csv(out_root / "rq3_inputs_dictionary.csv", index=False, encoding="utf-8-sig")
    tc.write_log(out_root / "rq3_log.txt", log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--template-ids", default=None)
    a = ap.parse_args()
    run(load_config(a.config), a.template_ids)
