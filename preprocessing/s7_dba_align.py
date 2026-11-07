"""
단계 7: DBA(DTW Barycenter Averaging) 대표 동작 template 생성과 재정렬 — 투수별

방법 (Petitjean et al. 2011 DBA 를 subsequence 정렬에 맞춘 변형)
  - member: 투수마다 단계 5 ref_dtw_ok 이면서 member_query(설정, s4_events 열 기준 pandas query)를 만족하는 클립.
            member 가 min_members 보다 적으면 그 투수의 ref_dtw_ok 클립 전체를 쓴다.
  - 초기 template: 단계 5 경로로 정렬된 member 좌표의 프레임별 평균 (길이 = 그 투수의 기준 클립 길이)
  - 반복: (1) 비대칭 subsequence DTW 로 member 의 자를 구간을 찾고
          (2) 잘린 구간과 template 을 대칭 DTW(끝점 고정, band)로 맞춰 대응된 "모든" 프레임 좌표를 평균
          (3) 변화량 < tol 이거나 member 평균 정렬 비용이 patience 번 연속 최소값보다 나빠지면 종료,
              비용이 가장 낮았던 template 을 쓴다 (early stopping)
    · 비대칭 경로(template 프레임마다 1개 대응)로 평균하면 빠른 동작 구간에서 template 이 점점 느려지는 drift 가 생겼다
      (Gerrit Cole 시험: arm action warp ratio 0.57, 0-step 44%) → 대칭 대응으로 평균
    · 반복을 계속하면 peak 이 깎여 정렬 비용이 다시 오른다 → 비용 최소 template 선택
  - template 이벤트 위치 = member 이벤트가 대응된 template 프레임의 중앙값
  - 그 투수의 전체 클립을 최종 template 에 재정렬. dtw_ok = PKH·BR 오차 ≤ ok_tol_sec(프레임) & 비용 ≤ 투수별 분위수
  - template 길이 = 단계 5 기준 클립(가장 짧은 클립) 길이를 물려받는다 (모양은 평균, 시간 칸 수는 짧은 클립 기준).
  - member 범위(fit_scope): 기본은 member_query 를 만족하는 전체(all_data). RQ3 처럼 학습 game 만 써야 하면
    stage7.member_ids_file (video_id 또는 game_id 열이 있는 CSV) 로 제한하거나, make_template() 을 직접 호출한다.
  - path 의미: path[k] = template k 번째 프레임에 대응한 클립 pose 배열의 행 번호 (frame_keep 밖 행까지 포함한 전체 배열 기준).
    실제 시각 = pose[v]["timestamps_sec"][path[k]] (time map). 경로 품질: path_zero_steps, path_max_step, path_maxstep_jumps

입력: pose.npz, s4_events.csv, s5_ref_align/
출력: alignment_dba/ templates.npz, template_info.csv, dba_path.npz (pack_concat: video_id, length, path, pitcher_id),
      dba_summary.csv, dba_compare.csv, dba_check_<pitcher>.png, s7_log.txt
사용법: python s7_dba_align.py <config.yaml>
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from config import load_config, frames, resolve
from skeletons import RJ
import ts_common as tc

_G = {}


def _init(template_X, maxstep, band):
    _G["R"], _G["maxstep"], _G["band"] = template_X, maxstep, band


def _align(args):
    A, keep = args
    k = np.flatnonzero(keep); k0, k1 = int(k[0]), int(k[-1])
    Q = tc.fill_nan_time(A[k0:k1 + 1].reshape(k1 - k0 + 1, -1))
    path, cost = tc.dtw_subseq(_G["R"], Q, _G["maxstep"])
    return path + k0, cost


def _contrib(args):
    A, keep = args
    R = _G["R"]; m = len(R)
    p, cost = _align(args)
    seg = A[p[0]:p[-1] + 1].reshape(p[-1] - p[0] + 1, -1).astype(np.float64)
    pairs = tc.dtw_symmetric_assoc(R, tc.fill_nan_time(seg), _G["band"])
    ssum = np.zeros((m, seg.shape[1])); cnt = np.zeros((m, seg.shape[1]))
    vals = seg[pairs[:, 1]]; ok = ~np.isnan(vals)
    np.add.at(ssum, pairs[:, 0], np.where(ok, vals, 0.0)); np.add.at(cnt, pairs[:, 0], ok)
    return ssum, cnt, cost


def _pool(fn, template, items, cfg):
    return tc.pmap(fn, items, initializer=_init,
                   initargs=(template.reshape(len(template), -1), cfg["stage5"]["maxstep"], cfg["stage7"]["band"]))


def build_template(template, items, cfg, say):
    p = cfg["stage7"]; hist = []; best = (np.inf, template, 0); worse = 0
    for it in range(1, p["max_iter"] + 1):
        res = _pool(_contrib, template, items, cfg)
        ssum = sum(r[0] for r in res); cnt = sum(r[1] for r in res)
        new = (ssum / np.where(cnt > 0, cnt, np.nan)).reshape(template.shape)
        new = np.where(np.isnan(new), template, new)
        cost_prev = float(np.mean([r[2] for r in res])); change = float(np.nanmean(np.abs(new - template)))
        hist.append((it - 1, change, cost_prev))
        say(f"    반복 {it}: 입력 template(반복 {it - 1}) 정렬 비용 {cost_prev:.5f}, 갱신 변화량 {change:.5f}")
        if cost_prev < best[0]:
            best, worse = (cost_prev, template, it - 1), 0
        else:
            worse += 1
        template = new
        if change < p["tol"] or worse >= p["patience"]:
            break
    say(f"    선택: 반복 {best[2]} 결과 template (member 평균 정렬 비용 {best[0]:.5f})")
    return best[1], hist, best[2]


def make_template(pose, members, ev, ref_path, cfg, say=print):
    """member 목록 → DBA template.  RQ3 처럼 학습 game 만으로 template 을 다시 만들 때도 이 함수를 쓴다 (C1).
    pose: tc.load_pose 결과, members: video_id 리스트, ev: s4_events (index=video_id), ref_path: 단계 5 경로 dict.
    반환: template (L,12,2), 이벤트 위치 dict, 반복 기록, 선택된 반복 번호"""
    template = np.nanmean(np.stack([pose[v]["A"][ref_path[v]] for v in members]), axis=0)
    items_m = [(pose[v]["A"], pose[v]["frame_keep"]) for v in members]
    template, hist, chosen = build_template(template, items_m, cfg, say)
    res_m = _pool(_align, template, items_m, cfg)
    tev, spread = {}, {}
    for e in tc.EVENTS:
        mm = np.array([tc.map_event_to_ref(pth, ev.loc[v, f"{e}_idx"]) for v, (pth, _) in zip(members, res_m)], float)
        tev[e] = int(np.nanmedian(mm)) if np.isfinite(mm).any() else -1
        spread[e] = int(np.isfinite(mm).sum())
    say(f"    template 이벤트 위치: {tev} (대응된 member 수 {spread})")
    return template, tev, hist, chosen


def align_clips(template, pose, ids, cfg):
    """template 에 클립들을 비대칭 subsequence DTW 로 정렬 → [(path, cost), ...].
    path[k] = template k 번째 프레임에 대응한 '그 클립 pose 배열의 행 번호' (frame_keep 밖 행 포함 전체 배열 기준)"""
    return _pool(_align, template, [(pose[v]["A"], pose[v]["frame_keep"]) for v in ids], cfg)


def path_qc(path, maxstep):
    """경로 품질: 0-step(같은 대상 프레임 반복) 수, 최대 전진 폭, maxstep 전진(건너뜀) 수"""
    step = np.diff(path)
    return dict(path_zero_steps=int((step == 0).sum()), path_max_step=int(step.max()) if len(step) else 0,
                path_maxstep_jumps=int((step >= maxstep).sum()))


def select_members(g, ok, p7, say):
    """템플릿 member 고르기: ref_dtw_ok & member_query & (member_ids_file 이 있으면 그 목록 안)"""
    cand = g[ok.values]
    members = cand.query(p7["member_query"]) if p7.get("member_query") else cand
    if p7.get("member_ids_file"):
        lst = pd.read_csv(resolve(p7["member_ids_file"]))
        if "video_id" in lst.columns:
            members = members[members.index.isin(lst.video_id.astype(str))]
        elif "game_id" in lst.columns:
            members = members[members.game_id.astype(str).isin(lst.game_id.astype(str))]
        else:
            raise ValueError("member_ids_file 에는 video_id 또는 game_id 열이 있어야 한다")
        say(f"    member_ids_file 제한 → {len(members)}개")
    members = list(members.index)
    if len(members) < p7["min_members"]:
        say(f"    member {len(members)}개 < min_members {p7['min_members']} → ref_dtw_ok 전체 {len(cand)}개 사용")
        members = list(cand.index)
    return members


def run(cfg):
    P = tc.run_paths(cfg); D = P["align_dir"]; p7 = cfg["stage7"]; p5 = cfg["stage5"]
    log = []; say = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))
    pose = tc.load_pose(P["pose"])
    ev = pd.read_csv(P["s4_events"]).set_index("video_id").loc[list(pose)]
    ref = pd.read_csv(P["s5_dir"] / "ref_summary.csv").set_index("video_id")
    with np.load(P["s5_dir"] / "ref_path.npz") as z:
        ref_path = tc.unpack_concat({k: z[k] for k in z.files}, "path")
    templates, rows_all, paths_all, info = {}, [], {}, []
    fit_scope = "restricted:" + str(p7["member_ids_file"]) if p7.get("member_ids_file") else "all_data"
    for pi, (pid, g) in enumerate(ev.groupby("pitcher_id")):
        say(f"[투수 {pid}] 클립 {len(g)}")
        members = select_members(g, ref.loc[g.index, "ref_dtw_ok"].astype(bool), p7, say)
        say(f"    template member {len(members)}개 (fit_scope={fit_scope})")
        template, tev, hist, chosen = make_template(pose, members, ev, ref_path, cfg, say)
        ids = list(g.index)
        res = align_clips(template, pose, ids, cfg)
        for v, (pth, cost) in zip(ids, res):
            r = pose[v]; ts, fi = r["timestamps_sec"], r["frame_indices"]
            keep = np.flatnonzero(r["frame_keep"]); s, t_ = int(pth[0]), int(pth[-1])
            row = dict(video_id=v, pitcher_id=pid, cut_start_idx=s, cut_end_idx=t_, cut_start_frame=int(fi[s]),
                       cut_end_frame=int(fi[t_]), t_cut_start=round(float(ts[s]), 4), t_cut_end=round(float(ts[t_]), 4),
                       cut_len=t_ - s + 1, dtw_cost=round(cost, 5), start_at_edge=s == keep[0], end_at_edge=t_ == keep[-1],
                       tol_frames=frames(p5["ok_tol_sec"], r["fps"]), **path_qc(pth, p5["maxstep"]))
            for e in tc.EVENTS:
                mi = tc.map_event_to_ref(pth, ev.loc[v, f"{e}_idx"])
                row[f"{e}_ref_err"] = mi - tev[e] if np.isfinite(mi) and tev[e] >= 0 else np.nan
            rows_all.append(row); paths_all[v] = pth.astype(np.int32)
        templates[pid] = dict(template=template.astype(np.float32), events=np.array([tev[e] for e in tc.EVENTS]),
                              members=np.array(members), history=np.array(hist))
        info.append(dict(pitcher_id=pid, index=pi, template_len=len(template), n_members=len(members),
                         chosen_iteration=chosen, fit_scope=fit_scope, **{f"t_{e}": tev[e] for e in tc.EVENTS}))
    summ = pd.DataFrame(rows_all)
    cost_hi = summ.groupby("pitcher_id").dtw_cost.transform(lambda x: x.quantile(p5["ok_cost_quantile"]))
    summ["dtw_ok"] = (summ.pkh_ref_err.abs() <= summ.tol_frames) & (summ.br_ref_err.abs() <= summ.tol_frames) & (summ.dtw_cost <= cost_hi)
    meta = ev[["pitch_uid", "game_id", "analysis_set", "season", "pitch_type"]].reset_index()
    refc = ref[["ref_dtw_ok", "pkh_ref_err", "fs_ref_err", "br_ref_err", "dtw_cost"]].add_prefix("ref_").rename(
        columns={"ref_ref_dtw_ok": "ref_dtw_ok"}).reset_index()
    summ = meta.merge(summ, on="video_id").merge(refc, on="video_id", how="left")
    summ.to_csv(D / "dba_summary.csv", index=False)
    ids = list(summ.video_id)
    np.savez_compressed(D / "dba_path.npz", **tc.pack_concat([paths_all[v] for v in ids], ids, key="path",
                                                             pitcher_id=summ.pitcher_id.astype(str).to_numpy(dtype=str)))
    tz = {"pitchers": np.array([str(i["pitcher_id"]) for i in info]), "event_names": np.array(tc.EVENTS),
          "joint_names": np.array(list(RJ))}
    for i in info:
        t = templates[i["pitcher_id"]]
        for k, v in t.items():
            tz[f"{k}_{i['index']}"] = v
    np.savez_compressed(D / "templates.npz", **tz)
    pd.DataFrame(info).to_csv(D / "template_info.csv", index=False)
    cmp = []
    for pid, g in summ.groupby("pitcher_id"):
        for e in ["pkh", "fs", "br"]:
            for tag, col in (("ref (단계 5)", f"ref_{e}_ref_err"), ("DBA (단계 7)", f"{e}_ref_err")):
                x = g[col].dropna(); tol = g.tol_frames.median()
                cmp.append(dict(pitcher_id=pid, event=e, alignment=tag, n=len(x), median_abs_err=x.abs().median(),
                                within_2=(x.abs() <= 2).mean(), within_tol=(x.abs() <= tol).mean()))
    cmp = pd.DataFrame(cmp); cmp.round(4).to_csv(D / "dba_compare.csv", index=False)
    say(f"\n전체 {len(summ)} | dtw_ok {int(summ.dtw_ok.sum())} (단계 5 ref_dtw_ok {int(summ.ref_dtw_ok.sum())})")
    say(summ.groupby(["pitcher_id", "analysis_set"])[["dtw_ok", "ref_dtw_ok"]].sum().astype(int).to_string())
    say("[이벤트 대응 오차 비교]\n" + cmp.round(3).to_string(index=False))
    tc.write_log(D / "s7_log.txt", log)
    _figures(D, pose, templates, info, summ, paths_all, ref_path)


def _figures(D, pose, templates, info, summ, paths_all, ref_path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    f = [x for x in fm.findSystemFonts() if "Nanum" in x or ("Noto" in x and "CJK" in x)]
    if f:
        fm.fontManager.addfont(f[0]); plt.rcParams["font.family"] = fm.FontProperties(fname=f[0]).get_name()
    series = [(RJ["lead_knee"], 1, "lead knee 높이 y"), (RJ["throw_wrist"], 1, "throw wrist 높이 y"),
              (RJ["throw_wrist"], 0, "throw wrist 좌우 x")]
    for i in info[:6]:
        pid = i["pitcher_id"]; t = templates[pid]
        mem = list(t["members"]); rng = np.random.default_rng(0)
        pick = rng.choice(mem, min(120, len(mem)), replace=False)
        fig, ax = plt.subplots(2, 3, figsize=(15, 7.5), sharey="col")
        for c, (j, d, name) in enumerate(series):
            for v in pick:
                ax[0, c].plot(pose[v]["A"][ref_path[v], j, d], lw=.5, alpha=.3, color="#7a7a7a")
                ax[1, c].plot(pose[v]["A"][paths_all[v], j, d], lw=.5, alpha=.3, color="#3b6ea5")
            ax[1, c].plot(t["template"][:, j, d], color="k", lw=2, label="DBA template")
            for k in t["events"]:
                if k >= 0:
                    ax[1, c].axvline(k, color="#c0392b", ls="--", lw=.8)
            ax[0, c].set_title(f"{name} — 단계 5 (기준 클립)"); ax[1, c].set_title(f"{name} — 단계 7 (DBA template)")
        ax[1, 0].legend(loc="lower right")
        fig.suptitle(f"{pid}: member {len(pick)}개 무작위 (빨간 점선 = template 이벤트)")
        fig.tight_layout(); fig.savefig(D / f"dba_check_{tc.slug(pid)}.png", dpi=90); plt.close(fig)


if __name__ == "__main__":
    run(load_config(sys.argv[1]))
