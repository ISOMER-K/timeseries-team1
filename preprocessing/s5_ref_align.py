"""
단계 5: 기준 클립(reference) 정렬 — 투수별

  기준 클립: 투수마다, 4개 이벤트가 모두 있고 구간이 타당한(use_phase_norm & ok_fs) 클립 중 frame_keep 이 가장 짧은 것
  정렬: 비대칭 subsequence DTW (ts_common.dtw_subseq). 기준 프레임마다 대상 프레임 1개, 시작·끝 자유
  성공(ref_dtw_ok): PKH·BR 대응 오차 ≤ ok_tol_sec (프레임 환산) & 비용 ≤ 투수별 ok_cost_quantile 분위수
  이 결과는 단계 7 DBA 의 초기 template 과 member 선정에 쓰인다.

입력: pose.npz, s4_events.csv
출력: s5_ref_align/ref_summary.csv, ref_path.npz (pack_concat: video_id, length, path), ref_info.csv
사용법: python s5_ref_align.py <config.yaml>
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from config import load_config, frames
import ts_common as tc

_G = {}


def _init(refs, maxstep):
    _G["refs"], _G["maxstep"] = refs, maxstep


def align_one(args):
    vid, pitcher, A, keep, ev = args
    R, ref_ev = _G["refs"][pitcher]
    k = np.flatnonzero(keep); k0, k1 = int(k[0]), int(k[-1])
    Q = tc.fill_nan_time(A[k0:k1 + 1].reshape(k1 - k0 + 1, -1))
    path, cost = tc.dtw_subseq(R, Q, _G["maxstep"])
    path = path + k0
    row = dict(video_id=vid, cut_start_idx=int(path[0]), cut_end_idx=int(path[-1]), cut_len=int(path[-1] - path[0] + 1),
               dtw_cost=round(cost, 5), start_at_edge=int(path[0]) == k0, end_at_edge=int(path[-1]) == k1)
    for e in tc.EVENTS:
        mi = tc.map_event_to_ref(path, ev[f"{e}_idx"])
        row[f"{e}_ref_err"] = mi - ref_ev[e] if np.isfinite(mi) else np.nan
    return row, path.astype(np.int32)


def run(cfg):
    P = tc.run_paths(cfg); p = cfg["stage5"]
    pose = tc.load_pose(P["pose"])
    ev = pd.read_csv(P["s4_events"]).set_index("video_id").loc[list(pose)]
    refs, info = {}, []
    for pid, g in ev.groupby("pitcher_id"):
        full = g[g.use_phase_norm & g.ok_fs & g.fs_idx.notna()].index
        if len(full) == 0:
            raise RuntimeError(f"{pid}: 기준 클립 후보(4개 이벤트 모두 타당)가 없다")
        keep_n = pd.Series({v: int(pose[v]["frame_keep"].sum()) for v in full})
        ref_id = keep_n.sort_values().index[0]
        rr = pose[ref_id]; rk = np.flatnonzero(rr["frame_keep"]); r0, r1 = rk[0], rk[-1]
        R = tc.fill_nan_time(rr["A"][r0:r1 + 1].reshape(r1 - r0 + 1, -1))
        ref_ev = {e: (int(ev.loc[ref_id, f"{e}_idx"] - r0) if np.isfinite(ev.loc[ref_id, f"{e}_idx"]) else np.nan) for e in tc.EVENTS}
        refs[pid] = (R, ref_ev)
        info.append(dict(pitcher_id=pid, ref_id=ref_id, ref_len=len(R), **{f"ref_{e}": ref_ev[e] for e in tc.EVENTS}))
    ids = list(pose)
    args = [(v, ev.loc[v, "pitcher_id"], pose[v]["A"], pose[v]["frame_keep"], ev.loc[v]) for v in ids]
    res = tc.pmap(align_one, args, initializer=_init, initargs=(refs, p["maxstep"]))
    summ = pd.DataFrame([r[0] for r in res])
    summ = ev[["pitcher_id", "analysis_set", "season", "pitch_type"]].reset_index().merge(summ, on="video_id")
    tol = {v: frames(p["ok_tol_sec"], pose[v]["fps"]) for v in ids}
    tol = summ.video_id.map(tol)
    cost_hi = summ.groupby("pitcher_id").dtw_cost.transform(lambda x: x.quantile(p["ok_cost_quantile"]))
    summ["ref_dtw_ok"] = (summ.pkh_ref_err.abs() <= tol) & (summ.br_ref_err.abs() <= tol) & (summ.dtw_cost <= cost_hi)
    d = P["s5_dir"]
    summ.to_csv(d / "ref_summary.csv", index=False)
    pd.DataFrame(info).to_csv(d / "ref_info.csv", index=False)
    np.savez_compressed(d / "ref_path.npz", **tc.pack_concat([r[1] for r in res], ids, key="path"))
    msg = [pd.DataFrame(info).to_string(index=False),
           f"정렬 {len(summ)} | ref_dtw_ok {int(summ.ref_dtw_ok.sum())}",
           summ.groupby(["pitcher_id", "analysis_set"]).ref_dtw_ok.agg(["sum", "count"]).to_string()]
    print("\n".join(msg)); tc.write_log(P["base"] / "s5_log.txt", msg)


if __name__ == "__main__":
    run(load_config(sys.argv[1]))
