"""
단계 5: DTW 시간 정렬 (최단 기준 영상 + 대응 구간 자르기)
  5-1 기준 영상: 4개 이벤트(동작 시작·최고점·착지·릴리스)가 모두 있고 구간 범위가 정상인 영상 중
      유효 구간(frame_keep)이 가장 짧은 영상
  5-2 특징: 정규화 좌표 12관절 x,y (24차원, 몸통 길이 단위). 결측은 시간 보간으로만 채워 DTW 계산에 사용
  5-3 DTW: 기준 영상의 모든 프레임 i에 대상 영상 프레임 j_i를 하나씩 대응 (비대칭, 시작·끝 자유)
        - 대상 영상 안 어디서 시작하고 끝나도 됨 → 대응된 첫/끝 프레임 = 자르는 지점
        - 한 걸음에 대상 영상 0~3프레임 전진 (국소 속도비 0.5~3배), 0 전진은 연속 불가
          (제약이 없으면 기준 전체가 대상의 몇 프레임에 몰려 대응되는 퇴화가 생김)
        - 비용 = 대응 프레임 간 24차원 제곱거리 평균의 합 / 기준 길이
  5-4 결과: 잘라낸 원래 시간축 구간(cut_A), 기준 시간축으로 늘이고 줄인 좌표(A_warped), 대응 경로
  5-5 검증: 대상 영상의 이벤트가 기준 시간축에서 기준 영상 이벤트와 몇 프레임 어긋나는지
사용법: python s5_dtw.py <pose_30fps.npz> <s3_events.csv> <출력 폴더>
"""
import sys, os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pose_io import load_pose
from input_data import require_sample_counts

EVENTS = ["onset", "pkh", "fs", "br"]
MAXSTEP = 3
INF = np.inf


def fill(A):
    """(T,12,2) → (T,24), 결측은 시간 보간 + 양끝 복사. 전부 결측인 차원은 NaN 유지"""
    X = A.reshape(len(A), -1).astype(np.float64).copy()
    t = np.arange(len(X))
    for k in range(X.shape[1]):
        ok = ~np.isnan(X[:, k])
        if ok.sum() >= 2:
            X[:, k] = np.interp(t, t[ok], X[ok, k])
        elif ok.sum() == 1:
            X[:, k] = X[ok, k][0]
    return X


def dtw_subseq(R, Q):
    """R (m,d) 기준, Q (n,d) 대상. 반환: 경로 j_0..j_{m-1}, 평균 비용"""
    m, n = len(R), len(Q)
    diff = R[:, None, :] - Q[None, :, :]
    C = np.nanmean(diff ** 2, axis=2)                      # (m, n)
    C = np.where(np.isnan(C), 1e3, C)
    P0 = np.full((m, n), INF); P1 = np.full((m, n), INF); B1 = np.zeros((m, n), np.int8)
    P1[0] = C[0]                                           # 시작 자유
    for i in range(1, m):
        best = np.minimum(P0[i - 1], P1[i - 1])
        P0[i] = C[i] + P1[i - 1]                           # 0 전진 (직전은 반드시 전진)
        cand = np.full((MAXSTEP, n), INF)
        for k in range(1, MAXSTEP + 1):
            cand[k - 1, k:] = best[:-k]
        kk = np.argmin(cand, axis=0)
        P1[i] = C[i] + cand[kk, np.arange(n)]
        B1[i] = kk + 1
    last = np.minimum(P0[-1], P1[-1])
    j = int(np.argmin(last)); cost = last[j] / m           # 끝 자유
    state = 0 if P0[-1, j] <= P1[-1, j] else 1
    path = np.empty(m, np.int32); path[-1] = j
    for i in range(m - 1, 0, -1):
        if state == 0:
            state = 1                                      # 0 전진 직전은 전진 상태
        else:
            j -= int(B1[i, j])
            state = 0 if P0[i - 1, j] <= P1[i - 1, j] else 1
        path[i - 1] = j
    return path, float(cost)


def run_one(args):
    vid, r, ref_X, ref_ev, e = args
    keep = np.flatnonzero(r["frame_keep"]); k0, k1 = int(keep[0]), int(keep[-1])
    Q = fill(r["A"][k0:k1 + 1])
    path, cost = dtw_subseq(ref_X, Q)
    path = path + k0                                       # 전체 배열 행 번호로
    s, t_ = int(path[0]), int(path[-1])
    ts, fi = r["timestamps_sec"], r["frame_indices"]
    out = dict(video_id=vid, keep_start=k0, keep_end=k1,
               cut_start_idx=s, cut_end_idx=t_, cut_start_frame=int(fi[s]), cut_end_frame=int(fi[t_]),
               t_cut_start=round(float(ts[s]), 4), t_cut_end=round(float(ts[t_]), 4),
               cut_len=t_ - s + 1, cut_sec=round(float(ts[t_] - ts[s]), 4), dtw_cost=round(cost, 5),
               start_at_edge=s == k0, end_at_edge=t_ == k1)
    for ev in EVENTS:
        q = e.get(f"{ev}_idx")
        if q is None or not np.isfinite(q):
            out[f"{ev}_in_cut"] = np.nan; out[f"{ev}_ref_err"] = np.nan; continue
        q = int(q)
        out[f"{ev}_in_cut"] = q - s if s <= q <= t_ else np.nan           # 잘라낸 구간 안 행 번호
        if s <= q <= t_:
            i_map = int(np.argmin(np.abs(path - q)))                      # 기준 시간축 위치
            out[f"{ev}_ref_err"] = i_map - ref_ev[ev]
        else:
            out[f"{ev}_ref_err"] = np.nan
    warped = r["A"][path].astype(np.float32)
    cut = r["A"][s:t_ + 1].astype(np.float32)
    return out, path.astype(np.int16), warped, cut


if __name__ == "__main__":
    pose_path, ev_path, OUT = sys.argv[1:4]
    os.makedirs(OUT, exist_ok=True)
    pose = load_pose(pose_path)
    ev = pd.read_csv(ev_path).set_index("video_id")
    ev = ev[ev.step3_target]
    require_sample_counts("DTW 시간 정렬", [("이벤트 품질 기준을 통과한 정렬 대상", len(ev), 1, "개")])
    # 5-1 기준 영상
    keep_n = pd.Series({v: int(r["frame_keep"].sum()) for v, r in pose.items()})
    full = ev[ev.use_phase_norm & ev.ok_fs & ev.fs_idx.notna()].index
    require_sample_counts("DTW 기준 투구 선택", [("기존 이벤트 조건을 모두 만족하는 기준 후보", len(full), 1, "개")])
    ref_id = keep_n[full].sort_values().index[0]
    rr = pose[ref_id]; rk = np.flatnonzero(rr["frame_keep"]); r0, r1 = rk[0], rk[-1]
    ref_X = fill(rr["A"][r0:r1 + 1])
    ref_ev = {k: int(ev.loc[ref_id, f"{k}_idx"] - r0) for k in EVENTS}
    print(f"기준 영상 {ref_id}: {len(ref_X)}프레임 ({len(ref_X) / rr['fps']:.2f}초), 이벤트 위치 {ref_ev}")
    print(f"  (참고) 전체 최단 영상: {keep_n.idxmin()} {keep_n.min()}프레임")

    ids = [v for v in ev.index if v in pose]
    args = [(v, pose[v], ref_X, ref_ev, ev.loc[v].to_dict()) for v in ids]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run_one, args, chunksize=20))
    summ = pd.DataFrame([r[0] for r in res])
    summ = ev[["analysis_set", "season", "pitch"]].reset_index().merge(summ, on="video_id")
    # 5-5 정렬 성공 판정: 최고점·릴리스가 기준 시간축에서 ±5프레임(≈0.17초) 안에 대응되고,
    #     비용이 전체 99백분위 이하. 시작이 영상 첫 프레임에 붙은 경우는 동작 시작 부분이
    #     영상에 없을 수 있어 별도 표시만 함
    cost_hi = summ.dtw_cost.quantile(0.99)
    summ["dtw_ok"] = (summ.pkh_ref_err.abs() <= 5) & (summ.br_ref_err.abs() <= 5) & (summ.dtw_cost <= cost_hi)
    summ.to_csv(f"{OUT}/s5_dtw_summary.csv", index=False)
    cut_len = np.array([len(r[3]) for r in res])
    # 대응 경로만 저장한 가벼운 파일 (좌표는 pose_io.dtw_aligned로 다시 만듦)
    np.savez_compressed(f"{OUT}/s5_dtw_path.npz", video_id=np.array(ids), ref_id=np.array(ref_id),
                        ref_events=np.array([ref_ev[k] for k in EVENTS]), event_names=np.array(EVENTS),
                        path=np.stack([r[1] for r in res]))
    np.savez_compressed(f"{OUT}/s5_dtw_aligned.npz",
                        video_id=np.array(ids), ref_id=np.array(ref_id),
                        ref_events=np.array([ref_ev[k] for k in EVENTS]), event_names=np.array(EVENTS),
                        path=np.stack([r[1] for r in res]), A_warped=np.stack([r[2] for r in res]),
                        cut_A=np.concatenate([r[3] for r in res]), cut_len=cut_len,
                        joint_names=rr["joint_names"])

    # 요약
    print(f"\n정렬 {len(summ)}개 | 기준 길이 {len(ref_X)} | 잘린 길이 중앙값 {np.median(cut_len):.0f}프레임"
          f" (5–95%: {np.percentile(cut_len, 5):.0f}–{np.percentile(cut_len, 95):.0f})")
    print("시작이 영상 첫 프레임에 붙음:", summ.start_at_edge.sum(), "| 끝이 마지막 프레임에 붙음:", summ.end_at_edge.sum())
    print(f"정렬 성공(dtw_ok): {summ.dtw_ok.sum()} / {len(summ)}  (비용 상한 {cost_hi:.3f})")
    print(summ.groupby("analysis_set").dtw_ok.agg(["sum", "count"]).to_string())
    for k in EVENTS:
        e_ = summ[f"{k}_ref_err"].dropna()
        print(f"{k:5s} 대응 오차(프레임): n={len(e_)}, 중앙 |오차| {e_.abs().median():.1f}, "
              f"±2 이내 {np.mean(e_.abs() <= 2):.0%}, ±5 이내 {np.mean(e_.abs() <= 5):.0%}, 구간 밖 {summ[f'{k}_in_cut'].isna().sum() - ev[f'{k}_idx'].isna().sum()}")
