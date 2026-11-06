"""
단계 3: 좌표 정규화 (단계 4 이벤트를 쓰므로 단계 4 뒤에 실행)

  원점 = PKH 프레임의 골반 중심 (없으면 ±origin_search_frames 안 가장 가까운 유효 프레임). 투구마다 한 점
  크기 L = 준비 자세(onset 직전 stance_sec) torso 길이 중앙값 → 없으면 같은 (투수, 경기) 중앙값 → 없으면 PKH ±0.1초
  A = (xy − 원점) / L, y 반전(위쪽 +). 좌투수이고 mirror_lefty=True 이면 x 도 반전(우투수와 같은 방향)
  style: onset→PKH 가 style_split_sec 보다 짧으면 quick, 길면 slow (와인드업/세트 근사, 미검증)

카메라 각도 보정(경기 단위 affine)은 예전 버전에서 4가지 방식(S, SH, M, MH)을 split-half 로 검증했고 모두 기준 미달이라
넣지 않았다 (검증 수치와 결정 기록: docs/decisions/D01_affine_none.md. 예전 검증 코드는 삭제됨).
→ 여기서 만드는 A 는 설계 문서의 A_uncal(보정 전 좌표)과 같다. pose.npz 에 affine_method="none" 으로 기록한다.
  "camera 차이를 제거했다"고 해석하지 말 것.

입력: clean/*.npz, s4_events.csv (step3_target)
출력: pose.npz (ts_common.save_pose 형식, kp_conf 포함), s3_summary.csv
사용법: python s3_normalize.py <config.yaml>
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from config import load_config, frames
import ts_common as tc


def nearest_valid(arr, i, k=2):
    for d in range(k + 1):
        for j in (i - d, i + d):
            if 0 <= j < len(arr) and not np.isnan(arr[j]).any():
                return arr[j], d
    return None, None


def run(cfg):
    P = tc.run_paths(cfg); p = cfg["stage3"]; st = cfg["stage4"]["stance_sec"]
    ev = pd.read_csv(P["s4_events"])
    T = ev[ev.step3_target].reset_index(drop=True)
    recs, raw = [], {}
    for _, r in T.iterrows():
        c = np.load(P["clean_dir"] / f"{r.video_id}.npz")
        xy = c["xy"].astype(float); fps = float(c["fps"])
        hip = xy[:, tc.HIPS].mean(1); sh = xy[:, tc.SHOULDERS].mean(1)
        torso = np.linalg.norm(sh - hip, axis=1)
        pkh = int(r.pkh_idx)
        origin, odist = nearest_valid(hip, pkh, p["origin_search_frames"])
        L_st = np.nan
        if bool(r.stance_ok) and not np.isnan(r.onset_idx):
            o = int(r.onset_idx); L_st = np.nanmedian(torso[max(0, o - frames(st, fps)):o + 1])
        L_pk = np.nanmedian(torso[max(0, pkh - frames(0.1, fps)):pkh + frames(0.1, fps) + 1])
        style = ("quick" if r.d_onset_pkh_ms < p["style_split_sec"] * 1000 else "slow") if not np.isnan(r.d_onset_pkh_ms) else "unknown"
        recs.append(dict(video_id=r.video_id, pitcher_id=r.pitcher_id, throws=r.throws, game_id=r.game_id,
                         analysis_set=r.analysis_set, fps=fps,
                         origin_x=None if origin is None else origin[0], origin_y=None if origin is None else origin[1],
                         origin_offset_frames=odist, L_stance=L_st, L_pkh=L_pk, style=style))
        raw[r.video_id] = c
    R = pd.DataFrame(recs)
    n_all = len(R)
    R = R[R.origin_x.notna()].reset_index(drop=True)
    gk = ["pitcher_id", "game_id"]
    gL = R.groupby(gk).L_stance.transform("median")
    R["L"] = R.L_stance.fillna(gL).fillna(R.L_pkh)
    R["L_source"] = np.where(R.L_stance.notna(), "stance", np.where(gL.notna(), "game_median", "pkh_self"))
    R["L_dev_flag"] = (R.L / gL - 1).abs() > p["L_dev"]
    R["mirrored"] = p["mirror_lefty"] & R.throws.eq("L")

    recs_out = {}
    for _, r in R.iterrows():
        c = raw[r.video_id]
        a = (c["xy"].astype(float) - np.array([r.origin_x, r.origin_y])) / r.L
        a[..., 1] *= -1
        if r.mirrored:
            a[..., 0] *= -1
        recs_out[r.video_id] = dict(A=a.astype(np.float32), valid=~np.isnan(a[..., 0]), interpolated=c["interpolated"],
                                    removed_reason=c["removed_reason"], frame_keep=c["frame_keep"],
                                    timestamps_sec=c["timestamps_sec"], frame_indices=c["frame_indices"],
                                    kp_conf=c["sc"].astype(np.float16), fps=r.fps,
                                    origin_px=np.array([r.origin_x, r.origin_y]), L_px=r.L, mirrored=bool(r.mirrored))
    ids = list(R.video_id)
    tc.save_pose(P["pose"], recs_out, ids)
    R["affine_method"] = tc.AFFINE_METHOD
    cols = ["video_id", "pitcher_id", "throws", "game_id", "analysis_set", "origin_x", "origin_y", "origin_offset_frames",
            "L", "L_source", "L_dev_flag", "style", "mirrored", "affine_method"]
    R[cols].rename(columns={"L": "L_px"}).to_csv(P["s3_summary"], index=False)
    msg = [f"대상 {n_all} | 정규화 {len(R)} | PKH 골반 없음 제외 {n_all - len(R)}",
           f"L 출처: {R.L_source.value_counts().to_dict()} | L 이상 플래그: {int(R.L_dev_flag.sum())}",
           f"style: {R['style'].value_counts().to_dict()} | 좌우 반전(좌투수): {int(R.mirrored.sum())}"]
    print("\n".join(msg)); tc.write_log(P["base"] / "s3_log.txt", msg)


if __name__ == "__main__":
    run(load_config(sys.argv[1]))
