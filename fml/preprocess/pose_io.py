"""전처리 결과의 압축 저장·불러오기와 저장된 DTW 경로 적용.

pack_pose: norm/과 clean/을 pose_30fps.npz 형식으로 묶습니다.
load_pose: 압축된 배열을 투구별 좌표·시간·품질 정보로 복원합니다.
unpack_pose: 압축 파일을 투구별 NPZ로 풀어 저장합니다.
dtw_aligned: 저장된 DTW 경로를 적용하며 새 정렬을 계산하지 않습니다.

좌표는 저장할 때 몸통 길이의 0.001 단위로 반올림합니다.
불러오기는 저장된 정밀도를 복원하며 반올림 전 좌표를 되살리지는 않습니다.
정규화 좌표의 원점은 PKH 골반, 단위는 몸통 길이, y는 위쪽이 양수입니다.
픽셀 복원: x_px = A_x * L_px + origin_px[0]
           y_px = origin_px[1] - A_y * L_px

파이썬 사용: from pose_io import load_pose, dtw_aligned
명령행 사용: python pose_io.py --help
"""
import argparse
import glob
import os
import numpy as np



def pack_pose(source_dir, output_npz):
    """투구별 정규화·정제 결과를 압축 NPZ 하나로 저장합니다."""
    NAN = -32768
    fs = sorted(glob.glob(f"{source_dir}/norm/*.npz"))
    vids, lens = [], []
    A_l, V_l, I_l, R_l, K_l, T_l, F_l, fps, org, L = [], [], [], [], [], [], [], [], [], []
    J12 = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    for f in fs:
        z = np.load(f); v = os.path.basename(f)[:-4]; c = np.load(f"{source_dir}/clean/{v}.npz")
        assert np.array_equal(z["frame_indices"], c["frame_indices"])
        vids.append(v); lens.append(len(z["timestamps_sec"]))
        a = z["A"].astype(np.float64); q = np.round(a * 1000); q[np.isnan(a)] = 0
        d = q.copy(); d[1:] -= q[:-1]                          # 영상마다 시간 차분
        A_l.append(d.astype(np.int16)); V_l.append(z["valid"]); I_l.append(z["interpolated"])
        R_l.append(c["removed_reason"][:, J12]); K_l.append(c["frame_keep"])
        tu = np.round(z["timestamps_sec"] * 1e6).astype(np.int64); T_l.append(np.r_[tu[0], np.diff(tu)]); F_l.append(z["frame_indices"])
        fps.append(float(z["fps"])); org.append(z["origin_px"]); L.append(float(z["L_px"]))
        names = z["joint_names"]; codes = c["reason_codes"]
    D = np.concatenate(A_l).transpose(1, 2, 0).copy()          # (12, 2, 전체프레임)
    u = np.frombuffer(D.tobytes(), np.uint8)
    nanmask = np.isnan(np.concatenate([np.load(f)["A"] for f in fs])[..., 0])
    np.savez_compressed(output_npz, video_id=np.array(vids), length=np.array(lens),
        A_hi=u[1::2].copy(), A_lo=u[0::2].copy(), A_nan=np.packbits(nanmask),
        valid=np.packbits(np.concatenate(V_l)), interpolated=np.packbits(np.concatenate(I_l)),
        removed_reason=np.concatenate(R_l).astype(np.int8), frame_keep=np.packbits(np.concatenate(K_l)),
        ts_us_delta=np.concatenate(T_l), frame_indices=np.concatenate(F_l).astype(np.int32),
        fps=np.array(fps), origin_px=np.array(org), L_px=np.array(L),
        joint_names=names, reason_codes=codes)
    print(len(vids), sum(lens), os.path.getsize(output_npz) / 1e6, "MB")


def load_pose(path):
    """압축 결과를 {투구 ID: 좌표·시간·품질 정보} 형태로 읽습니다."""
    with np.load(path) as f:
        z = {k: f[k] for k in f.files}            # 한 번만 읽기
    n, lens = len(z["video_id"]), z["length"]; N = int(lens.sum())
    raw = np.empty(z["A_hi"].size * 2, np.uint8); raw[1::2] = z["A_hi"]; raw[0::2] = z["A_lo"]
    D = np.frombuffer(raw.tobytes(), np.int16).reshape(12, 2, N).transpose(2, 0, 1)
    bits = lambda k, shape: np.unpackbits(z[k])[: int(np.prod(shape))].reshape(shape).astype(bool)
    nan = bits("A_nan", (N, 12)); valid = bits("valid", (N, 12)); interp = bits("interpolated", (N, 12))
    keep = bits("frame_keep", (N,))
    out, s = {}, 0
    for i, v in enumerate(z["video_id"]):
        e = s + int(lens[i])
        A = np.cumsum(D[s:e].astype(np.int32), axis=0).astype(np.float32) / 1000
        A[nan[s:e]] = np.nan
        out[str(v)] = dict(A=A, valid=valid[s:e], interpolated=interp[s:e],
                           removed_reason=z["removed_reason"][s:e], frame_keep=keep[s:e],
                           timestamps_sec=np.cumsum(z["ts_us_delta"][s:e]) / 1e6, frame_indices=z["frame_indices"][s:e],
                           fps=float(z["fps"][i]), origin_px=z["origin_px"][i], L_px=float(z["L_px"][i]),
                           joint_names=z["joint_names"], reason_codes=z["reason_codes"])
        s = e
    return out




def unpack_pose(path, output_dir="norm"):
    """압축 결과를 투구별 NPZ로 저장합니다."""
    pose = load_pose(path)
    os.makedirs(output_dir, exist_ok=True)
    for v, r in pose.items():
        np.savez_compressed(f"{output_dir}/{v}.npz", **r)
    print(len(pose), "개 영상 →", output_dir)




def dtw_aligned(pose, path_npz):
    """s5_dtw_path.npz + pose → DTW 결과
    반환: ids, A_warped (N, 기준길이, 12, 2) 기준 시간축 좌표,
          cut {video_id: (자른 구간 좌표, 시작 행, 끝 행)} 원래 시간축,
          info (기준 영상 id, 기준 시간축 이벤트 위치)"""
    z = np.load(path_npz)
    ids = [str(v) for v in z["video_id"]]; P = z["path"].astype(int)
    W = np.stack([pose[v]["A"][P[i]] for i, v in enumerate(ids)])
    cut = {v: (pose[v]["A"][P[i, 0]:P[i, -1] + 1], int(P[i, 0]), int(P[i, -1])) for i, v in enumerate(ids)}
    info = dict(ref_id=str(z["ref_id"]), ref_events=dict(zip([str(e) for e in z["event_names"]], z["ref_events"].tolist())))
    return ids, W, cut, info



def main():
    parser = argparse.ArgumentParser(description="전처리 결과 압축 저장·불러오기")
    commands = parser.add_subparsers(dest="action", required=True, title="실행 기능")
    pack = commands.add_parser("pack", help="norm/과 clean/을 NPZ 하나로 저장")
    pack.add_argument("source_dir", help="norm/과 clean/이 있는 폴더")
    pack.add_argument("output_npz", help="저장할 NPZ 경로")
    unpack = commands.add_parser("unpack", help="압축 결과를 투구별 NPZ로 풀어 저장")
    unpack.add_argument("path", help="압축된 포즈 NPZ 경로")
    unpack.add_argument("output_dir", nargs="?", default="norm", help="투구별 저장 폴더 (기본: norm)")
    args = parser.parse_args()
    if args.action == "pack":
        pack_pose(args.source_dir, args.output_npz)
    else:
        unpack_pose(args.path, args.output_dir)


if __name__ == "__main__":
    main()
