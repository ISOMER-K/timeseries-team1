"""
공유용 압축 파일 만들기 / 읽기 (전처리 완료 데이터 = pose.npz)

pose.npz 는 float32 라 크다 (Gerrit Cole 108MB). 공유할 때는 아래처럼 줄인다.
  - 좌표 A: 0.001 torso 단위 정수 + 시간 차분 + 바이트 분리 → 최대 오차 0.0005 torso (분석에 영향 없는 수준)
  - kp_conf: 0.02 단위 uint8 (NaN = 255, 최대 오차 0.01). ViTPose score 는 1 을 넘기도 해서(최대 1.27) 상한을 두지 않음
  - valid / interpolated / frame_keep: 비트 압축, timestamps: µs 정수 차분
  - removed_reason, frame_indices, fps, origin_px, L_px, mirrored, affine, affine_applied: 그대로
  - (affine run) A_uncal 은 넣지 않는다: A 에 affine 역변환을 적용하면 다시 얻는다

사용법
  만들기: python export_compact.py <config.yaml>              → <run 폴더>/pose_compact.npz
  읽기  : from export_compact import load_pose_compact
          pose = load_pose_compact("pose_compact.npz")       # ts_common.load_pose 와 같은 dict 구조
"""
import sys
import numpy as np
from config import load_config
import ts_common as tc


def pack(pose, path):
    ids = list(pose)
    lens = [len(pose[v]["A"]) for v in ids]
    D, nan_l, conf_l, tsd = [], [], [], []
    for v in ids:
        a = pose[v]["A"].astype(np.float64)
        q = np.round(a * 1000); nan = np.isnan(a); q[nan] = 0
        d = q.copy(); d[1:] -= q[:-1]
        D.append(d.astype(np.int16)); nan_l.append(nan[..., 0])
        c = pose[v]["kp_conf"].astype(np.float64)
        conf_l.append(np.where(np.isnan(c), 255, np.clip(np.round(c * 50), 0, 254)).astype(np.uint8))   # 0.02 단위, 최대 5.08 (ViTPose score 는 1 을 넘기도 함)
        tu = np.round(pose[v]["timestamps_sec"] * 1e6).astype(np.int64); tsd.append(np.r_[tu[0], np.diff(tu)])
    Dm = np.concatenate(D).transpose(1, 2, 0).copy()                 # (12, 2, N): 관절별로 모아야 압축이 잘 됨
    u = np.frombuffer(Dm.tobytes(), np.uint8)
    cat = lambda k: np.concatenate([pose[v][k] for v in ids])
    np.savez_compressed(path, video_id=np.array(ids), length=np.array(lens), joint_names=np.array(tc.ROLE_JOINTS),
                        A_hi=u[1::2].copy(), A_lo=u[0::2].copy(), A_nan=np.packbits(np.concatenate(nan_l)),
                        kp_conf_u8=np.concatenate(conf_l), valid=np.packbits(cat("valid")),
                        interpolated=np.packbits(cat("interpolated")), frame_keep=np.packbits(cat("frame_keep")),
                        removed_reason=cat("removed_reason").astype(np.int8), ts_us_delta=np.concatenate(tsd),
                        frame_indices=cat("frame_indices").astype(np.int64),
                        fps=np.array([pose[v]["fps"] for v in ids]), origin_px=np.array([pose[v]["origin_px"] for v in ids]),
                        L_px=np.array([pose[v]["L_px"] for v in ids]), mirrored=np.array([pose[v]["mirrored"] for v in ids]),
                        affine=np.array([pose[v]["affine"] for v in ids]), affine_applied=np.array([pose[v]["affine_applied"] for v in ids]))


def load_pose_compact(path):
    """pose_compact.npz → ts_common.load_pose 와 같은 형식의 dict"""
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    lens = z["length"]; N = int(lens.sum())
    raw = np.empty(z["A_hi"].size * 2, np.uint8); raw[1::2] = z["A_hi"]; raw[0::2] = z["A_lo"]
    D = np.frombuffer(raw.tobytes(), np.int16).reshape(12, 2, N).transpose(2, 0, 1)
    bits = lambda k, shape: np.unpackbits(z[k])[: int(np.prod(shape))].reshape(shape).astype(bool)
    nan = bits("A_nan", (N, 12)); valid = bits("valid", (N, 12)); interp = bits("interpolated", (N, 12)); keep = bits("frame_keep", (N,))
    conf = np.where(z["kp_conf_u8"] == 255, np.nan, z["kp_conf_u8"] / 50).astype(np.float16)
    out, s = {}, 0
    for i, v in enumerate(z["video_id"]):
        e = s + int(lens[i])
        A = np.cumsum(D[s:e].astype(np.int32), axis=0).astype(np.float32) / 1000
        A[nan[s:e]] = np.nan
        out[str(v)] = dict(A=A, valid=valid[s:e], interpolated=interp[s:e], removed_reason=z["removed_reason"][s:e],
                           frame_keep=keep[s:e], timestamps_sec=np.cumsum(z["ts_us_delta"][s:e]) / 1e6,
                           frame_indices=z["frame_indices"][s:e], kp_conf=conf[s:e], fps=float(z["fps"][i]),
                           origin_px=z["origin_px"][i], L_px=float(z["L_px"][i]), mirrored=bool(z["mirrored"][i]),
                           affine=z["affine"][i] if "affine" in z else tc.IDENTITY_AFFINE.copy(),
                           affine_applied=bool(z["affine_applied"][i]) if "affine_applied" in z else False)
        s = e
    return out


if __name__ == "__main__":
    cfg = load_config(sys.argv[1]); P = tc.run_paths(cfg)
    pose = tc.load_pose(P["pose"])
    out = P["base"] / "pose_compact.npz"
    pack(pose, out)
    back = load_pose_compact(out)
    errA = max(float(np.nanmax(np.abs(back[v]["A"] - pose[v]["A"]))) if np.isfinite(pose[v]["A"]).any() else 0 for v in pose)
    errC = max(float(np.nanmax(np.abs(back[v]["kp_conf"].astype(float) - pose[v]["kp_conf"].astype(float)))) for v in pose)
    same = all(np.array_equal(np.isnan(back[v]["A"]), np.isnan(pose[v]["A"])) and np.array_equal(back[v]["frame_keep"], pose[v]["frame_keep"])
               and np.array_equal(back[v]["frame_indices"], pose[v]["frame_indices"]) for v in pose)
    print(f"{out.name}: {out.stat().st_size / 1e6:.1f} MB | 클립 {len(back)} | 좌표 최대 오차 {errA:.5f} torso | "
          f"confidence 최대 오차 {errC:.4f} | 결측·keep·프레임 번호 일치 {same}")
