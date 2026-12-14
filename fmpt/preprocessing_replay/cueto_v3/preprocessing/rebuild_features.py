"""
공유용 압축본에서 시계열 feature 파일 다시 만들기

큰 feature 배열(features_ts.npz 370MB, features_aligned_dba.npz 95MB, features_release_window.npz 66MB, RQ3 Q.npz)은
전달 용량 제한 때문에 보내지 않고, 이 스크립트로 1~2분 안에 다시 만든다.

필요한 파일 (전달 zip 의 data/runs/gerrit_cole_v2_affine/ 구조 그대로)
  pose_compact.npz                         정규화 좌표 압축본 (export_compact.py, 좌표 오차 ≤ 0.0005 torso)
  s4_events.csv, s3_summary.csv
  alignment_dba/dba_path.npz, templates.npz, dba_summary.csv
  quality/noise_floor_by_pitch.csv
  s5_ref_align/ (RQ3 training_only template 을 만들 때만)
출력: data/runs/gerrit_cole_v2_affine/features_rebuilt/
  features_ts.npz, features_aligned_dba.npz, features_release_window.npz, features_scalar.csv, feature_dictionary.csv,
  rq3_inputs/all_data/cutoff_<ev>/{S,U,T,P_prefix_dtw}.csv + Q.npz
  (features_ts_nosmooth.npz 는 평활화 전 좌표가 압축본에 없어 만들지 않는다)
압축 좌표에서 계산하므로 원본(pose.npz) 기반 값과 아주 조금 다르다 (마지막 줄의 비교 결과 참고).
사용법: python rebuild_features.py config_gerrit_cole.yaml [--no-rq3]
"""
import sys, argparse
import numpy as np, pandas as pd
from config import load_config
import ts_common as tc
from export_compact import load_pose_compact
import s8_features as s8
import rq3_inputs as rq3


def main(cfg, do_rq3=True):
    P = tc.run_paths(cfg)
    out = P["base"] / "features_rebuilt"
    pose = load_pose_compact(P["base"] / "pose_compact.npz")
    print(f"pose_compact: {len(pose)} 투구")
    s8.run(cfg, pose=pose, feat_dir=out, with_nosmooth=False)
    if do_rq3:
        rq3.run(cfg, pose=pose, feat_dir=out)
    ref = P["feat_dir"] / "features_ts.npz"                    # 원본 결과가 있으면 비교 (만든 쪽 환경에서 검증용)
    if ref.exists():
        Xo, names, _ = tc.load_features_ts(ref); Xn, _, _ = tc.load_features_ts(out / "features_ts.npz")
        diffs = {}
        for j, f in enumerate(names):
            d = [np.nanmax(np.abs(Xo[v][:, j].astype(float) - Xn[v][:, j].astype(float))) for v in list(Xo)[:1000]
                 if np.isfinite(Xo[v][:, j]).any()]
            diffs[f] = float(np.nanmedian(d))
        s = pd.Series(diffs).sort_values(ascending=False)
        print("원본 대비 투구별 최대 |차이| 의 중앙값 (상위 6개 feature):\n" + s.head(6).round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--no-rq3", action="store_true")
    a = ap.parse_args()
    main(load_config(a.config), not a.no_rq3)
