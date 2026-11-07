"""
데이터 계보 왕복 검증 (A6, acceptance test): 원본 keypoint → 정제(clean) → 정규화(pose) → 정렬(DBA) → feature 를
몇 개 투구에서 실제로 따라가 재구성 값이 저장 값과 같은지 확인한다. 거꾸로 정렬 지점 → 원래 frame 번호·시각도 확인한다.

표본: pose.npz 에 있는 투구 중 서로 다른 game 에서 n_games 개 game × 2 투구 (+ 각 분석 세트에서 최소 몇 개). seed 고정.
검사 항목 (check 열 이름)
  raw_hash            manifest_ids.csv 의 raw_sha256 == 지금 파일의 sha256
  clean_frames        원본을 같은 규칙으로 재표집한 frame_indices·timestamps == clean 저장값
  clean_xy_raw        재표집한 원본 좌표 == clean.xy_raw (NaN 위치 포함)
  pose_time           pose.timestamps_sec == clean.timestamps_sec, 단조 증가
  pose_A              ((clean.xy − origin_px) / L_px, y 반전 [, affine run 이면 경기 affine]) == pose.A  (float32 오차 1e-5 이내)
  events              s4_events 의 t_<ev> == timestamps[<ev>_idx], <ev>_frame == frame_indices[<ev>_idx]
  path_valid          path 길이 = template 길이, 0 ≤ path < T, 비감소, 전진 ≤ maxstep, 0-step 연속 없음, 양끝이 frame_keep 안
  aligned_features    features_aligned_dba.X == features_ts.X[path]
  time_map            features_aligned_dba.time_at_template == pose.timestamps_sec[path]
  reverse_to_raw      정렬 지점 k → pose 행 path[k] → frame_indices → 원본 npz 의 같은 frame, 같은 timestamp
  features_recompute  compute_ts_features(pose.A, timestamps, min_width, orient_center) == features_ts.X
출력: data/runs/<name>/lineage_check/acceptance_log.csv, acceptance_summary.txt
사용법: python verify_lineage.py <config.yaml> [n_games]
"""
import sys, hashlib, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from config import load_config, resolve
from io_adapters import load_manifest, read_clip
from s2_clean import resample
import s8_features as s8
import ts_common as tc


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def nan_equal(a, b, tol=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return False, np.inf
    d = np.abs(a - b)[~np.isnan(a)]
    m = float(d.max()) if d.size else 0.0
    return m <= tol, m


def main(cfg, n_games=15):
    P = tc.run_paths(cfg); out = P["base"] / "lineage_check"; out.mkdir(exist_ok=True)
    man = load_manifest(cfg).set_index("video_id")
    raw_m = pd.read_csv(resolve(cfg["dataset"]["manifest"])).set_index("video_id")
    pose = tc.load_pose(P["pose"])
    ev = pd.read_csv(P["s4_events"]).set_index("video_id")
    with np.load(P["align_dir"] / "dba_path.npz") as z:
        paths = tc.unpack_concat({k: z[k] for k in z.files}, "path")
    with np.load(P["align_dir"] / "templates.npz") as z:
        tlen = {str(p): len(z[f"template_{i}"]) for i, p in enumerate(z["pitchers"])}
    Xts, names, _ = tc.load_features_ts(P["feat_dir"] / "features_ts.npz")
    with np.load(P["feat_dir"] / "features_aligned_dba.npz") as z:
        Xal = tc.unpack_concat({k: z[k] for k in ("video_id", "length", "X")}, "X")
        tmap = tc.unpack_concat({"video_id": z["video_id"], "length": z["length"], "X": z["time_at_template"]}, "X")
    maxstep = cfg["stage5"]["maxstep"]

    rng = np.random.default_rng(7)
    e = ev.loc[[v for v in pose if v in paths]]
    games = rng.choice(e.game_id.unique(), min(n_games, e.game_id.nunique()), replace=False)
    pick = []
    for g in games:
        vs = e[e.game_id == g].index.tolist()
        pick += list(rng.choice(vs, min(2, len(vs)), replace=False))
    for s, g in e.groupby("analysis_set"):                      # 세트마다 최소 2개
        have = sum(v in g.index for v in pick)
        if have < 2:
            pick += list(rng.choice(g.index, min(2 - have, len(g)), replace=False))
    rows = []
    for v in pick:
        rec = lambda check, ok, detail="": rows.append(dict(video_id=v, game_id=ev.loc[v, "game_id"],
                                                             analysis_set=ev.loc[v, "analysis_set"], check=check, ok=bool(ok), detail=detail))
        mrow = man.loc[v].to_dict() | {"video_id": v}
        f = resolve(cfg["dataset"]["raw_dir"]) / str(mrow["file"])
        h = raw_m.loc[v, "raw_sha256"] if "raw_sha256" in raw_m.columns else ""
        rec("raw_hash", isinstance(h, str) and h == sha256(f), "manifest 에 hash 없음" if not isinstance(h, str) or not h else "")
        c = np.load(P["clean_dir"] / f"{v}.npz")
        clip = read_clip(cfg, mrow)
        kp, sc, t, fi, box, cut, method = resample(clip, cfg["stage2"]["target_fps"], cfg["stage2"]["integer_ratio_tol"])
        ok_f = np.array_equal(fi, c["frame_indices"]) and np.allclose(t, c["timestamps_sec"], atol=1e-9)
        rec("clean_frames", ok_f, f"method={method}")
        ok, m = nan_equal(kp, c["xy_raw"], 1e-3)
        rec("clean_xy_raw", ok, f"max|Δ|={m:.2e}px")
        r = pose[v]; ts = r["timestamps_sec"]
        rec("pose_time", np.array_equal(ts, c["timestamps_sec"]) and bool(np.all(np.diff(ts) > 0)))
        A = tc.normalize_px(c["xy"], r)            # (xy − origin) / L, y 반전, 좌투수 x 반전, (affine run) 경기 변환
        ok, m = nan_equal(A, r["A"], 1e-5)
        rec("pose_A", ok, f"max|Δ|={m:.2e} torso" + (" (affine 적용)" if r["affine_applied"] else ""))
        bad = []
        for k in tc.EVENTS:
            i = ev.loc[v, f"{k}_idx"]
            if np.isfinite(i):
                i = int(i)
                if abs(ts[i] - ev.loc[v, f"t_{k}"]) > 1e-3 or r["frame_indices"][i] != ev.loc[v, f"{k}_frame"]:
                    bad.append(k)
        rec("events", not bad, ",".join(bad))
        p = paths[v].astype(int); st = np.diff(p); keep = r["frame_keep"]
        zz = np.flatnonzero(st == 0)
        okp = (len(p) == tlen[str(ev.loc[v, "pitcher_id"])] and p.min() >= 0 and p.max() < len(ts) and (st >= 0).all()
               and st.max() <= maxstep and not np.any(np.diff(zz) == 1) and keep[p[0]] and keep[p[-1]])
        rec("path_valid", okp, f"len={len(p)}, zero_steps={len(zz)}, max_step={st.max()}")
        ok, m = nan_equal(Xal[v], Xts[v][p]); rec("aligned_features", ok, f"max|Δ|={m:.2e}")
        ok, m = nan_equal(tmap[v], ts[p]); rec("time_map", ok, f"max|Δ|={m:.2e}s")
        with np.load(f, allow_pickle=False) as z:
            rfi, rts = z["frame_indices"], z["timestamps_sec"]
        pos = {int(x): i for i, x in enumerate(rfi)}
        fk = r["frame_indices"][p]
        okr = all(int(x) in pos for x in fk) and np.allclose(rts[[pos[int(x)] for x in fk]], ts[p], atol=1e-6) if method != "interpolate" else True
        rec("reverse_to_raw", okr, "interpolate 재표집 클립은 frame 대응이 근사 (가장 가까운 원본 frame)" if method == "interpolate" else "")
        X = s8.compute_ts_features(r["A"], ts, cfg["stage8"]["min_width"], cfg["stage8"].get("orient_center_deg"))
        ok, m = nan_equal(X, Xts[v], 1e-4); rec("features_recompute", ok, f"max|Δ|={m:.2e}")
    df = pd.DataFrame(rows); df.to_csv(out / "acceptance_log.csv", index=False)
    summ = df.groupby("check").ok.agg(["sum", "count"])
    lines = [f"계보 왕복 검증: 투구 {len(pick)}개, game {df.game_id.nunique()}개, 세트 {df.analysis_set.nunique()}개 (seed 7)",
             summ.rename(columns={"sum": "pass", "count": "n"}).to_string(),
             "실패 행:" if (~df.ok).any() else "실패 없음"]
    if (~df.ok).any():
        lines.append(df[~df.ok].to_string(index=False))
    (out / "acceptance_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(load_config(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 15)
