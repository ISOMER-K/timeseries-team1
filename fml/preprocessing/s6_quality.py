"""
단계 6: keypoint confidence 요약과 측정 잡음(noise floor) 추정

목적: 동작 후반의 투구 간 분산이 실제 동작 차이인지 pose estimation 오차인지 구분할 기준을 만든다.
  - confidence 는 단계 2 에서 role 관절 순서로 함께 저장되어 pose.npz 의 kp_conf 에 들어 있다.
  - noise floor: 준비 자세(onset 직전 stance_sec) 구간은 투수가 거의 정지해 있으므로, 이 구간 좌표의
    흔들림(축별 1차 추세 제거 후 잔차 RMS, torso 단위)을 측정 잡음 추정치로 쓴다.
      jitter_smooth: 정제·평활화 좌표(A) 기준 / jitter_raw: 재표집만 한 원본 좌표(clean 의 xy_raw / L_px), score ≥ conf_thr
    정지 구간에도 미세한 실제 움직임이 섞이므로 "보수적(큰 쪽) 추정치"다.

입력: pose.npz, s4_events.csv, clean/*.npz (xy_raw)
출력: quality/noise_floor_by_pitch.csv, noise_floor_summary.csv, conf_by_phase.csv
사용법: python s6_quality.py <config.yaml>
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from config import load_config, frames
from skeletons import ROLE_JOINTS
import ts_common as tc

_CFG = {}


def _init(cfg):
    _CFG["cfg"] = cfg


def detrended_rms(Pm):
    ok = ~np.isnan(Pm).any(axis=1)
    if ok.sum() < 4:
        return np.nan
    t = np.arange(len(Pm))[ok]
    res = [Pm[ok, d] - np.polyval(np.polyfit(t, Pm[ok, d], 1), t) for d in range(2)]
    return float(np.sqrt(np.mean(np.square(res))))


def one(args):
    vid, r, ev = args
    cfg = _CFG["cfg"]; P = tc.run_paths(cfg)
    conf = r["kp_conf"].astype(np.float64)
    n_st = frames(cfg["stage6"]["stance_sec"], r["fps"])
    out = dict(video_id=vid, n_stance=0)
    onset = ev["onset_idx"]
    if bool(ev["stance_ok"]) and np.isfinite(onset) and onset >= n_st:
        c = np.load(P["clean_dir"] / f"{vid}.npz")
        raw = c["xy_raw"].astype(np.float64) / r["L_px"]
        raw[c["sc"] < cfg["stage2"]["conf_thr"]] = np.nan
        w = slice(int(onset) - n_st, int(onset))
        out["n_stance"] = n_st
        for j, name in enumerate(ROLE_JOINTS):
            out[f"jitter_smooth_{name}"] = detrended_rms(r["A"][w, j].astype(np.float64))
            out[f"jitter_raw_{name}"] = detrended_rms(raw[w, j])
    lab = tc.phase_labels(len(conf), ev["onset_idx"], ev["pkh_idx"], ev["fs_idx"], ev["br_idx"], bool(ev["ok_fs"]))
    ph = {int(code): (np.nansum(conf[lab == code], 0), (~np.isnan(conf[lab == code])).sum(0)) for code in np.unique(lab)}
    return out, ph


def run(cfg):
    P = tc.run_paths(cfg); Q = P["quality_dir"]
    pose = tc.load_pose(P["pose"])
    ev = pd.read_csv(P["s4_events"]).set_index("video_id")
    ids = list(pose)
    res = tc.pmap(one, [(v, pose[v], ev.loc[v]) for v in ids], chunksize=40, initializer=_init, initargs=(cfg,))
    nf = pd.DataFrame([r[0] for r in res])
    nf.round(5).to_csv(Q / "noise_floor_by_pitch.csv", index=False)
    rows = []
    for name in ROLE_JOINTS:
        for kind in ("smooth", "raw"):
            col = f"jitter_{kind}_{name}"
            x = nf[col].dropna() if col in nf else pd.Series(dtype=float)
            rows.append(dict(joint=name, kind=kind, n=len(x), median=x.median(), p25=x.quantile(.25), p75=x.quantile(.75)))
    summ = pd.DataFrame(rows); summ.round(5).to_csv(Q / "noise_floor_summary.csv", index=False)
    tot = {}
    for _, ph in res:
        for code, (s, n) in ph.items():
            a = tot.setdefault(code, [np.zeros(12), np.zeros(12)]); a[0] += s; a[1] += n
    cp = pd.DataFrame({tc.PHASE_CODES[c]: s / np.where(n > 0, n, np.nan) for c, (s, n) in sorted(tot.items())}, index=ROLE_JOINTS)
    cp.index.name = "joint"; cp.round(4).to_csv(Q / "conf_by_phase.csv")
    msg = [f"투구 {len(ids)} | stance 구간 있는 투구 {int((nf.n_stance > 0).sum())}",
           "[관절별 jitter 중앙값 (torso 단위)]",
           summ.pivot(index="joint", columns="kind", values="median").loc[ROLE_JOINTS].round(4).to_string(),
           "[phase 별 평균 confidence]", cp.round(3).to_string()]
    print("\n".join(msg)); tc.write_log(Q / "s6_log.txt", msg)


if __name__ == "__main__":
    run(load_config(sys.argv[1]))
