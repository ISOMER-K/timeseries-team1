"""
단계 3: 좌표 정규화 (단계 4 이벤트를 쓰므로 단계 4 뒤에 실행)

  원점 = PKH 프레임의 골반 중심 (없으면 ±origin_search_frames 안 가장 가까운 유효 프레임). 투구마다 한 점
  크기 L = 준비 자세(onset 직전 stance_sec) torso 길이 중앙값 → 없으면 같은 (투수, 경기) 중앙값 → 없으면 PKH ±0.1초
  A_uncal = (xy − 원점) / L, y 반전(위쪽 +). 좌투수이고 mirror_lefty=True 이면 x 도 반전(우투수와 같은 방향)
  style: onset→PKH 가 style_split_sec 보다 짧으면 quick, 길면 slow (와인드업/세트 근사, 미검증)

카메라 보정 (stage3.affine_method, 이 프로젝트 = S. docs/decisions/D01)
  S / SH / M / MH: 경기 단위 affine 을 맞춰 A = A_uncal 에 적용한 좌표. A_uncal 도 같이 저장한다.
       - 경기 평균 자세: 기준 시점(S·SH = 준비 자세 12관절, M·MH = 준비 자세 + PKH + BR*)의 자세를
         quick/slow 무리별로 평균 낸 뒤 같은 비중으로 합침 (무리마다 affine_min_style 개 미만이면 전체 평균)
       - template = analysis_set 별 경기 평균들의 평균. 경기 평균 → template 최소제곱 affine (SH·MH 는 x 만 변환)
       - 특이값이 affine_scale_range 밖이거나 비등방성 > affine_max_aniso 이면 그 경기는 보정 안 함 (affine_applied=False)
       - 준비 자세 투구가 affine_min_stance 개 미만인 경기도 보정 안 함
       - affine_validate=True 이면 예전과 같은 split-half 검증표를 만든다 (s3_validation.csv, s3_method_score.json)
       주의: 경기 안 모든 투구(평가 경기 포함)로 맞추므로 RQ3 기준 fit_scope = per-game (transductive).
             M·MH 는 BR* 시점을 쓰므로 BR* 이전 cutoff 입력에 미래 정보가 섞인다.
             split-half 검증에서 S 는 보정에 안 쓴 시점의 경기 간 차이를 +45% 키웠다 (기준 미달) → "camera 차이를 제거했다"고 해석하지 말 것.
  none: 보정하지 않는다. A = A_uncal (민감도 비교용 run 을 만들 때).

입력: clean/*.npz, s4_events.csv (step3_target)
출력: pose.npz (ts_common.save_pose 형식, kp_conf 포함 / affine run 은 A_uncal, affine, affine_applied 추가),
      s3_summary.csv, (affine run) s3_game_calibration.csv, s3_validation.csv, s3_method_score.json
사용법: python s3_normalize.py <config.yaml>
"""
import sys, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from config import load_config, frames
import ts_common as tc

METHOD_KEYS = {"S": ["stance"], "SH": ["stance"], "M": ["stance", "pkh", "br"], "MH": ["stance", "pkh", "br"]}
HORIZ = {"S": False, "SH": True, "M": False, "MH": True}


def nearest_valid(arr, i, k=2):
    for d in range(k + 1):
        for j in (i - d, i + d):
            if 0 <= j < len(arr) and not np.isnan(arr[j]).any():
                return arr[j], d
    return None, None


# ---------------------------------------------------------------- 경기 단위 affine
class Affine:
    def __init__(self, R, AU, ev, p, stance_sec):
        self.p = p; self.R = R
        self.gk = p["affine_group"]
        e = ev.set_index("video_id")
        self.poses = {}
        for _, r in R.iterrows():
            a, x = AU[r.video_id], e.loc[r.video_id]
            at = lambda i: None if not np.isfinite(i) or np.isnan(a[int(i)]).any() else a[int(i)]
            st = None
            if bool(x.stance_ok) and np.isfinite(x.onset_idx):
                o = int(x.onset_idx); w = a[max(0, o - frames(stance_sec, r.fps)):o + 1]
                m = np.nanmedian(w, axis=0); st = None if np.isnan(m).any() else m
            mid = int(round((x.pkh_idx + x.br_idx) / 2)) if np.isfinite(x.br_idx) else np.nan
            self.poses[r.video_id] = dict(stance=st, pkh=at(x.pkh_idx), br=at(x.br_idx), fs=at(x.fs_idx), mid=at(mid))
        self.stance_ok = R.video_id.map(lambda v: self.poses[v]["stance"] is not None)

    def game_mean(self, vids, styles, keys):
        out = []
        for k in keys:
            per = {}
            for st in ("quick", "slow"):
                ps = [self.poses[v][k] for v, s in zip(vids, styles) if s == st and self.poses[v][k] is not None]
                if len(ps) >= self.p["affine_min_style"]:
                    per[st] = np.mean(ps, axis=0)
            if not per:
                ps = [self.poses[v][k] for v in vids if self.poses[v][k] is not None]
                if not ps:
                    return None
                per["all"] = np.mean(ps, axis=0)
            out.append(np.mean(list(per.values()), axis=0))
        return np.concatenate(out)

    def fit(self, src, dst, horizontal):
        X = np.c_[src, np.ones(len(src))]
        if horizontal:                                   # x' = a·x + b·y + c, y' = y
            cx, *_ = np.linalg.lstsq(X, dst[:, 0], rcond=None)
            M = np.array([[cx[0], 0.0], [cx[1], 1.0], [cx[2], 0.0]])
        else:
            M, *_ = np.linalg.lstsq(X, dst, rcond=None)
        s = np.linalg.svd(M[:2], compute_uv=False)
        lo, hi = self.p["affine_scale_range"]
        ok = lo <= s.min() and s.max() <= hi and s.max() / s.min() <= self.p["affine_max_aniso"]
        return M, bool(ok), s

    def calibrate(self, rows, method):
        """rows: R 의 부분집합 → {group key: (M, ok, singular values, n_stance)}"""
        keys = METHOD_KEYS[method]; gm = {}
        ok_st = self.stance_ok.loc[rows.index]
        for g, d in rows.groupby(self.gk):
            if ok_st.loc[d.index].sum() < self.p["affine_min_stance"]:
                continue
            m = self.game_mean(d.video_id.tolist(), d["style"].tolist(), keys)
            if m is not None:
                gm[g] = (m, int(ok_st.loc[d.index].sum()))
        tset = self.gk[0]
        tmpl = {}
        # FMPT 11/26: affine_template_games_file 이 있으면 template(경기 평균들의 평균)을 그 경기(train)들로만 만든다.
        #   각 경기의 변환은 그대로 그 경기 투구로 맞춘다 (per-game, label 없음). 기본값 없음 = 원래 동작 (전체 경기 template).
        tf = self.p.get("affine_template_games_file")
        tg = None
        if tf:
            from config import resolve
            t = pd.read_csv(resolve(tf)); tg = set(t[[c for c in ("game_pk", "game_id") if c in t][0]].astype(str))
        for g, (m, _) in gm.items():
            if tg is not None and str(g[1]) not in tg:
                continue
            tmpl.setdefault(g[0], []).append(m)
        tmpl = {k: np.mean(v, axis=0) for k, v in tmpl.items()}
        return {g: (*self.fit(m, tmpl[g[0]], HORIZ[method]), n) for g, (m, n) in gm.items()}

    # ---- split-half 검증 (예전 파이프라인과 같은 절차, game = game_id)
    def validate(self, seed):
        rng = np.random.default_rng(seed); R = self.R
        half = R.groupby(self.gk[1]).video_id.transform(lambda s: rng.permutation(len(s)) % 2)
        fitR, evalR = R[half == 0], R[half == 1]
        rows = []
        for method in ["none", "S", "M", "SH", "MH"]:
            calib = {} if method == "none" else self.calibrate(fitR, method)
            Mfor = lambda g, c=calib: (c[g][0] if g in c and c[g][1] else None)
            for key in ["stance", "pkh", "fs", "mid", "br"]:
                rows += [dict(method=method, **x) for x in self._spread(evalR, Mfor, key)]
            rows += [dict(method=method, **x) for x in self._pelvis_dx(evalR, Mfor)]
        V = pd.DataFrame(rows)
        base = V[V.method == "none"].set_index([self.gk[0], "key"])
        score = {}
        for m in ["S", "M", "SH", "MH"]:
            v = V[V.method == m].set_index([self.gk[0], "key"])
            red = 1 - v.between / base.between
            wchg = v.within / base.within - 1
            held = red.loc[(slice(None), ["fs", "mid", "pelvis_dx_PKH_BR"]), ].mean()
            score[m] = dict(heldout_between_reduction=float(held), all_keys_reduction=float(red.mean()),
                            worst_key_reduction=float(red.min()), max_within_change=float(np.nanmax(np.abs(wchg.values))))
            score[m]["passes"] = bool(score[m]["all_keys_reduction"] > 0.05 and score[m]["worst_key_reduction"] >= -0.15
                                      and score[m]["max_within_change"] <= 0.10)
        return V, score

    def _spread(self, rows, Mfor, key):
        out = []
        for sset, gs in rows.groupby(self.gk[0]):
            gmeans, within, floor = [], [], []
            for gid, g in gs.groupby(self.gk[1]):
                ps = [self.poses[v][key] for v in g.video_id if self.poses[v][key] is not None]
                if len(ps) < 3:
                    continue
                ps = np.array(ps); M = Mfor((sset, gid))
                if M is not None:
                    ps = tc.apply_affine(M, ps)
                mu = ps.mean(axis=0); gmeans.append(mu)
                within.append(np.linalg.norm(ps - mu, axis=2).mean()); floor.append(within[-1] / np.sqrt(len(ps)))
            if len(gmeans) < 5:
                continue
            gmeans = np.array(gmeans)
            out.append({self.gk[0]: sset, "key": key, "between": np.linalg.norm(gmeans - gmeans.mean(axis=0), axis=2).mean(),
                        "within": np.mean(within), "noise_floor": np.mean(floor), "n_games": len(gmeans)})
        return out

    def _pelvis_dx(self, rows, Mfor):
        out = []
        for sset, gs in rows.groupby(self.gk[0]):
            med = []
            for gid, g in gs.groupby(self.gk[1]):
                M = Mfor((sset, gid)); vals = []
                for v in g.video_id:
                    a, b = self.poses[v]["pkh"], self.poses[v]["br"]
                    if a is None or b is None:
                        continue
                    if M is not None:
                        a, b = tc.apply_affine(M, a), tc.apply_affine(M, b)
                    vals.append(b[tc.HIPS, 0].mean() - a[tc.HIPS, 0].mean())
                if len(vals) >= 3:
                    med.append(np.median(vals))
            if len(med) >= 5:
                out.append({self.gk[0]: sset, "key": "pelvis_dx_PKH_BR", "between": np.std(med), "within": np.nan,
                            "noise_floor": np.nan, "n_games": len(med)})
        return out


def run(cfg):
    P = tc.run_paths(cfg); p = cfg["stage3"]; st = cfg["stage4"]["stance_sec"]
    method = tc.affine_method(cfg)
    if method not in ("none", *METHOD_KEYS):
        raise ValueError(f"stage3.affine_method = {method!r} (none/S/SH/M/MH)")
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
    # FMPT 11/26 B7: L_fallback = pkh_self 이면 준비 자세 없는 투구도 같은 경기 다른 투구를 쓰지 않고 자기 PKH torso 사용
    #   (Notion 설계 §3 "투구별 고정 torso scale"). 기본값 game_median = 원래 동작.
    if p.get("L_fallback", "game_median") == "pkh_self":
        R["L"] = R.L_stance.fillna(R.L_pkh)
        R["L_source"] = np.where(R.L_stance.notna(), "stance", "pkh_self")
    else:
        R["L"] = R.L_stance.fillna(gL).fillna(R.L_pkh)
        R["L_source"] = np.where(R.L_stance.notna(), "stance", np.where(gL.notna(), "game_median", "pkh_self"))
    R["L_dev_flag"] = (R.L / gL - 1).abs() > p["L_dev"]
    R["mirrored"] = p["mirror_lefty"] & R.throws.eq("L")

    AU = {}
    for _, r in R.iterrows():
        a = (raw[r.video_id]["xy"].astype(float) - np.array([r.origin_x, r.origin_y])) / r.L
        a[..., 1] *= -1
        if r.mirrored:
            a[..., 0] *= -1
        AU[r.video_id] = a

    calib, msg_aff = {}, []
    if method != "none":
        AF = Affine(R, AU, ev, p, st)
        calib = AF.calibrate(R, method)
        gc = [dict(zip(AF.gk, g), method=method, n_stance=n, applied=ok, scale_min=s.min(), scale_max=s.max(),
                   anisotropy=s.max() / s.min(), det=float(np.linalg.det(M[:2])), M=json.dumps(np.round(M, 6).tolist()))
              for g, (M, ok, s, n) in calib.items()]
        GC = pd.DataFrame(gc)
        GC.to_csv(P["base"] / "s3_game_calibration.csv", index=False)
        msg_aff.append(f"affine {method}: 보정 적용 group {int(GC.applied.sum())}/{len(GC)} "
                       f"(scale {GC.scale_min.min():.3f}~{GC.scale_max.max():.3f}, 비등방성 최대 {GC.anisotropy.max():.3f}, "
                       f"det 범위 {GC.det.min():.3f}~{GC.det.max():.3f})")
        if p.get("affine_validate", True):
            V, score = AF.validate(p.get("affine_seed", 0))
            V.to_csv(P["base"] / "s3_validation.csv", index=False)
            json.dump(dict(applied_method=method, score=score,
                           criteria="all_keys_reduction > 0.05 and worst_key_reduction >= -0.15 and max_within_change <= 0.10"),
                      open(P["base"] / "s3_method_score.json", "w"), ensure_ascii=False, indent=1)
            msg_aff.append("split-half 점수 (between 감소율, +면 줄어듦): " + " | ".join(
                f"{m} 보정에 안 쓴 시점 {s['heldout_between_reduction']:+.3f} 전체 {s['all_keys_reduction']:+.3f} "
                f"최악 {s['worst_key_reduction']:+.3f} within {s['max_within_change']:.3f} {'통과' if s['passes'] else '미달'}"
                for m, s in score.items()))

    recs_out, applied_l = {}, []
    for _, r in R.iterrows():
        c = raw[r.video_id]; au = AU[r.video_id]
        g = tuple(r[k] for k in p["affine_group"]) if method != "none" else None
        cg = calib.get(g)
        applied = bool(cg is not None and cg[1])
        M = cg[0] if applied else tc.IDENTITY_AFFINE
        a = tc.apply_affine(M, au) if applied else au
        d = dict(A=a.astype(np.float32), valid=~np.isnan(a[..., 0]), interpolated=c["interpolated"],
                 removed_reason=c["removed_reason"], frame_keep=c["frame_keep"],
                 timestamps_sec=c["timestamps_sec"], frame_indices=c["frame_indices"],
                 kp_conf=c["sc"].astype(np.float16), fps=r.fps,
                 origin_px=np.array([r.origin_x, r.origin_y]), L_px=r.L, mirrored=bool(r.mirrored))
        if method != "none":
            d.update(A_uncal=au.astype(np.float32), affine=np.asarray(M, np.float64), affine_applied=applied)
        recs_out[r.video_id] = d
        applied_l.append(applied)
    ids = list(R.video_id)
    tc.save_pose(P["pose"], recs_out, ids, method)
    R["affine_method"] = method
    R["affine_applied"] = applied_l
    cols = ["video_id", "pitcher_id", "throws", "game_id", "analysis_set", "origin_x", "origin_y", "origin_offset_frames",
            "L", "L_source", "L_dev_flag", "style", "mirrored", "affine_method", "affine_applied"]
    R[cols].rename(columns={"L": "L_px"}).to_csv(P["s3_summary"], index=False)
    msg = [f"대상 {n_all} | 정규화 {len(R)} | PKH 골반 없음 제외 {n_all - len(R)}",
           f"L 출처: {R.L_source.value_counts().to_dict()} | L 이상 플래그: {int(R.L_dev_flag.sum())}",
           f"style: {R['style'].value_counts().to_dict()} | 좌우 반전(좌투수): {int(R.mirrored.sum())}",
           f"affine_method = {method} | 보정 적용 투구 {int(R.affine_applied.sum())}/{len(R)}"] + msg_aff
    print("\n".join(msg)); tc.write_log(P["base"] / "s3_log.txt", msg)


if __name__ == "__main__":
    run(load_config(sys.argv[1]))
