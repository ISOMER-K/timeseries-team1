"""[v10 복사본 2026-11-30] v9 + FMPT_SPLIT (출처 hash 용 split 파일).
[v9 복사본 2026-11-27] fmpt_contract_extras.py 와 같은 로직. 다른 점: 환경변수 FMPT_CMAP · FMPT_MANIFEST · FMPT_PICKLEBOT 로
구종 → class 대응 · 입력 파일 경로를 바꿀 수 있음 (기본값 = 원본과 같음). label_mapping 에 SL(slider) 설명 추가.
FMPT 산출물 계약 보완 (2026-11-26) — Notion [데이터 준비와 품질 점검] · [03 Feature·alignment·timing] · 인수인계 표 기준.

기존 결과는 읽기만 하고, 결과 묶음 폴더에 새 파일만 만든다.

만드는 것
  features/fmpt_c9_framewise.npz   frame 단위 C9 (PKH → FS, 원래 timestamp) + time map
        video_id (N,), offset (N+1,)  → 투구 i 의 frame = [offset[i], offset[i+1])
        X (F,9) C9 값 (평활화 전 좌표, bank 와 같은 식) · valid (F,9) · interp (F,9) (s2 보간)
        t_sec (F,) 30fps 재표본 시각 · t_rel_sec (F,) = t − t_PKH · phase_u (F,) = (t − t_PKH)/(t_FS − t_PKH)  ← linear time map
        frame_index_src (F,) 원본 영상 frame 번호 · idx_run (F,) run 시계열 index (pkh_idx..fs_idx)
        kp_conf_min (F,9) feature 에 쓰인 관절 중 최소 pose confidence (estimator 점수, GT 정확도 아님)
  lineage.csv                       투구별 원본 → 정제 → 정규화 → event → feature 경로 · 해시 · version
  run_metadata.json                 run 이름 · config (내용 + sha256) · 코드 sha256 · 환경 · 입력 파일 sha256 · seed
  qc/pose_quality_joint_phase_game.csv  관절 × 구간 × 경기 측정 품질. valid = 정제 · 보간 후 값이 있는 비율 (최종),
        low_conf_raw · removed_* = 정제 전 원래 상태, max_consec_missing = 보간 전 연속 결측 frame 수
  qc/pose_quality_pitch_flags.csv   투구별 추적 이상 신호 (s1 · s2 자동 flag + PKH→FS 최대 frame 간 이동)
  label_mapping.csv                 원천 구종 → 분석 class, 수, 근거, 제외 구종

사용법: python preprocessing/fmpt_contract_extras.py <config.yaml> <bank_dir> <delivery_dir>
"""
"""[v11 복사본 2026-12-07] 위 v10/v9 와 같은 로직. 다른 점: 환경변수 FMPT_CLASSES="class0,class1" (기본 "FF,SL") 로 class 이름을 받음
  (Cueto FF vs SI · SL vs SI 용). 기본값이면 원본과 결과가 같다.
"""
import os as _os
_CL = _os.environ.get("FMPT_CLASSES", "FF,SL").split(","); C0, C1 = _CL[0], _CL[1]   # v11: class0 = 0, class1 = 1

import os, sys, json, hashlib, platform, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from config import load_config
import ts_common as tc
from skeletons import RJ
from fmpt_feature_bank import c9_series, c9_interp, linear_phase, C9, C9_JOINTS

cfg_path, bank, dlv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
cfg = load_config(str(cfg_path)); P = tc.run_paths(cfg)
(dlv / "qc").mkdir(exist_ok=True); (dlv / "features").mkdir(exist_ok=True)
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()

PT = pd.read_csv(dlv / "pitch_table.csv")
S = pd.read_csv(bank / "fmpt_c9_scalar.csv")
SH = np.load(bank / "fmpt_c9_shape.npz", allow_pickle=True)
sel = pd.read_csv(P["s1_selection"], low_memory=False)
ev = pd.read_csv(P["s4_events"]); s2 = pd.read_csv(P["s2_summary"]); s3 = pd.read_csv(P["s3_summary"])
pose = tc.load_pose(P["pose"])
pose_ids = list(np.load(P["pose"], allow_pickle=True)["video_id"])
conf_thr = float(cfg["stage2"]["conf_thr"])
JN = list(np.load(next(P["clean_dir"].glob("*.npz")))["joint_names"])
JIDX = {n: [RJ[j] for j in C9_JOINTS[n]] for n in C9}

# ------------------------------------------------------------ 1. framewise + time map (+ bank 재현 확인)
vids, off, Xs, Vs, Is, T, TR, U, FI, IR, KC = [], [0], [], [], [], [], [], [], [], [], []
mism = 0
shape_idx = {v: i for i, v in enumerate(SH["video_id"])}
for _, r in S.iterrows():
    vid = r.video_id; p = pose[vid]; t = p["timestamps_sec"].astype(np.float64)
    pkh, fs = int(r.pkh_idx), int(r.fs_idx)
    with np.load(P["clean_dir"] / f"{vid}.npz") as c:
        A = tc.normalize_px(c["xy_unsmoothed"], p)
    X = c9_series(A, t); I = c9_interp(p["interpolated"].astype(bool))
    seg = slice(pkh, fs + 1)
    # 재현 확인: framewise 에서 다시 만든 @PKH · @FS · 32점 궤적 == bank
    Y, _, _ = linear_phase(X, I, t, pkh, fs)
    ok = (np.allclose(X[pkh], [r[f"{n}@pkh"] for n in C9], equal_nan=True, atol=1e-5)
          and np.allclose(X[fs], [r[f"{n}@fs"] for n in C9], equal_nan=True, atol=1e-5)
          and np.allclose(Y, SH["X"][shape_idx[vid]], equal_nan=True, atol=1e-4))
    mism += (not ok)
    conf = p["kp_conf"].astype(np.float32)
    kc = np.stack([conf[seg][:, JIDX[n]].min(axis=1) for n in C9], axis=1)
    vids.append(vid); Xs.append(X[seg]); Vs.append(np.isfinite(X[seg])); Is.append(I[seg])
    T.append(t[seg]); TR.append(t[seg] - t[pkh]); U.append((t[seg] - t[pkh]) / (t[fs] - t[pkh]))
    FI.append(p["frame_indices"][seg]); IR.append(np.arange(pkh, fs + 1)); KC.append(kc)
    off.append(off[-1] + (fs - pkh + 1))
cat = lambda L: np.concatenate(L, axis=0)
np.savez_compressed(dlv / "features/fmpt_c9_framewise.npz", video_id=np.array(vids), offset=np.array(off),
                    feature_names=np.array(C9), X=cat(Xs).astype(np.float32), valid=cat(Vs), interp=cat(Is),
                    t_sec=cat(T), t_rel_sec=cat(TR), phase_u=cat(U), frame_index_src=cat(FI), idx_run=cat(IR),
                    kp_conf_min=cat(KC).astype(np.float16),
                    note=np.array("PKH..FS inclusive; unsmoothed normalized coords (origin PKH pelvis, unit = per-pitch torso L); "
                                  "phase_u = linear time map used by fmpt_c9_shape.npz; post-FS frames not included"))
print(f"[framewise] 투구 {len(vids)} · frame {off[-1]} · bank 재현 불일치 {mism}")

# ------------------------------------------------------------ 2. lineage
L = PT[["video_id", "pitch_uid", "game_pk", "split", "pitch_class", "final_stage"]].merge(
    sel[["video_id", "play_id", "video_asset_id", "keypoint_file", "raw_sha256", "raw_version", "inference_version", "run_id",
         "extraction_fingerprint", "video_sha256", "video_link", "timestamp_source", "pose_model_revision",
         "detector_model_revision", "camera_view", "fps_native"]], on="video_id", how="left")
L = L.rename(columns={"run_id": "extraction_run_id", "raw_sha256": "raw_sha256_manifest"})
loc = []
for kf in L.keypoint_file:
    f = Path(os.environ.get("FMPT_RAW_DIR", "data/raw")) / str(kf) if isinstance(kf, str) else None
    if f is not None and not f.exists():
        f = Path(os.environ.get("FMPT_RAW_DIR", "data/raw")) / "keypoints" / Path(str(kf)).name
    loc.append(sha(f) if f is not None and f.exists() else np.nan)
L["raw_sha256_local"] = loc
L["raw_sha256_match"] = np.where(L.raw_sha256_local.isna(), np.nan, L.raw_sha256_local == L.raw_sha256_manifest)
L["run_name"] = cfg["dataset"]["name"]
L["clean_file"] = [f"data/runs/{cfg['dataset']['name']}/clean/{v}.npz" if (P['clean_dir'] / f'{v}.npz').exists() else np.nan for v in L.video_id]
L["clean_sha256"] = [sha(P['clean_dir'] / f'{v}.npz') if (P['clean_dir'] / f'{v}.npz').exists() else np.nan for v in L.video_id]
L["pose_npz_row"] = L.video_id.map({v: i for i, v in enumerate(pose_ids)})
L = L.merge(s3[["video_id", "origin_x", "origin_y", "L_px", "L_source", "mirrored", "affine_method"]], on="video_id", how="left")
L = L.merge(ev[["video_id", "pkh_idx", "fs_idx", "br_idx", "pkh_frame", "fs_frame", "br_frame", "fs_method", "range_fit_scope"]],
            on="video_id", how="left")
L["in_bank"] = L.video_id.isin(S.video_id); L["in_framewise"] = L.video_id.isin(vids)
L.to_csv(dlv / "lineage.csv", index=False)
print(f"[lineage] {len(L)} 투구 · 원본 파일 해시 확인 {int(L.raw_sha256_local.notna().sum())} · 일치 {int((L.raw_sha256_match == True).sum())}")

# ------------------------------------------------------------ 3. 관절 × 구간 × 경기 측정 품질 (bank 투구, PKH→FS 4등분 + onset→PKH)
code = {1: "tracking", 2: "low_conf", 3: "outlier", 4: "orig_nan"}
rows = []
evx = ev.set_index("video_id")
for _, r in S.iterrows():
    vid = r.video_id; p = pose[vid]; t = p["timestamps_sec"]
    pkh, fs = int(r.pkh_idx), int(r.fs_idx); on = evx.loc[vid, "onset_idx"]
    bins = {}
    if pd.notna(on) and int(on) < pkh: bins["onset_to_pkh"] = np.arange(int(on), pkh)
    q = np.linspace(pkh, fs + 1, 5).round().astype(int)
    for k in range(4): bins[f"pkh_fs_q{k + 1}"] = np.arange(q[k], max(q[k] + 1, q[k + 1]))
    rem = p["removed_reason"]; itp = p["interpolated"]; val = p["valid"]; cf = p["kp_conf"].astype(np.float32)
    for ph, ix in bins.items():
        for j, jn in enumerate(JN):
            v = val[ix, j]; miss = (rem[ix, j] != 0) | ~v      # 원래 결측 (s2 가 지우거나 비어 있던 값; 보간 전 기준)
            run = 0; mx = 0
            for m in miss: run = run + 1 if m else 0; mx = max(mx, run)
            rows.append(dict(video_id=vid, game_pk=r.game_pk, phase=ph, joint=jn, n=len(ix), valid=v.mean(),
                             interp=itp[ix, j].mean(), low_conf_raw=(cf[ix, j] < conf_thr).mean(),
                             removed_lowconf=(rem[ix, j] == 2).mean(), removed_outlier=(rem[ix, j] == 3).mean(),
                             removed_tracking=(rem[ix, j] == 1).mean(), max_consec_missing=mx))
Q = pd.DataFrame(rows).merge(PT[["video_id", "split", "pitch_class", "include_main"]], on="video_id")
G = Q.groupby(["game_pk", "split", "phase", "joint"]).agg(
    n_pitches=("video_id", "nunique"), n_frames=("n", "sum"), valid_frac=("valid", "mean"), interp_frac=("interp", "mean"),
    low_conf_raw_frac=("low_conf_raw", "mean"), removed_lowconf_frac=("removed_lowconf", "mean"),
    removed_outlier_frac=("removed_outlier", "mean"), removed_tracking_frac=("removed_tracking", "mean"),
    max_consec_missing_mean=("max_consec_missing", "mean"), max_consec_missing_max=("max_consec_missing", "max")).reset_index()
G["camera_view"] = "unknown"
G.to_csv(dlv / "qc/pose_quality_joint_phase_game.csv", index=False, float_format="%.4g")
# class 별 요약 (selection bias 점검용) — 전체 bank
CQ = Q.groupby(["pitch_class", "phase", "joint"])[["valid", "interp", "low_conf_raw", "removed_outlier", "max_consec_missing"]].mean().round(4)
CQ.to_csv(dlv / "qc/pose_quality_joint_phase_by_class.csv")
print(f"[품질] 행 {len(G)} (경기 × 구간 × 관절) · 경기 {G.game_pk.nunique()}")

# ------------------------------------------------------------ 4. 투구별 추적 이상 신호
F = PT[["video_id", "game_pk", "split", "pitch_class", "final_stage", "include_main"]].merge(
    sel[["video_id", "tracking_id_switch_risk", "out_of_bounds_joint_ratio", "out_of_bounds_joint_flag", "scene_cut_count",
         "pose_qc_scene_cut_count", "segment_review_required", "decode_mismatch_review_required", "detector_miss_ratio",
         "camera_view_review_required", "box_bottom_cut", "box_cy_dev", "logh_dev", "exclude_reasons"]], on="video_id", how="left").merge(
    s2[["video_id", "n_breaks", "excursion_frames", "dropped_post_cut", "lowconf_pct", "outlier_pct", "interp_pct", "remaining_nan_pct"]],
    on="video_id", how="left").merge(ev[["video_id", "fail"]], on="video_id", how="left")
jump = {}
for i, vid in enumerate(vids):
    p = pose[vid]; pkh = int(IR[i][0]); fs = int(IR[i][-1])
    A = p["A"][pkh:fs + 1].astype(np.float64)
    d = np.linalg.norm(np.diff(A, axis=0), axis=2)            # (n-1, 12) torso 단위 frame 간 이동
    if d.size and np.isfinite(d).any():
        k = np.nanargmax(d); jump[vid] = (float(np.nanmax(d)), JN[k % len(JN)])
F["pkh_fs_max_jump_torso"] = F.video_id.map(lambda v: jump.get(v, (np.nan, ""))[0])
F["pkh_fs_max_jump_joint"] = F.video_id.map(lambda v: jump.get(v, (np.nan, ""))[1])
F.rename(columns={"fail": "event_fail_reason"}).to_csv(dlv / "qc/pose_quality_pitch_flags.csv", index=False)
print(f"[투구 flag] {len(F)} 투구 · PKH→FS 최대 이동 중앙값 {np.nanmedian(F.pkh_fs_max_jump_torso):.3f} torso/frame")

# ------------------------------------------------------------ 5. label mapping
allm = sel[["video_id", "pitch_type"]].drop_duplicates("video_id")
LM = allm.pitch_type.value_counts().rename_axis("pitch_type_raw").reset_index(name="n_videos_in_dataset")
import os
cm = dict(kv.split(":") for kv in os.environ.get("FMPT_CMAP", "FF:FF,ST:SL").split(","))
LM["pitch_class"] = LM.pitch_type_raw.map(cm).fillna("(not used)")
LM["in_fmpt_cohort"] = LM.pitch_type_raw.isin(cm)
LM["source_column"] = "manifest pitch_type (PickleBot 원천 구종 문자열 → MLB code)"
LM["reason"] = LM.pitch_type_raw.map({
    "FF": "four-seam fastball, 주 pair 의 직구 쪽 (Notion 11/24 FF–SL)",
    "ST": ("D-008: ST(sweeper) 를 SL class 로 쓰는 FF vs ST 비교 (원래 추출본에 SL 이 없어서). 원본 값은 pitch_type_raw 에 보존" if cm.get("ST") == "SL" else "sweeper (MLB 공식 구종 대조, 11/23 추출본)"),
    "SL": f"slider (11/26 따로 추출한 SL 데이터, MLB 공식 구종 대조). {C0} vs {C1} 비교의 SL class" if _os.environ.get("FMPT_PITCHER_ID", "506433") == "506433" else "slider (MLB 공식 구종 대조)",
    "SI": "sinker (MLB 공식 구종 대조)",
}).fillna(f"{C0}–{C1} pair 밖 (이 비교에 안 씀)")
LM.to_csv(dlv / "label_mapping.csv", index=False)

# ------------------------------------------------------------ 6. run metadata
code_files = sorted(HERE.glob("*.py"))
meta = dict(
    created=datetime.datetime.now().isoformat(timespec="seconds"),
    run_name=cfg["dataset"]["name"], bank_version=bank.name, delivery=str(dlv),
    config_file=str(cfg_path), config_sha256=sha(cfg_path), config_text=cfg_path.read_text(encoding="utf-8"),
    stage_order="run_pipeline.py --only 1 2 4 3, then fmpt_feature_bank.py → fmpt_fs_rule.py → fmpt_delivery_package.py → "
                "fmpt_feature_qc.py · fmpt_context_confound.py · fmpt_contract_extras.py",
    code_version="git 없음 (commit · push 안 함) → 코드 파일별 sha256 로 식별",
    code_sha256={f.name: sha(f) for f in code_files},
    environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, platform=platform.platform()),
    seed="없음 — 전처리 · feature · QC 는 무작위 요소가 없는 결정적 계산 (split seed 는 분할 담당 split_config.json)",
    inputs_sha256={str(f): sha(f) for f in [
        Path(os.environ.get("FMPT_MANIFEST", "data/raw/manifest_ids.csv")), Path(os.environ.get("FMPT_PICKLEBOT", "data/raw/picklebot_darvish_rows.csv")),
        Path(os.environ.get("FMPT_SPLIT", "data/split/Yu_Darvish_FF_ST_game_stratified_v2/game_assignment_v2.csv")),
        Path("data/split_check/stratified_v2_minus_fmltest/development_games.csv"),
        Path("data/split_check/stratified_v2_minus_fmltest/excluded_prior_test_games.csv"),
        bank / "fs_rule_locked.json", bank / "fmpt_c9_scalar.csv", bank / "fmpt_c9_shape.npz"] if Path(f).exists()},
    raw_keypoint_files=dict(n=int(L.raw_sha256_local.notna().sum()), sha256_match=int((L.raw_sha256_match == True).sum())),
)
json.dump(meta, open(dlv / "run_metadata.json", "w"), ensure_ascii=False, indent=1)
print("[run metadata] 저장")
