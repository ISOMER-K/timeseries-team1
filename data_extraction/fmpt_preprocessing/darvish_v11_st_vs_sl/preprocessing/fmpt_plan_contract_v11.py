"""[v10 복사본 2026-11-30, 다른 투수용] fmpt_plan_contract.py 와 같은 로직. 투수 · 경로 문구를 환경변수로:
  FMPT_PITCHER_ID · FMPT_PITCHER_NAME · FMPT_EXPO_FILE (D 안 노출 경기 파일 이름) · FMPT_MANIFEST · FMPT_PICKLEBOT · FMPT_SPLIT · FMPT_DATASET_DESC ·
  FMPT_IDENTITY_DESC · FMPT_EXPO_DESC · FMPT_RAW_DIR. 기본값 = Darvish (원본과 같은 결과).
실행 지침 (Notion 첨부 FMPT_agent_execution_plan_20261122) T01 · T02 · T04 산출물 계약을 지침 형식대로 만든다 (2026-11-26 저녁).

입력은 읽기만 하고 <delivery>/contract/ 에 새 파일만 쓴다. 구종 label 과 모델 성능은 판단에 쓰지 않는다
(class_id 는 manifest 열로만 기록).

T01  cohort_manifest.csv   고유 pitch 당 1행, 지침 §2 열 (+ statsapi 공식 구종 · 타석/투구 번호 · identity)
     identity_audit.csv    투구별 identity 점검 (play_id · game_pk · 투수 · 날짜 · 구종 일치)
     asset_map.csv         video asset ↔ pitch ↔ keypoint 파일 · 해시 (중복 자산 여부)
     cohort_counts.csv     투수 × 구종 × game × season × source fps × view × 단계별 수 + mixed / 단일 구종 game 요약
     source_manifest.json  원천 파일 · 경로 · 해시 · version
     exposure_registry.csv 과거 FML test 노출 경기 (출처 포함)
T02  qc_rules.yaml · availability_audit.csv  (event_qc_report.md 는 영상 검수 결과와 함께 따로)
T04  feature_registry.csv  지침 필수 열 전부 (feature_id, source_name, definition, joints, unit, coordinate_system, time_axis,
                           calculation_window, available_at, future_dependency, valid_rule, interpolation_rule, fit_scope,
                           predictor_allowed, exclusion_reason, source_version)
     matrices/X_{M1,M2,M3,M4,M5,U}.npy + matrices/uid_order.csv + representation_manifest.json
           M1 9 · M2 18 · M3 27 · M4 315 (M3 + 32×9 phase-major) · M5 316 (+ duration_ms) · U 63 (M3 + 같은 32 phase 의 mean · SD · min · max)
     feature_coverage.csv · coverage_rule_locked.json (prep 결과 복사)
     structural_checks.json  delta 일치 · M3⊂M4⊂M5 · phase 끝점 = snapshot · 32 투구 원본→정제→정규화→feature 왕복 · UID 동일 · allowlist

사용법: python preprocessing/fmpt_plan_contract.py <config.yaml> <bank_dir> <delivery_dir> <statsapi_feed.csv> <prep_dir>
"""
"""[v11 복사본 2026-12-07] 위 v10/v9 와 같은 로직. 다른 점: 환경변수 FMPT_CLASSES="class0,class1" (기본 "FF,SL") 로 class 이름을 받음
  (Cueto FF vs SI · SL vs SI 용). 기본값이면 원본과 결과가 같다.
"""
import os as _os
_CL = _os.environ.get("FMPT_CLASSES", "FF,SL").split(","); C0, C1 = _CL[0], _CL[1]   # v11: class0 = 0, class1 = 1

import os
import sys, json, hashlib, shutil
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from config import load_config
import ts_common as tc
from fmpt_feature_bank import c9_series, C9

cfgp, bank, D, feedf, prep = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
cfg = load_config(str(cfgp)); P = tc.run_paths(cfg)
O = D / "contract"; (O / "matrices").mkdir(parents=True, exist_ok=True)
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
PT = pd.read_csv(D / "pitch_table.csv"); L = pd.read_csv(D / "lineage.csv")
F = pd.read_csv(feedf); S = pd.read_csv(bank / "fmpt_c9_scalar.csv")
sel = pd.read_csv(P["s1_selection"], low_memory=False); ev = pd.read_csv(P["s4_events"]); s3 = pd.read_csv(P["s3_summary"])
EXPO_FILE = os.environ.get("FMPT_EXPO_FILE", "fml_prior_test_games_darvish.csv")
EXPO = pd.read_csv(D / EXPO_FILE)
PID = int(os.environ.get("FMPT_PITCHER_ID", "506433")); PNAME = os.environ.get("FMPT_PITCHER_NAME", "Yu Darvish")
RUNNAME = cfg["dataset"]["name"]; RAWD = os.environ.get("FMPT_RAW_DIR", "data/raw")
cov = pd.read_csv(prep / "coverage_by_pitch.csv")

# ================================================================ T01
M = PT.merge(F, on="play_id", how="left", suffixes=("", "_api")).merge(
    L[["video_id", "keypoint_file", "raw_sha256_local", "clean_file", "pose_npz_row", "camera_view", "video_link"]], on="video_id", how="left").merge(
    sel[["video_id", "pitcher", "pitcher_mlbam_id", "date"]], on="video_id", how="left").merge(
    ev[["video_id", "fail", "pkh_frame", "fs_frame", "t_pkh", "t_fs"]], on="video_id", how="left").merge(
    s3[["video_id", "style"]], on="video_id", how="left")
M["identity_ok"] = M.pitch_type_statsapi.notna() & (M.game_pk == M.game_pk_api)
M["label_status"] = np.where(M.pitch_type_statsapi.isna(), "statsapi_missing", np.where(M.pitch_type_raw == M.pitch_type_statsapi, "ok", "conflict_quarantined"))
CM = pd.DataFrame(dict(
    pitch_uid=M.pitch_uid, selected_video_id=M.video_id, all_video_ids=M.video_id,
    pitcher_mlbam_id=PID, pitcher_name=PNAME, game_pk=M.game_pk, game_date=M.game_date, season=M.season,
    play_id=M.play_id, at_bat_number=M.at_bat_number, pitch_number=M.pitch_number,
    identity_source=os.environ.get("FMPT_IDENTITY_DESC", "statsapi feed/live playId exact match (game_pk, pitcher 506433) + gameLog date match with 3 checks"),
    identity_status=np.where(M.identity_ok, "verified", "unverified"),
    pitch_type_source="PickleBot (manifest pitch_type)", pitch_type=M.pitch_type_raw, pitch_type_statsapi=M.pitch_type_statsapi,
    class_id=M.pitch_class.map({C0: 0, C1: 1}), pitch_class=M.pitch_class, label_status=M.label_status,
    source_fps=M.fps_native, analysis_fps=30.0, camera_view=M.camera_view.fillna("unknown"),
    delivery_mode=M["style"].fillna("not_normalized").map(lambda s: f"{s} (proxy: onset→PKH duration, unvalidated)"),
    raw_path=RAWD + "/" + M.keypoint_file.fillna("").astype(str), raw_sha256=M.raw_sha256_local,
    pose_path=np.where(M.pose_npz_row.notna(), f"data/runs/{RUNNAME}/pose.npz#row=" + M.pose_npz_row.fillna(-1).astype(int).astype(str), ""),
    events_path=f"data/runs/{RUNNAME}/s4_events.csv", feature_path=np.where(M.bank_included, "features/fmpt_c9_scalar.csv · fmpt_c9_shape.npz · fmpt_c9_framewise.npz", ""),
    pkh_frame=M.pkh_frame, fs_frame=M.fs_frame, pkh_time_s=M.t_pkh, fs_time_s=M.t_fs, fs_method=M.fs_method,
    event_status=np.where(M.fail.fillna("").astype(str).str.strip().eq("") & M.pkh_frame.notna(), "detected", "failed:" + M.fail.fillna("no_keypoint").astype(str)),
    qc_status=M.final_stage, exclusion_reasons=M.stage_detail.fillna(""),
    prior_exposure_status=np.where(M.final_stage.eq("prior_test_exposed"), "fml_rq3_test_exposed (excluded)", "none_known"),
    split=M.split, include_main=M.include_main, video_link=M.video_link))
CM.to_csv(O / "cohort_manifest.csv", index=False)

IA = pd.DataFrame(dict(video_id=M.video_id, play_id=M.play_id, game_pk=M.game_pk, game_pk_statsapi=M.game_pk_api,
                       playid_found_in_feed=M.pitch_type_statsapi.notna(), game_pk_match=M.game_pk == M.game_pk_api,
                       pitcher_is_target=M.pitch_type_statsapi.notna(), pitch_type_raw=M.pitch_type_raw,
                       pitch_type_statsapi=M.pitch_type_statsapi, label_status=M.label_status,
                       game_verified_by=os.environ.get("FMPT_GAMEVERIFY_DESC", "statsapi gameLog date + Top/Bot + clip count ≤ pitches + sample playId (docs/gamepk_matching_20261125_ko.md)")))
IA.to_csv(O / "identity_audit.csv", index=False)

AM = M[["video_id", "video_id", "play_id", "pitch_uid", "keypoint_file", "raw_sha256_local", "video_link"]].copy()
AM.columns = ["video_id", "video_asset_id", "play_id", "pitch_uid", "keypoint_file", "raw_sha256", "video_link"]
AM["video_asset_id"] = M.video_asset_id.values
AM["n_assets_for_pitch"] = AM.groupby("pitch_uid").video_id.transform("size")
AM["duplicate_status"] = np.where(AM.n_assets_for_pitch > 1, "duplicate_assets", "unique")
AM.to_csv(O / "asset_map.csv", index=False)

stage_order = ["raw", "after_prior_test", "after_label", "with_keypoint", "bank", "main"]
cc = []
for (g, sea, fps, view, cls), d in M.groupby(["game_pk", "season", "fps_native", M.camera_view.fillna("unknown"), "pitch_class"]):
    cc.append(dict(pitcher_mlbam_id=PID, game_pk=g, season=sea, source_fps=fps, camera_view=view, pitch_class=cls,
                   n_raw=len(d), n_not_exposed=int((d.final_stage != "prior_test_exposed").sum()),
                   n_label_ok=int(((d.final_stage != "prior_test_exposed") & (d.label_status == "ok")).sum()),
                   n_keypoint=int(d.keypoint_file.notna().sum() - (d.final_stage == "prior_test_exposed").sum() * 0),
                   n_bank=int(d.bank_included.sum()), n_main=int(d.include_main.sum())))
CC = pd.DataFrame(cc); CC.to_csv(O / "cohort_counts.csv", index=False)
g = CC.pivot_table(index="game_pk", columns="pitch_class", values="n_main", aggfunc="sum", fill_value=0)
summ = dict(games_raw=int(M.game_pk.nunique()), games_with_main=int((g.sum(axis=1) > 0).sum()),
            mixed_games_main=int(((g.get(C0, 0) > 0) & (g.get(C1, 0) > 0)).sum()),
            single_class_games_main=int(((g.sum(axis=1) > 0) & ~((g.get(C0, 0) > 0) & (g.get(C1, 0) > 0))).sum()),
            **{f"main_{C0}": int(M[M.include_main].pitch_class.eq(C0).sum()), f"main_{C1}": int(M[M.include_main].pitch_class.eq(C1).sum())})
json.dump(summ, open(O / "cohort_counts_summary.json", "w"), indent=1)

EX = EXPO.rename(columns=str.lower).copy()
EX["source"] = os.environ.get("FMPT_EXPO_DESC", "Git jhkim23/timeseries-team1 cm@ff6a1f8 analysis/rq3_modeling/reports/multi_pitcher_followup/test_predictions_target_free.csv")
EX["exposure"] = "FML RQ3 test (results viewed)"; EX["fmpt_handling"] = "excluded from cohort (D-016, Cole precedent)"
if PID != 506433 and len(EX) == 0: EX = pd.DataFrame([dict(game_pk=None, source="none known", exposure="prior FML exposure for this pitcher not confirmed", fmpt_handling="nothing excluded — check")])
EX.to_csv(O / "exposure_registry.csv", index=False)

srcs = {"manifest_ids": os.environ.get("FMPT_MANIFEST", "data/raw/manifest_ids.csv"), "picklebot_rows": os.environ.get("FMPT_PICKLEBOT", "data/raw/picklebot_darvish_rows.csv"),
        "statsapi_gamelog": "data/raw/meta_v2/statsapi/darvish_gamelog_2016_2023.csv",
        "statsapi_date_to_gamepk_verified": "data/raw/meta_v2/statsapi/darvish_date_to_gamepk_verified.csv",
        "statsapi_pitch_feed": str(feedf), "split_assignment": os.environ.get("FMPT_SPLIT", "data/split/Yu_Darvish_FF_ST_game_stratified_v2/game_assignment_v2.csv"),
        "prior_test_games": str(D / EXPO_FILE)}
if PID != 506433: srcs.pop("statsapi_gamelog"); srcs.pop("statsapi_date_to_gamepk_verified")
SM = dict(dataset=os.environ.get("FMPT_DATASET_DESC", "mlb_pitch_dataset_v2_yu_darvish_ff_st_fc_si_20261123 (user PC; game_pk filled 2026-11-25, backups *_backup_20261125.*)"),
          keypoint_files=dict(n_present=int(L.raw_sha256_local.notna().sum()), n_sha256_match_manifest=int((L.raw_sha256_match == True).sum())),
          sources={k: dict(path=v, sha256=sha(v)) for k, v in srcs.items() if Path(v).exists()},
          statsapi_endpoints=os.environ.get("FMPT_ENDPOINTS", "/api/v1/people/506433/stats?stats=gameLog · /api/v1.1/game/{game_pk}/feed/live").split(" · "),
          retrieved=os.environ.get("FMPT_RETRIEVED", "2026-11-25 (gameLog) · 2026-11-26 (feed/live, via user's browser)"))
json.dump(SM, open(O / "source_manifest.json", "w"), ensure_ascii=False, indent=1)
print(f"[T01] manifest {len(CM)} · identity verified {int(M.identity_ok.sum())} · label conflict {int((M.label_status != 'ok').sum())} · {summ}")

# ================================================================ T04 registry (지침 필수 열)
R = pd.concat([pd.read_csv(D / "features/fmpt_c9_registry.csv"), pd.read_csv(D / "features/fmpt_c9_registry_extras.csv")], ignore_index=True)
allow = pd.read_csv(D / "features/model_input_allowlist.csv")
inputs = set(allow[allow.role == "model_input"].feature_id) if "role" in allow else set(allow.feature_id)
def fut(r):
    if r.block in ("kp_pkh",): return "none beyond PKH frame; window end FS located retrospectively"
    if r.block == "shape_dtw": return "each point depends on the whole PKH..FS window and on the train-fit reference"
    return "uses frames up to FS only (FS located retrospectively from the full clip); no post-FS frames (leakage L1/L2 3198/3198 identical)"
FR = pd.DataFrame(dict(
    feature_id=R.feature_id, source_name=R.feature_id.str.extract(r"([a-z_]+_(?:angle|dist))")[0].fillna(R.feature_id),
    definition=R.definition, joints=R.joints, unit=R.unit, coordinate_system=R.coordinate_system, time_axis=R.time_axis,
    calculation_window=R.window, available_at=R.available_at, future_dependency=R.apply(fut, axis=1),
    valid_rule="NaN if any required joint is missing at the frame (no endpoint filling); pitch-level coverage rule: max gap ≤ 2 frames and valid phase ≥ 0.80 for all C9 (contract/coverage_rule_locked.json)",
    interpolation_rule="s2 short-gap linear interpolation only (interp_max_gap_sec); interpolated joints flagged in mask_interp_* / interp arrays; linear_phase never bridges NaN",
    fit_scope=R.fit_scope, predictor_allowed=R.feature_id.isin(inputs),
    exclusion_reason=np.where(R.feature_id.isin(inputs), "", np.where(R.block.isin(["framewise", "shape_dtw", "shape_abs_time"]), "sensitivity / auxiliary (not a core predictor)", "not in model_input_allowlist")),
    source_version=R.version))
FR.to_csv(O / "feature_registry.csv", index=False, encoding="utf-8-sig")

# ================================================================ T04 matrices
SH = np.load(D / "features/fmpt_c9_shape.npz"); si = {v: i for i, v in enumerate(SH["video_id"])}
S = S.set_index("video_id")
uid = PT[PT.bank_included][["video_id", "pitch_uid", "game_pk", "split", "pitch_class", "include_main",
                             "include_sens_all", "include_sens_causal", "include_sens_plant", "include_sens_rescued", "include_sens_no_height"]].copy()
uid = uid[uid.video_id.isin(S.index)].reset_index(drop=True)
uid["class_id"] = uid.pitch_class.map({C0: 0, C1: 1})
kp = lambda t: S.loc[uid.video_id, [f"{n}@{t}" for n in C9]].to_numpy(float)
X1 = kp("fs"); X2 = np.c_[kp("pkh"), kp("fs")]
DEL = S.loc[uid.video_id, [f"delta_pkh_to_fs_{n}" for n in C9]].to_numpy(float)
X3 = np.c_[X2, DEL]
PH = SH["X"][[si[v] for v in uid.video_id]].astype(float)            # (N,32,9)
X4 = np.c_[X3, PH.reshape(len(uid), -1)]                               # phase-major: p0 f0..f8, p1 f0..f8, ...
dur = (S.loc[uid.video_id, "timing_pkh_to_fs_sec"].to_numpy(float) * 1000)[:, None]
X5 = np.c_[X4, dur]
with np.errstate(all="ignore"):
    US = np.concatenate([np.nanmean(PH, 1), np.nanstd(PH, 1, ddof=1), np.nanmin(PH, 1), np.nanmax(PH, 1)], axis=1)
XU = np.c_[X3, US]
cols = {"M1": [f"{n}@fs" for n in C9], "M2": [f"{n}@pkh" for n in C9] + [f"{n}@fs" for n in C9]}
cols["M3"] = cols["M2"] + [f"delta_pkh_to_fs_{n}" for n in C9]
cols["M4"] = cols["M3"] + [f"phase{p:02d}_{n}" for p in range(32) for n in C9]
cols["M5"] = cols["M4"] + ["duration_ms"]
cols["U"] = cols["M3"] + [f"phase32_{s}_{n}" for s in ["mean", "sd", "min", "max"] for n in C9]
mats = {"M1": X1, "M2": X2, "M3": X3, "M4": X4, "M5": X5, "U": XU}
for k, X in mats.items():
    assert X.shape[1] == len(cols[k]); np.save(O / "matrices" / f"X_{k}.npy", X.astype(np.float64))
uid.to_csv(O / "matrices/uid_order.csv", index=False)
RM = dict(version="fmpt_c9_v2 matrices (contract 2026-11-26)", n_rows=int(len(uid)), row_order="matrices/uid_order.csv (video_id; same order in every X_*.npy)",
          dims={k: int(v.shape[1]) for k, v in mats.items()}, columns=cols,
          notes=["rows = all bank pitches; select analysis sets with uid_order include_* columns (main = include_main)",
                 "M4 phase block is phase-major (phase00 f0..f8, phase01 ...), phase grid = linspace(0,1,32) on original timestamps PKH→FS",
                 "U follows the execution plan: M3 + mean / sample SD / min / max over the SAME 32 phase points "
                 "(the bank's summ_* columns are frame-based summaries and are kept only as an alternative)",
                 "NaN kept as NaN — imputer/scaler must be fit on training games only (execution plan T06)",
                 "no QC, mask, context, ID or label columns inside X; class_id only in uid_order.csv"],
          sha256={f"X_{k}.npy": sha(O / "matrices" / f"X_{k}.npy") for k in mats})
json.dump(RM, open(O / "representation_manifest.json", "w"), ensure_ascii=False, indent=1)
print(f"[T04] matrices {RM['dims']} · rows {len(uid)}")

shutil.copy2(prep / "coverage_by_pitch.csv", O / "feature_coverage.csv"); shutil.copy2(prep / "coverage_rule_locked.json", O / "coverage_rule_locked.json")

# ================================================================ T04 structural checks
chk = {}
chk["delta_equals_fs_minus_pkh"] = dict(ok=bool(np.allclose(DEL, kp("fs") - kp("pkh"), equal_nan=True, rtol=0, atol=2e-3)),
    max_abs_diff=float(np.nanmax(np.abs(DEL - (kp("fs") - kp("pkh"))))), note="bank csv stores 6 significant digits → differences ≤ 0.001 are rounding")
chk["M3_subset_M4_subset_M5"] = bool(np.array_equal(X4[:, :27], X3, equal_nan=True) and np.array_equal(X5[:, :315], X4, equal_nan=True)
                                     and cols["M4"][:27] == cols["M3"] and cols["M5"][:315] == cols["M4"])
chk["M2_cols_in_M3"] = cols["M3"][:18] == cols["M2"]
chk["phase_endpoints_equal_snapshots"] = dict(
    pkh=bool(np.allclose(PH[:, 0, :], kp("pkh"), equal_nan=True, atol=1e-4)), fs=bool(np.allclose(PH[:, -1, :], kp("fs"), equal_nan=True, atol=1e-4)))
chk["same_rows_all_matrices"] = len({v.shape[0] for v in mats.values()}) == 1
deny = set((D / "features/NOT_model_inputs.txt").read_text(encoding="utf-8").split())
chk["no_denied_columns_in_matrices"] = not any(c in deny for k in cols for c in cols[k])
chk["allowlist_covers_scalar_inputs"] = all(c in inputs for c in cols["M3"])
# 32 투구 왕복: 원본 keypoint npz → clean (s2) → 정규화 (s3) → C9 framewise → bank
rng = np.random.default_rng(20261126)
cand = PT[PT.include_main].groupby(["split", "pitch_class"], group_keys=False).apply(lambda d: d.sample(min(len(d), 6), random_state=1))
pick = cand.sample(min(32, len(cand)), random_state=2).video_id.tolist()
COCO = {"glove_shoulder": 5, "throw_shoulder": 6, "glove_elbow": 7, "throw_elbow": 8, "glove_wrist": 9, "throw_wrist": 10,
        "lead_hip": 11, "back_hip": 12, "lead_knee": 13, "back_knee": 14, "lead_ankle": 15, "back_ankle": 16}   # Darvish = RHP
pose = tc.load_pose(P["pose"]); FW = np.load(D / "features/fmpt_c9_framewise.npz"); fi = {v: i for i, v in enumerate(FW["video_id"])}
rt = []
for v in pick:
    rawf = Path(RAWD) / sel.set_index("video_id").loc[v, "keypoint_file"]
    raw = np.load(rawf) if rawf.exists() else None   # v11 (창민 12/08): 원본 keypoint 없음 → raw→clean 은 n/a (s2 clean 은 v9 그대로, v10 에서 32/32)
    with np.load(P["clean_dir"] / f"{v}.npz") as c:
        jn = list(c["joint_names"]); xr = c["xy_raw"]; fidx = c["frame_indices"]; xu = c["xy_unsmoothed"]
    r = S.loc[v]; pkh = int(r.pkh_idx); fs = int(r.fs_idx)
    pos = {} if raw is None else {int(f): i for i, f in enumerate(raw["frame_indices"])}
    ok_raw = []
    for t in (pkh, fs):
        if raw is None: ok_raw.append(None); continue
        src = pos.get(int(fidx[t]))
        if src is None: ok_raw.append(False); continue
        a = np.array([raw["keypoints_xy"][src, COCO[j]] for j in jn]); b = xr[t]
        ok_raw.append(bool(np.allclose(a[np.isfinite(b).all(1)], b[np.isfinite(b).all(1)], atol=1e-3)))
    A = tc.normalize_px(xu, pose[v]); X = c9_series(A, pose[v]["timestamps_sec"].astype(float))
    k = fi[v]; fwX = FW["X"][FW["offset"][k]:FW["offset"][k + 1]]
    rt.append(dict(video_id=v, raw_to_clean_pkh=ok_raw[0], raw_to_clean_fs=ok_raw[1],
                   clean_to_framewise=bool(np.allclose(X[pkh:fs + 1], fwX, equal_nan=True, atol=1e-4)),
                   framewise_to_bank=bool(np.allclose(fwX[0], [r[f"{n}@pkh"] for n in C9], equal_nan=True, atol=1e-4)
                                          and np.allclose(fwX[-1], [r[f"{n}@fs"] for n in C9], equal_nan=True, atol=1e-4)),
                   source_frame_pkh=int(fidx[pkh]), source_frame_fs=int(fidx[fs])))
RT = pd.DataFrame(rt); RT.to_csv(O / "roundtrip_32.csv", index=False)
chk["roundtrip_32"] = {c: (f"{int(RT[c].dropna().astype(bool).sum())}/{int(RT[c].notna().sum())}" + (f" (n/a {int(RT[c].isna().sum())}: raw keypoint 없음)" if RT[c].isna().any() else "")) for c in ["raw_to_clean_pkh", "raw_to_clean_fs", "clean_to_framewise", "framewise_to_bank"]}
chk["roundtrip_sample"] = "main pitches, ≤6 per split × class, then 32 drawn (seed 2); raw xy compared where the clean value is finite (s2 may null low-confidence joints)"
json.dump(chk, open(O / "structural_checks.json", "w"), ensure_ascii=False, indent=1)
print("[checks]", json.dumps(chk, ensure_ascii=False))

# ================================================================ T02 availability audit + qc_rules
lk = json.load(open(bank / "fs_rule_locked.json"))
AA = FR[["feature_id", "available_at", "future_dependency", "predictor_allowed"]].copy()
lea = pd.read_csv(D / "features/fmpt_c9_leakage.csv")
AA["n_pitches_L1_identical"] = int(lea.L1_bank_same.sum()); AA["n_pitches_L2_identical"] = int(lea.L2_feature_same.sum())
AA["n_pitches_upstream_interp_at_fs"] = int(lea.L3_interp_at_fs.sum()); AA["n_pitches_upstream_spike_at_fs"] = int(lea.L3_outlier_at_fs.sum())
AA.to_csv(O / "availability_audit.csv", index=False)
cr = json.load(open(prep / "coverage_rule_locked.json"))
y = f"""# FMPT T02 QC 규칙 (잠금, 성능 보기 전) — {PNAME} FF vs SL
protocol: fmpt_ff_sl (execution plan 2026-11-22/24), run: {cfg['dataset']['name']}, bank: {bank.name}
fit_scope: train (Development) games only — {lk.get('n_fit_pitches')} pitches, pitch class not read
rules:
  label_conflict: "PickleBot pitch_type != statsapi official type → quarantine (all include_* False)"
  identity: "statsapi playId exact match; game_pk must agree ({int(M.identity_ok.sum())}/{len(M)})"
  prior_test_exposed: "{len(EXPO)} prior FML test games removed from cohort"
  fs_early: "d_fs_br_ms > {lk['threshold_ms']:.3f}  ({lk['method']}: {'median + 3 × robust SD on train' if lk['method']=='robust' else lk.get('note','fixed value')})"
  fs_late: "d_fs_br_ms < {lk['lower_ms']}  (same lower bound as Darvish: train blind eyeball 13/20 errors below 60 ms)"
  fs_ankle_high: "front-ankle height at FS >= {lk['ankle_height_rule']['max_ankle_height']} torso (train ankle_plant p99 {lk['ankle_height_rule'].get('train_plant_p99', 'see lock')})"
  rescued_br_fail: "PKH→BR* outside train-fit range (min SD 3 frames) → sensitivity only"
  kp_nan: "C9 NaN at PKH or FS → excluded (no endpoint filling)"
  coverage: "{cr['rule']}"
  d_fs_br_ms: "QC only, never a predictor (execution plan T02)"
sensitivity_sets: [include_sens_all, include_sens_causal, include_sens_plant, include_sens_rescued, include_sens_no_height]
not_validated: "FS against human video reading — see event_qc_report.md"
"""
(O / "qc_rules.yaml").write_text(y, encoding="utf-8")
print("[T02] qc_rules.yaml · availability_audit.csv 저장")
