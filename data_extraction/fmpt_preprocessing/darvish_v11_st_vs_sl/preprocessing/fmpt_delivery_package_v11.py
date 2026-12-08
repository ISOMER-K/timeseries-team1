"""
[v11 복사본 2026-12-07, Cueto SI 비교용] v10 + 단계 no_split: 임시 split 에 없는 경기(unassigned) 투구는 모든 include_* 에서 빼고
  최종 상태를 no_split 으로 둔다 (FF·SL bank 투구가 없어 split 에서 빠진 경기의 SI). FF vs SL 은 해당 투구가 없어 결과 같음.
[v10 복사본 2026-11-30, 다른 투수용] v9 + 환경변수 FMPT_LINK_AUDIT (이전 link_audit, 기본 Darvish v2) · FMPT_SPLIT_MANIFEST (기본 split 폴더의 split_manifest_v2.csv).
[v9 복사본 2026-11-27] fmpt_delivery_package.py 와 같은 로직. 다른 점: 환경변수 FMPT_CMAP (예 "FF:FF,SL:SL") · FMPT_MANIFEST 로
  구종 → class 대응과 manifest 경로를 바꿀 수 있음 (기본값 = 원본과 같음: FF:FF,ST:SL · data/raw/manifest_ids.csv).
  FF vs SL(slider) 전달 묶음을 원본 코드를 고치지 않고 만들기 위함.

FMPT 최종 전달 묶음 (전처리 담당 → 분석 담당 · 분할 담당), 2026-11-26

입력: data/raw/manifest_ids.csv, data/runs/<run>/, data/features_fmpt/<run>/<bank>/ (+ fs_rule_locked.json, fmpt_c9_analysis_flags.csv),
      split game_assignment CSV
출력: data/delivery/<run>_final/
  pitch_table.csv          FF/ST 4,061 투구 전부: 식별 · game_pk · split · 구종 · 원본 fps · 최종 상태 · 제외 단계 · 분석 세트 열
  exclusion_log.csv        제외된 투구만: 처음 걸린 제외 단계 + 상세 사유
  qc_counts_by_class.csv   단계별 남은 수 (class × split), "어디서 얼마나 빠졌나"
  qc_counts_by_season.csv  시즌 × split × class (메인 세트)
  features/                fmpt_c9_scalar.csv (모델 입력 열 + 식별 · QC 열), fmpt_c9_shape.npz, fmpt_c9_registry.csv,
                           fs_rule_locked.json, model_input_allowlist.csv
  link_audit.csv           (v2 전달분 재사용 + split 대조 결과 추가)
최종 상태 규칙 (처음 걸린 것 하나):
  no_keypoint → s1_drop → s4_detect_fail → fs_missing → pkh_fs_out_of_range → kp_nan → rescued_br_fail → fs_early → fs_late → main
사용법: python preprocessing/fmpt_delivery_package.py [run] [bank] [split_csv] [out_name] [excluded_games_csv]
  (11/26 B12: excluded_games_csv 의 경기(과거 FML test)는 split 과 무관하게 최우선 제외 — 단계 prior_test_exposed)
  (11/26 B1′: fs_ankle_high 단계 추가 — FS 시점 발목이 착지 위치보다 기준 이상 위)
"""
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "yu_darvish_fmpt_v3"
BANK = sys.argv[2] if len(sys.argv) > 2 else "fmpt_c9_v1"
SPLIT = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "data/split/Yu_Darvish_FF_ST_game_stratified_v2/game_assignment_v2.csv"
B = ROOT / "data/features_fmpt" / RUN / BANK
R = ROOT / "data/runs" / RUN
O = ROOT / "data/delivery" / (sys.argv[4] if len(sys.argv) > 4 else f"{RUN}_final")
EXCL = Path(sys.argv[5]) if len(sys.argv) > 5 else None
# 11/26 저녁: 6번째 인자 = 투구 단위 추가 제외 csv (video_id, stage, detail). stage ∈ label_conflict | coverage_fail.
#   label_conflict = 원천 구종 ≠ statsapi 공식 구종 (실행 지침 T01 "conflict 는 격리"), coverage_fail = 실행 지침 T04 coverage 규칙 위반.
#   둘 다 모든 include_* 에서 뺀다 (전 조건 같은 UID).
XTRA = Path(sys.argv[6]) if len(sys.argv) > 6 else None
import os
CMAP = dict(kv.split(":") for kv in os.environ.get("FMPT_CMAP", "FF:FF,ST:SL").split(","))
MANIFEST = os.environ.get("FMPT_MANIFEST", "data/raw/manifest_ids.csv")
ORDER = ["prior_test_exposed", "label_conflict", "no_keypoint", "s1_drop", "s4_detect_fail", "fs_missing", "pkh_fs_out_of_range", "kp_nan", "coverage_fail",
         "rescued_br_fail", "fs_early", "fs_late", "fs_ankle_high", "no_split", "main"]


def main():
    (O / "features").mkdir(parents=True, exist_ok=True)
    log = []; say = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))
    m = pd.read_csv(ROOT / MANIFEST, low_memory=False)
    m = m[m.pitch.isin(CMAP)].copy()
    E = pd.read_csv(B / "fmpt_c9_eligibility.csv"); S = pd.read_csv(B / "fmpt_c9_scalar.csv", low_memory=False)
    F = pd.read_csv(B / "fmpt_c9_analysis_flags.csv"); lock = json.loads((B / "fs_rule_locked.json").read_text(encoding="utf-8"))
    s1 = pd.read_csv(R / "s1_selection.csv", low_memory=False)[["video_id", "exclude_reasons"]]
    ev = pd.read_csv(R / "s4_events.csv")[["video_id", "fail"]]
    sp = pd.read_csv(SPLIT)[["game_pk", "split"]]

    d = m[["video_id", "pitch_uid", "play_id", "video_asset_id", "game_pk", "date", "season", "fps", "pitch", "keypoint_file"]].rename(
        columns={"date": "game_date", "fps": "fps_native", "pitch": "pitch_type_raw"})
    d["pitch_class"] = d.pitch_type_raw.map(CMAP)
    d["fps_class"] = np.select([d.fps_native > 45, d.fps_native > 0], ["60fps", "30fps"], "unknown")
    d = d.merge(sp, on="game_pk", how="left")
    d["split"] = d.split.fillna("unassigned(no_bank_pitch_in_game)")
    d["_nosplit"] = d.split.eq("unassigned(no_bank_pitch_in_game)")
    d = d.merge(E[["video_id", "bank_status"]], on="video_id", how="left").merge(s1, on="video_id", how="left").merge(ev, on="video_id", how="left")
    fl = ["fs_early", "fs_late", "fs_unverifiable", "rescued_br_fail", "upstream_post_fs", "kp_nan",
          "include_main", "include_sens_all", "include_sens_causal", "include_sens_plant", "include_sens_rescued"]
    fl += [c for c in ["fs_ankle_high", "include_sens_no_height"] if c in F]
    d = d.merge(F[["video_id"] + fl + [c for c in ["fs_ankle_height"] if c in F]], on="video_id", how="left")
    d = d.merge(S[["video_id", "fs_method", "d_fs_br_ms", "L_source"]], on="video_id", how="left")
    for c in fl:
        d[c] = d[c].fillna(False).astype(bool)

    excl = set(pd.read_csv(EXCL).game_pk) if EXCL else set()
    d["prior_test_exposed"] = d.game_pk.isin(excl)
    if excl:
        d.loc[d.prior_test_exposed, "split"] = "excluded_prior_test"
        for c in fl:
            if c.startswith("include_"):
                d.loc[d.prior_test_exposed, c] = False

    xt = pd.read_csv(XTRA).drop_duplicates("video_id").set_index("video_id") if XTRA else pd.DataFrame(columns=["stage", "detail"])
    d["xtra_stage"] = d.video_id.map(xt["stage"]) if len(xt) else np.nan
    d["xtra_detail"] = d.video_id.map(xt["detail"]) if len(xt) else np.nan
    for c in fl:
        if c.startswith("include_"):
            d.loc[d.xtra_stage.notna(), c] = False
            d.loc[d._nosplit, c] = False

    def stage(r):
        if r.xtra_stage == "label_conflict" and not r.prior_test_exposed: return "label_conflict", str(r.xtra_detail)
        if r.prior_test_exposed: return "prior_test_exposed", "past FML RQ3 test game (team precedent: remove from cohort)"
        if pd.isna(r.keypoint_file): return "no_keypoint", "extraction_failed"
        bs = r.bank_status
        if bs == "s1_drop": return "s1_drop", str(r.exclude_reasons)
        if bs == "s4_detect_fail": return "s4_detect_fail", str(r.fail)
        if bs in ("fs_missing", "pkh_fs_out_of_range"): return bs, ""
        if bs != "included": return str(bs), ""
        if r.kp_nan: return "kp_nan", "PKH/FS key pose NaN"
        if r.xtra_stage == "coverage_fail": return "coverage_fail", str(r.xtra_detail)
        if r.rescued_br_fail: return "rescued_br_fail", "PKH→BR* out of Development-fit range (FS search window unreliable)"
        if r.fs_early: return "fs_early", f"d_fs_br_ms={r.d_fs_br_ms:.0f} > {lock['threshold_ms']:.1f}" if pd.notna(r.d_fs_br_ms) else "FS→BR* missing"
        if r.fs_late: return "fs_late", f"d_fs_br_ms={r.d_fs_br_ms:.0f} < {lock['lower_ms']:.1f}"
        if r.get("fs_ankle_high", False):
            return "fs_ankle_high", f"ankle height at FS={r.fs_ankle_height:.3f} >= {lock['ankle_height_rule']['max_ankle_height']}"
        if r._nosplit: return "no_split", "game not in provisional split (no FF/SL bank pitch in game)"
        return "main", ""
    st = d.apply(stage, axis=1, result_type="expand"); d["final_stage"] = st[0]; d["stage_detail"] = st[1]
    d["bank_included"] = d.bank_status.eq("included")
    assert (d.include_main == d.final_stage.eq("main")).all(), "include_main 과 final_stage 불일치"
    cols = ["video_id", "pitch_uid", "play_id", "video_asset_id", "game_pk", "game_date", "season", "split", "fps_native", "fps_class",
            "pitch_type_raw", "pitch_class", "bank_included", "final_stage", "stage_detail", "include_main", "include_sens_all",
            "include_sens_causal", "include_sens_plant", "include_sens_rescued", "include_sens_no_height", "fs_method", "d_fs_br_ms",
            "fs_ankle_height", "upstream_post_fs", "L_source"]
    cols = [c for c in cols if c in d]
    P = d[cols].sort_values(["game_date", "video_id"]); P.to_csv(O / "pitch_table.csv", index=False)
    P[P.final_stage != "main"][["video_id", "game_pk", "split", "pitch_class", "final_stage", "stage_detail"]].to_csv(O / "exclusion_log.csv", index=False)

    # 단계별 남은 수: 각 단계까지 통과한 수 (class × split)
    rank = {s: i for i, s in enumerate(ORDER)}
    P["_r"] = P.final_stage.map(rank)
    rows = []
    for (sp_, c), g in P.groupby(["split", "pitch_class"]):
        row = {"split": sp_, "pitch_class": c, "raw": len(g)}
        for i, s in enumerate(ORDER[:-1]):
            row[f"after_{s}"] = int((g._r > i).sum())
        rows.append(row)
    Q = pd.DataFrame(rows)
    tot = Q.groupby("pitch_class").sum(numeric_only=True).reset_index(); tot["split"] = "ALL"
    Q = pd.concat([Q, tot])[["split", "pitch_class", "raw"] + [f"after_{s}" for s in ORDER[:-1]]]
    Q.to_csv(O / "qc_counts_by_class.csv", index=False)
    say("[단계별 남은 수 — 마지막 열 = 메인]\n" + Q.to_string(index=False))
    Z = P[P.include_main].pivot_table(index="season", columns=["split", "pitch_class"], values="video_id", aggfunc="count", fill_value=0)
    Z.to_csv(O / "qc_counts_by_season.csv"); say("[메인: 시즌 × split × class]\n" + Z.to_string())
    sets = [c for c in ["include_main", "include_sens_all", "include_sens_causal", "include_sens_plant", "include_sens_rescued",
                        "include_sens_no_height"] if c in P]
    say("[분석 세트 × split × class]\n" + P.groupby(["split", "pitch_class"])[sets].sum().to_string())
    G = P[P.include_main].groupby(["split", "game_pk"]).pitch_class.agg(lambda s: set(s)).reset_index()
    say("[메인: split 별 경기 수 / 두 구종 경기]\n" + G.groupby("split").pitch_class.agg(
        games="size", both_classes=lambda s: sum(len(x) == 2 for x in s)).to_string())

    # features + allowlist
    for f in ["fmpt_c9_scalar.csv", "fmpt_c9_shape.npz", "fmpt_c9_registry.csv", "fs_rule_locked.json", "fmpt_c9_leakage.csv"]:
        shutil.copy2(B / f, O / "features" / f)
    reg = pd.read_csv(B / "fmpt_c9_registry.csv")
    scal = [c for c in S.columns]
    allow = []
    for r in reg.itertuples():
        if r.block == "shape":
            allow.append(dict(feature_id=r.feature_id, source="fmpt_c9_shape.npz:X[:, :, " + str(reg[reg.block == 'shape'].feature_id.tolist().index(r.feature_id)) + "]",
                              block=r.block, models=r.models, role="model_input"))
        else:
            assert r.feature_id in scal, r.feature_id
            allow.append(dict(feature_id=r.feature_id, source="fmpt_c9_scalar.csv", block=r.block, models=r.models, role="model_input"))
    masks = [c for c in scal if c.startswith("mask_interp_") or c.endswith("_n_valid") or c.endswith("_interp_frac")]
    allow += [dict(feature_id=c, source="fmpt_c9_scalar.csv", block="mask", models="(optional, as mask)", role="mask_not_feature") for c in masks]
    allow.append(dict(feature_id="valid, interp", source="fmpt_c9_shape.npz", block="shape_mask", models="M4", role="mask_not_feature"))
    A = pd.DataFrame(allow); A.to_csv(O / "features" / "model_input_allowlist.csv", index=False)
    deny = [c for c in scal if c not in set(A.feature_id)]
    (O / "features" / "NOT_model_inputs.txt").write_text(
        "fmpt_c9_scalar.csv 에 있지만 모델 입력 금지 (식별 · label · QC · 이벤트 시각 · BR* 관련):\n" + "\n".join(deny) + "\n", encoding="utf-8")
    say(f"[allowlist] 모델 입력 {int((A.role == 'model_input').sum())}개 (scalar {int(((A.role == 'model_input') & (A.block != 'shape')).sum())} + shape 9) | mask {len(masks) + 1} | 입력 금지 열 {len(deny)}")

    # link audit (v2 결과 + split 대조)
    la = ROOT / os.environ.get("FMPT_LINK_AUDIT", "data/delivery/yu_darvish_fmpt_v2/link_audit.csv")
    LA = pd.read_csv(la) if la.exists() else pd.DataFrame(columns=["check", "n", "note"])
    sm = pd.read_csv(os.environ.get("FMPT_SPLIT_MANIFEST", str(SPLIT.parent / "split_manifest_v2.csv")))
    j = P.merge(sm[["video_id", "game_pk", "pitch_class", "split"]], on="video_id", how="left", suffixes=("", "_s"))
    extra = [dict(check="split_manifest_missing_pitch", n=int(j.split_s.isna().sum()), note="bank 없는 경기의 투구 (분할 대상 아님)"),
             dict(check="split_manifest_game_pk_conflict", n=int((j.split_s.notna() & (j.game_pk != j.game_pk_s)).sum()), note=""),
             dict(check="split_manifest_class_conflict", n=int((j.split_s.notna() & (j.pitch_class != j.pitch_class_s)).sum()), note=""),
             dict(check="split_manifest_split_conflict", n=int((j.split_s.notna() & (j.split != j.split_s)).sum()), note=""),
             dict(check="games_in_two_splits", n=int((sp.groupby("game_pk").split.nunique() > 1).sum()), note="")]
    pd.concat([LA, pd.DataFrame(extra)]).to_csv(O / "link_audit.csv", index=False)
    say("[split 대조]\n" + pd.DataFrame(extra).to_string(index=False))
    (O / "delivery_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    say(f"저장: {O}")


if __name__ == "__main__":
    main()
