"""표본 선별: 동작·영상 품질을 점검하고 분석에 사용할 투구를 정합니다.

처리 순서
1. triage: 다리·팔 동작을 바탕으로 1차 분류합니다.
2. preliminary_events.py에서 선별용 예비 이벤트를 계산합니다.
3. metrics: 화면 구도·관절 신뢰도 지표를 계산합니다.
4. build: 지표와 예비 이벤트를 합쳐 날짜 내 구도 편차를 계산합니다.
5. select: 제외 기준과 분석 세트 조건을 적용합니다.

구종·시즌 조건은 analysis_config.json에서 지정합니다. 구도 편차는 날짜별로 집계합니다.
예비 이벤트는 정제 후 검출하는 s3_events.py의 이벤트와 구분됩니다.
직접 실행은 python selection.py --help를 참고하세요.
"""
import argparse
from run_pipeline import load_analysis_config
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import warnings

import numpy as np
import pandas as pd
from input_data import read_manifest, load_raw_pose, preserve_metadata, require_sample_counts

L_SH, R_SH, R_WR, L_HIP, R_HIP, L_KNEE = 5, 6, 10, 11, 12, 13
H_IMG = 720  # 품질 지표 계산에 사용하는 영상 높이 가정



def motion_features(raw, path):
    """원시 좌표에서 다리 들기·손목 속도·추적 튐 지표를 계산합니다."""
    z = load_raw_pose(raw, path)
    kp = z["keypoints_xy"].astype(float); sc = z["keypoint_scores"]; t = z["timestamps_sec"]
    box = z["pitcher_boxes_xyxy"].astype(float)
    sh = (kp[:, L_SH] + kp[:, R_SH]) / 2; hp = (kp[:, L_HIP] + kp[:, R_HIP]) / 2
    torso = np.nanmedian(np.linalg.norm(sh - hp, axis=1))
    # 앞다리(우투수 = 왼무릎) 들기 크기: 골반 기준 무릎 높이 변화 범위 / 몸통 길이
    knee_rel = kp[:, L_KNEE, 1] - hp[:, 1]
    knee_range = np.nanpercentile(knee_rel, 98) - np.nanpercentile(knee_rel, 2)
    # 던지는 손목 속도 (몸통 길이/초), 저신뢰 프레임 제외, 3프레임 중앙값으로 튀는 값 완화
    w = kp[:, R_WR].copy(); w[sc[:, R_WR] < 0.3] = np.nan
    dt = np.diff(t); dt[dt <= 0] = np.nan
    v = np.linalg.norm(np.diff(w, axis=0), axis=1) / dt / torso
    v_s = pd.Series(v).rolling(3, center=True, min_periods=2).median().to_numpy()
    if np.all(np.isnan(v_s)):
        peak_v = peak_pos = np.nan
    else:
        i = int(np.nanargmax(v_s)); peak_v = v_s[i]; peak_pos = (i + 0.5) / len(v_s)
    raw_peak_v = np.nanmax(v) if np.any(~np.isnan(v)) else np.nan
    # 투수 박스 중심이 한 프레임에 박스 높이의 50% 이상 이동 = 추적 튐
    c = (box[:, :2] + box[:, 2:]) / 2; h = np.nanmedian(box[:, 3] - box[:, 1])
    jumps = int(np.nansum(np.linalg.norm(np.diff(c, axis=0), axis=1) > 0.5 * h))
    return dict(knee_range=knee_range / torso, wrist_peak_speed=peak_v, wrist_peak_pos=peak_pos,
                wrist_raw_max_speed=raw_peak_v / 1.0, bbox_jumps=jumps,
                wrist_lowconf_ratio=float((sc[:, R_WR] < 0.3).mean()), torso_px=torso)




def classify_clips(raw, output_csv):
    """success 표본의 fps별 분포를 기준으로 1차 분류합니다."""
    m = read_manifest(raw, profile="triage")
    source_metadata = m.copy()
    m = m[m.keypoint_file.notna()].copy()
    with ProcessPoolExecutor() as ex:
        f = pd.DataFrame(list(ex.map(motion_features, repeat(raw), m.keypoint_file, chunksize=50)), index=m.index)
    m = m.join(f)
    m["fps_group"] = np.where(m.fps < 45, 30, 60)
    m["kept_ratio"] = m.raw_frame_count / m.original_frame_count
    m["seg_start_frac"] = m.segment_start_frame / m.original_frame_count
    m["competitor_ratio"] = m.competitor_segment_quality_score / m.segment_quality_score

    # success 분포 기준값 (fps 그룹별)
    ref = m[m.status == "success"].groupby("fps_group")
    q = lambda col, p: m.fps_group.map(ref[col].quantile(p))
    knee_p1, knee_p5 = q("knee_range", .01), q("knee_range", .05)
    v_p1, v_p5, v_p995 = q("wrist_peak_speed", .01), q("wrist_peak_speed", .05), q("wrist_peak_speed", .995)

    rules_ex = {
        "no_leg_lift": m.knee_range < knee_p1,
        "no_arm_motion": m.wrist_peak_speed < v_p1,
        "no_wrist_data": m.wrist_peak_speed.isna(),
    }
    rules_sus = {
        "small_leg_lift": (m.knee_range < knee_p5) & ~rules_ex["no_leg_lift"],
        "slow_wrist(slowmo?)": (m.wrist_peak_speed < v_p5) & ~rules_ex["no_arm_motion"],
        "wrist_peak_at_edge": (m.wrist_peak_pos < .05) | (m.wrist_peak_pos > .95),
        "late_segment(replay?)": m.seg_start_frac > .4,
        "close_competitor": m.competitor_ratio >= .8,
        "scene_cut_inside": m.scene_cut_count > 0,
        "bbox_jump": m.bbox_jumps > 0,
        "wrist_speed_spike": m.wrist_peak_speed > v_p995,
    }
    flag = lambda rules: pd.DataFrame(rules).apply(lambda r: "|".join(r.index[r.values]), axis=1)
    m["exclude_flags"] = flag(rules_ex); m["suspect_flags"] = flag(rules_sus)
    m["n_suspect_flags"] = pd.DataFrame(rules_sus).sum(axis=1)
    m["triage"] = np.select([m.exclude_flags != "", m.suspect_flags != ""], ["exclude", "suspect"], "pass")
    m.loc[m.status == "success", "triage"] = "reference(success)"

    cols = ["video_id", "play_id", "date", "season", "pitch", "fps", "status", "triage",
            "exclude_flags", "suspect_flags", "n_suspect_flags",
            "knee_range", "wrist_peak_speed", "wrist_peak_pos", "wrist_raw_max_speed", "bbox_jumps",
            "wrist_lowconf_ratio", "seg_start_frac", "kept_ratio", "competitor_ratio", "scene_cut_count",
            "segment_duration_seconds", "raw_frame_count", "original_frame_count",
            "segment_start_frame", "segment_end_frame", "keypoint_file", "video_link"]
    order = {"exclude": 0, "suspect": 1, "pass": 2, "reference(success)": 3}
    out = m[cols].sort_values(["triage", "n_suspect_flags", "video_id"],
                              key=lambda s: s.map(order) if s.name == "triage" else (-s if s.name == "n_suspect_flags" else s))
    preserve_metadata(out, source_metadata).round(4).to_csv(output_csv, index=False)

    nr = m[m.status == "needs_review"]
    print(nr.triage.value_counts().to_string(), "\n")
    print("exclude:", pd.DataFrame(rules_ex)[m.status == "needs_review"].sum().to_string(), "\n")
    print("suspect:", pd.DataFrame(rules_sus)[m.status == "needs_review"].sum().to_string(), "\n")
    print(pd.crosstab(nr.season, nr.triage))
    print("\nthresholds:", ref[["knee_range", "wrist_peak_speed"]].quantile([.01, .05, .995]).round(2).to_string())
    print("\nsuccess clips that would be flagged by same rules:",
          ((pd.DataFrame(rules_ex).any(axis=1) | pd.DataFrame(rules_sus).any(axis=1))[m.status == "success"]).mean().round(3))




def view_features(raw, path):
    """투수 박스 위치·크기와 하체 관절의 신뢰도 지표를 계산합니다."""
    z = load_raw_pose(raw, path)
    b = z["pitcher_boxes_xyxy"].astype(float); sc = z["keypoint_scores"]; kp = z["keypoints_xy"].astype(float)
    cx = (b[:, 0] + b[:, 2]) / 2; cy = (b[:, 1] + b[:, 3]) / 2; h = b[:, 3] - b[:, 1]
    hip_y = (kp[:, 11, 1] + kp[:, 12, 1]) / 2
    ank_low = ((sc[:, 15] < 0.3) & (sc[:, 16] < 0.3)).mean()          # 양 발목 모두 저신뢰 프레임 비율
    knee_low = ((sc[:, 13] < 0.3) & (sc[:, 14] < 0.3)).mean()
    box_bottom_cut = np.mean(b[:, 3] > H_IMG - 3)                     # 박스 아래가 화면 끝에 닿음
    return dict(box_cx=np.nanmedian(cx), box_cy=np.nanmedian(cy), box_h=np.nanmedian(h),
                box_h_iqr=np.nanpercentile(h, 75) - np.nanpercentile(h, 25),
                hip_y_med=np.nanmedian(hip_y), both_ankles_low=ank_low, both_knees_low=knee_low,
                box_bottom_cut=box_bottom_cut, t_first=float(z["timestamps_sec"][0]),
                n_frames=len(z["timestamps_sec"]))



def calculate_metrics(raw, out):
    """영상별 화면·품질 지표를 CSV로 저장합니다."""
    m = read_manifest(raw)
    m = m[m.keypoint_file.notna()]
    with ProcessPoolExecutor() as ex:
        r = pd.DataFrame(list(ex.map(view_features, repeat(raw), m.keypoint_file, chunksize=40)), index=m.index)
    m[["video_id"]].join(r).to_csv(out, index=False)


def build_selection_table(metrics_csv, triage_csv, events_csv, out):
    """지표·분류·이벤트를 합쳐 같은 날짜 내 구도 편차를 계산합니다."""
    m = pd.read_csv(metrics_csv)
    t = pd.read_csv(triage_csv)[["video_id", "date", "season", "pitch", "fps", "status", "triage", "suspect_flags", "exclude_flags"]]
    e = pd.read_csv(events_csv)[["video_id", "detected", "usable", "d_onset_pkh_ms", "d_pkh_fs_ms", "d_fs_br_ms", "t_onset", "t_br"]]
    w = m.merge(t, on="video_id").merge(e, on="video_id", how="left")

    # 같은 경기(날짜) 영상들의 중앙값 대비 편차: 박스 중심 가로/세로(px), 박스 크기(log 비)
    g = w.groupby("date")
    w["box_cx_dev"] = w.box_cx - g.box_cx.transform("median")
    w["box_cy_dev"] = w.box_cy - g.box_cy.transform("median")
    w["logh_dev"] = np.log(w.box_h) - g.box_h.transform(lambda h: np.log(h).median())
    w["n_game"] = g.video_id.transform("size")
    w["total_ms"] = ((w.t_br - w.t_onset) * 1000).round(1)          # 동작 시작~릴리스 (슬로모션 판정)
    w.to_csv(out, index=False)


THR = dict(
    view_cx_px=100,      # (v2부터 미사용) 가로 위치 차이
    view_cy_px=40,       # 세로 위치 차이 (success p99 = 28px)
    view_logh=0.25,      # 박스 크기 log 차이 (≈28%) (success p99 = 0.14)
    min_game_n=5,        # 구도 비교에 필요한 경기당 최소 영상 수
    tiny_box_px=120,     # 박스 높이 중앙값 하한
    ankles_low=0.5,      # 양 발목 저신뢰 프레임 비율 상한 (하체 화면 밖)
    bottom_cut=0.3,      # 박스 아래가 화면 끝에 닿은 프레임 비율 상한
    slowmo_total_ms=2200 # 동작 시작~릴리스 총 시간 상한 (정상 p99 ≈ 1,770ms)
)



def assign_analysis_sets(samples, config):
    """품질 판정은 유지하고, 먼저 일치하는 설정 조건의 분석 세트에 배정합니다."""
    labels = pd.Series("other", index=samples.index)
    labels.loc[~samples.keep] = "excluded"
    remaining = samples.keep.copy()
    for rule in config["analysis_sets"]:
        match = remaining.copy()
        if rule["pitch_types"] is not None:
            match &= samples.pitch.isin(rule["pitch_types"])
        if rule["seasons"] is not None:
            match &= samples.season.isin(rule["seasons"])
        if rule["fps_group"] == "high":
            match &= samples.fps > 45
        elif rule["fps_group"] == "low":
            match &= ~(samples.fps > 45)
        labels.loc[match] = rule["name"]
        remaining &= ~match
    return labels


def select_samples(raw, work_csv, events_csv, outdir, config_path=None):
    """제외 기준을 적용하고 선별표·재추출 후보·검토 시트를 저장합니다."""
    config = load_analysis_config(config_path)
    m = read_manifest(raw, profile="selection")
    w = pd.read_csv(work_csv)
    s = m[["video_id", "play_id", "date", "season", "pitch", "fps", "status", "pose_quality_status",
           "error", "segment_start_frame", "competitor_segment_quality_score", "keypoint_file", "video_link"]] \
        .merge(w.drop(columns=["date", "season", "pitch", "fps", "status"]), on="video_id", how="left") \
        .merge(pd.read_csv(events_csv)[["video_id", "fail_reason"]], on="video_id", how="left")

    R = {}  # 제외 사유
    R["no_npz"] = s.keypoint_file.isna()
    R["low_arm_conf"] = s.pose_quality_status.eq("low_throwing_arm_confidence")
    R["no_motion"] = s.triage.eq("exclude")
    R["lower_body_out"] = (s.both_ankles_low > THR["ankles_low"]) | (s.box_bottom_cut > THR["bottom_cut"])
    R["tiny_box"] = s.box_h < THR["tiny_box_px"]
    ok_game = s.n_game >= THR["min_game_n"]
    # v2: 가로로만 밀린 경우(카메라 좌우 패닝)는 제외하지 않음. 세로 위치 또는 크기가 다를 때만 제외
    #     (확인: play-065602f8 가로 -111px·크기 동일 → 정상 화면 / play-556ce031 크기 0.45배 → 포수 쪽 화면)
    R["view_outlier"] = ok_game & ((s.box_cy_dev.abs() > THR["view_cy_px"]) |
                                   (s.logh_dev.abs() > THR["view_logh"]))
    R["slow_motion"] = s.total_ms > THR["slowmo_total_ms"]
    R = pd.DataFrame(R).fillna(False)

    s["exclude_reasons"] = R.apply(lambda r: "|".join(r.index[r.values]), axis=1)
    s["view_unverified"] = s.keypoint_file.notna() & ~ok_game.fillna(False)
    # 남은 품질 이슈(제외는 아니지만 다음 단계에서 처리)
    issues = pd.DataFrame({
        "scene_cut": s.suspect_flags.fillna("").str.contains("scene_cut"),
        "bbox_jump": s.suspect_flags.fillna("").str.contains("bbox_jump"),
        "wrist_spike": s.suspect_flags.fillna("").str.contains("spike"),
        "close_competitor": s.suspect_flags.fillna("").str.contains("close_competitor"),
        "late_segment": s.suspect_flags.fillna("").str.contains("late_segment"),
    })
    s["carry_flags"] = issues.apply(lambda r: "|".join(r.index[r.values]), axis=1)
    s["keep"] = s.exclude_reasons.eq("")

    # 검토표를 작성할 수 없는 경우 CSV 저장·임의 축소 추출 전에 중단합니다.
    kept = s[s.keep]
    require_sample_counts("표본 선별", [("품질 기준을 통과한 유지 투구", len(kept), 1, "개")])
    require_sample_counts("수작업 검토표 구성", [
        ("유지 투구 중 추가 품질 표시가 있는 그룹", int((kept.carry_flags != "").sum()), 20, "개"),
        ("유지 투구 중 추가 품질 표시가 없는 그룹", int((kept.carry_flags == "").sum()), 20, "개"),
    ])

    # 품질 유지·제외 기준과 분석 목적별 세트 배정 조건을 분리합니다.
    s["analysis_set"] = assign_analysis_sets(s, config)

    cols = ["video_id", "play_id", "date", "season", "pitch", "fps", "status", "keep", "analysis_set",
            "exclude_reasons", "carry_flags", "view_unverified", "triage", "suspect_flags",
            "box_cx", "box_cy", "box_h", "box_cx_dev", "box_cy_dev", "logh_dev", "n_game",
            "both_ankles_low", "box_bottom_cut", "total_ms", "t_first", "keypoint_file", "video_link"]
    preserve_metadata(s[cols], m).to_csv(f"{outdir}/s1_selection.csv", index=False)

    # 재추출 후보
    re = []
    pts = s.error.fillna("").str.contains("PTS")
    re.append(s[pts].assign(reextract_reason="PTS 순서 오류: 재정렬 후 재추출"))
    trimmed = s.segment_start_frame.fillna(0).gt(0) & s.fail_reason.isin(["no_leg_lift", "onset_not_in_clip"])
    re.append(s[trimmed].assign(reextract_reason="파이프라인이 앞부분을 잘라 동작 시작 누락: 구간 앞으로 확장"))
    alt = R.view_outlier & s.competitor_segment_quality_score.notna()
    re.append(s[alt].assign(reextract_reason="다른 시점 구간 선택 추정: 경쟁 구간으로 재추출"))
    re = pd.concat(re)[["video_id", "date", "season", "pitch", "reextract_reason", "segment_start_frame", "video_link"]]
    re.to_csv(f"{outdir}/s1_reextract.csv", index=False)

    # 수작업 검증 시트: 사유별 최대 20개 + 유지 영상 40개
    rng = 0; parts = []
    for r in R.columns.drop(["no_npz", "low_arm_conf"]):
        sub = s[R[r] & s.keypoint_file.notna()]
        parts.append(sub.sample(min(20, len(sub)), random_state=rng).assign(check_group="excluded:" + r))
    kept = s[s.keep]
    parts.append(kept[kept.carry_flags != ""].sample(20, random_state=rng).assign(check_group="kept_with_flags"))
    parts.append(kept[kept.carry_flags == ""].sample(20, random_state=rng).assign(check_group="kept_clean"))
    rv = pd.concat(parts).drop_duplicates("video_id")
    rv = rv[["check_group", "video_id", "date", "season", "exclude_reasons", "carry_flags", "t_first", "video_link"]]
    for c in ["판정_투수뒤쪽시점(Y/N)", "판정_투구동작전체포함(Y/N)", "판정_리플레이/슬로모션(Y/N)", "판정_결정이맞음(Y/N)", "메모"]:
        rv[c] = ""
    rv.to_csv(f"{outdir}/s1_review_sheet.csv", index=False, encoding="utf-8-sig")

    # 요약
    print("전체", len(s), "| 유지", s.keep.sum(), "| 제외", (~s.keep).sum())
    print("\n[제외 사유별 (중복 포함)]"); print(R.sum().to_string())
    print("\n[사유 단독으로만 제외된 수]"); one = R[R.sum(1) == 1]; print(one.sum().to_string())
    print("\n[분석 세트]"); print(s.analysis_set.value_counts().to_string())
    print("\n[세트 x 구종]"); print(pd.crosstab(s.analysis_set, s.pitch).to_string())
    print("\n구도 미검증(경기당 영상<5) 유지 영상:", (s.keep & s.view_unverified).sum())
    print("유지 영상 중 다음 단계 처리 플래그:", (s.keep & (s.carry_flags != "")).sum())
    print("재추출 후보:", re.reextract_reason.value_counts().to_string())
    print("검증 시트:", len(rv), rv.check_group.value_counts().to_string())



def main():
    """요청한 선별 단계 하나를 실행합니다."""
    parser = argparse.ArgumentParser(description="투구 표본 선별 — 기존 기준과 CSV 형식 유지")
    commands = parser.add_subparsers(dest="step", required=True, title="실행 단계")
    for name, description in [("triage", "다리·팔 동작 기반 1차 분류"),
                              ("metrics", "화면 구도·품질 지표 계산")]:
        sub = commands.add_parser(name, help=description)
        sub.add_argument("raw", help="원시 자료 폴더 또는 manifest CSV")
        sub.add_argument("out", help="저장할 CSV 경로")
    sub = commands.add_parser("build", help="지표와 예비 이벤트 결합")
    sub.add_argument("metrics_csv")
    sub.add_argument("triage_csv")
    sub.add_argument("events_csv")
    sub.add_argument("out")
    sub = commands.add_parser("select", help="최종 표본 선별")
    sub.add_argument("raw")
    sub.add_argument("work_csv")
    sub.add_argument("events_csv")
    sub.add_argument("outdir")
    sub.add_argument("--config", help="분석 세트 JSON 설정 (기본: 코드 옆 analysis_config.json)")
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if args.step == "triage":
            classify_clips(args.raw, args.out)
        elif args.step == "metrics":
            calculate_metrics(args.raw, args.out)
        elif args.step == "build":
            build_selection_table(args.metrics_csv, args.triage_csv, args.events_csv, args.out)
        else:
            select_samples(args.raw, args.work_csv, args.events_csv, args.outdir, config_path=args.config)


if __name__ == "__main__":
    main()
