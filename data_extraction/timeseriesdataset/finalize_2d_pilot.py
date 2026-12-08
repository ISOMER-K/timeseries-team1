"""Build review artifacts and evidence reports for a completed 2D pilot run."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .pilot_validation import (
    build_annotation_rows,
    compare_pose_payloads,
    render_qc_viewer,
    source_time_origin_from_detection_payload,
    write_parquet,
)
from .qc_scorecard import evaluate_keypoint_ground_truth, merge_review_annotations, score_pilot_qc


def _payload(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _scalar(payload: dict[str, Any], name: str, default: Any = None) -> Any:
    value = payload.get(name)
    if value is None:
        return default
    array = np.asarray(value)
    return array.item() if array.ndim == 0 else array.tolist()


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _load_annotation_export(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("annotations"), list):
        payload = payload["annotations"]
    rows = payload if isinstance(payload, list) else [payload]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Annotation export must contain JSON objects: {path}")
    return rows


def _catalog_rows_from_extract_manifest(
    pitch_rows: list[dict[str, Any]],
    asset_rows: list[dict[str, Any]],
    extraction_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join extracted IDs back to v2 catalog rows without guessing identity."""
    pitches = {str(row.get("pitch_uid")): dict(row) for row in pitch_rows if row.get("pitch_uid")}
    assets = {str(row.get("video_asset_id")): dict(row) for row in asset_rows if row.get("video_asset_id")}
    selected: dict[str, dict[str, Any]] = {}
    for extraction in extraction_rows:
        row = dict(extraction)
        video_id = str(row.get("video_id") or "").strip()
        asset_id = str(row.get("video_asset_id") or "").strip()
        pitch_uid = str(row.get("pitch_uid") or "").strip()
        if not video_id or not asset_id or not pitch_uid:
            continue
        asset = assets.get(asset_id)
        pitch = pitches.get(pitch_uid)
        if asset is None or pitch is None or str(asset.get("pitch_uid") or "") != pitch_uid:
            raise ValueError(f"Extraction manifest/catalog identity conflict for video {video_id}.")
        combined = {**pitch, **asset, **row}
        combined["video_id"] = video_id
        combined["video_asset_id"] = asset_id
        combined["pitch_uid"] = pitch_uid
        combined["pitcher_hand"] = str(combined.get("p_throws") or "unknown").upper()
        combined["pitch_type"] = str(combined.get("pitch_type") or combined.get("pitch_type_normalized") or combined.get("pitch_type_raw") or "unknown").upper()
        combined["source_url"] = combined.get("source_url") or combined.get("video_link") or combined.get("resolved_video_url")
        previous = selected.get(video_id)
        if previous is not None and (
            previous.get("video_asset_id") != asset_id or previous.get("pitch_uid") != pitch_uid
        ):
            raise ValueError(f"Duplicate extraction video ID has conflicting catalog identity: {video_id}.")
        selected.setdefault(video_id, combined)
    return list(selected.values())


def _reproducibility_metrics(comparison_rows: list[dict[str, Any]]) -> dict[str, Any]:
    comparisons = [item for group in comparison_rows for item in group.get("comparisons", [])]
    if not comparisons:
        return {
            "comparison_count": 0,
            "structural_frame_provenance_ratio": None,
            "confident_body_joint_within_1px_ratio": None,
            "combined_ratio": None,
        }
    required_exact_fields = (
        "frame_indices", "pts", "time_base_num", "time_base_den",
        "segment_start_frame", "segment_end_frame", "original_frame_count",
    )
    structurally_exact = sum(
        all(item.get("exact_fields", {}).get(field) is True for field in required_exact_fields)
        for item in comparisons
    )
    eligible_joints = 0
    within_one_pixel = 0.0
    for item in comparisons:
        parity = item.get("usable_body_joint_parity", {})
        count = int(parity.get("eligible_joint_count") or 0)
        ratio = parity.get("within_tolerance_ratio")
        if count > 0 and ratio is not None:
            eligible_joints += count
            within_one_pixel += count * float(ratio)
    structural_ratio = structurally_exact / len(comparisons)
    coordinate_ratio = within_one_pixel / eligible_joints if eligible_joints else None
    combined = structural_ratio * coordinate_ratio if coordinate_ratio is not None else None
    return {
        "comparison_count": len(comparisons),
        "structurally_exact_count": structurally_exact,
        "structural_frame_provenance_ratio": structural_ratio,
        "eligible_confident_body_joint_count": eligible_joints,
        "confident_body_joint_within_1px_ratio": coordinate_ratio,
        "combined_ratio": combined,
    }


def finalize(
    pilot_root: Path,
    benchmark_root: Path,
    *,
    import_annotation_json: list[Path] | None = None,
    pose_accuracy_threshold: float | None = None,
    catalog_root: Path | None = None,
    raw_root: Path | None = None,
    video_cache_dir: Path | None = None,
    evaluation_split: str = "development",
) -> dict[str, Any]:
    if evaluation_split not in {"development", "held_out"}:
        raise ValueError("evaluation_split must be development or held_out.")
    catalog_root = catalog_root or pilot_root
    canonical = raw_root or benchmark_root / "optimized_1" / "raw"
    pose_dir = canonical / "keypoints"
    extraction_manifest = canonical / "manifest.csv"
    extraction_rows = list(csv.DictReader(extraction_manifest.open(encoding="utf-8-sig", newline=""))) if extraction_manifest.is_file() else []
    pilot_manifest = pilot_root / "pilot_video_manifest.parquet"
    if pilot_manifest.is_file():
        catalog_rows = pq.read_table(pilot_manifest).to_pylist()
    else:
        pitches_path = catalog_root / "catalog" / "pitches.parquet"
        assets_path = catalog_root / "catalog" / "video_assets.parquet"
        if not pitches_path.is_file() or not assets_path.is_file() or not extraction_rows:
            raise FileNotFoundError(
                "Need pilot_video_manifest.parquet or v2 catalog Parquet files plus an extraction manifest."
            )
        catalog_rows = _catalog_rows_from_extract_manifest(
            pq.read_table(pitches_path).to_pylist(),
            pq.read_table(assets_path).to_pylist(),
            extraction_rows,
        )
    raw_payloads: dict[str, dict[str, Any]] = {}
    pose_files: dict[str, Path] = {}
    for path in sorted(pose_dir.glob("*.npz")):
        payload = _payload(path)
        video_id = str(_scalar(payload, "video_id", path.stem))
        raw_payloads[video_id] = payload
        pose_files[video_id] = path

    annotations = build_annotation_rows(catalog_rows, extraction_rows=extraction_rows, raw_payloads=raw_payloads)
    for row in annotations:
        row["evaluation_split"] = evaluation_split
    annotations_path = pilot_root / "pilot_qc_annotations.parquet"
    if annotations_path.is_file():
        prior_reviews = pq.read_table(annotations_path).to_pylist()
        annotations = merge_review_annotations(annotations, prior_reviews)
    for export_path in import_annotation_json or []:
        annotations = merge_review_annotations(annotations, _load_annotation_export(export_path))
    for row in annotations:
        video_id = str(row.get("video_id") or "")
        raw = raw_payloads.get(video_id)
        ground_truth = row.get("keypoint_ground_truth") or []
        if raw is not None and ground_truth:
            row["keypoint_accuracy_metrics"] = evaluate_keypoint_ground_truth(raw, ground_truth)
        else:
            row["keypoint_accuracy_metrics"] = evaluate_keypoint_ground_truth(raw or {}, [])

    viewer_clips = []
    for row in catalog_rows:
        video_id = str(row["video_id"])
        raw = raw_payloads.get(video_id)
        if raw is None:
            continue
        trace_path = canonical / "detections" / f"{video_id}.npz"
        source_time_origin = None
        source_time_origin_source = "unknown"
        if trace_path.is_file():
            try:
                with np.load(trace_path, allow_pickle=False) as trace:
                    source_time_origin = source_time_origin_from_detection_payload(
                        {"frame_indices": trace["frame_indices"], "timestamps_sec": trace["timestamps_sec"]}
                    )
                if source_time_origin is not None:
                    source_time_origin_source = "detection_trace_source_frame_0"
            except (OSError, KeyError, ValueError):
                source_time_origin = None
        if source_time_origin is None:
            raw_frames = np.asarray(raw.get("frame_indices", []))
            raw_times = np.asarray(raw.get("timestamps_sec", []), dtype=np.float64)
            if (raw_frames.ndim == 1 and raw_times.shape == raw_frames.shape and len(raw_frames)
                    and int(raw_frames[0]) == 0 and np.isfinite(raw_times[0])):
                source_time_origin = float(raw_times[0])
                source_time_origin_source = "raw_pose_source_frame_0"
        clip = {
            "video_asset_id": row.get("video_asset_id"),
            "video_id": video_id,
            "pitch_uid": row.get("pitch_uid"),
            "pitcher": row.get("pitcher") or _scalar(raw, "pitcher", "unknown"),
            "pitcher_hand": row.get("pitcher_hand") or "unknown",
            "pitch_type": row.get("pitch_type") or "unknown",
            "season": row.get("season") or "unknown",
            "video_src": os.path.relpath(
                (video_cache_dir or pilot_root / "video_cache") / f"{video_id}.mp4",
                start=pilot_root / "qc_viewer",
            ),
            "frame_indices": _json_value(raw["frame_indices"]),
            "timestamps_sec": _json_value(raw["timestamps_sec"]),
            "source_time_origin_sec": source_time_origin,
            "source_time_origin_source": source_time_origin_source,
            "pts": _json_value(raw["pts"]),
            "keypoints_xy": _json_value(raw["keypoints_xy"]),
            "keypoint_scores": _json_value(raw["keypoint_scores"]),
            "pitcher_boxes_xyxy": _json_value(raw["pitcher_boxes_xyxy"]),
            "detector_confidence": _json_value(raw["detector_confidence"]),
            "scene_cut_score": _json_value(raw["scene_cut_score"]),
            "fps": _scalar(raw, "original_fps"),
            "source_frame_count": _scalar(raw, "original_frame_count"),
            "segment_start_frame": _scalar(raw, "segment_start_frame"),
            "segment_end_frame": _scalar(raw, "segment_end_frame"),
            "pose_quality_status": _scalar(raw, "pose_quality_status", "unknown"),
            "annotation": next((item for item in annotations if item.get("video_id") == video_id), None),
        }
        viewer_clips.append(clip)
    render_qc_viewer(pilot_root / "qc_viewer" / "index.html", viewer_clips)

    results_path = pilot_root / "pilot_benchmark_results.csv"
    benchmark_rows = list(csv.DictReader(results_path.open(encoding="utf-8", newline=""))) if results_path.exists() else []
    for row in benchmark_rows:
        for key in row:
            if key in {"mode", "run_name", "run_status", "output_root", "gpu_name", "detector_model_revision", "vitpose_model_revision"}:
                continue
            try:
                row[key] = float(row[key]) if row[key] else None
            except (TypeError, ValueError):
                pass

    comparison_rows = []
    pairs = (
        ("cross_mode", "legacy_1", "optimized_1"),
        ("cross_mode", "legacy_2", "optimized_2"),
        ("cross_mode", "legacy_3", "optimized_3"),
        ("legacy_repeat", "legacy_1", "legacy_2"),
        ("legacy_repeat", "legacy_2", "legacy_3"),
        ("optimized_repeat", "optimized_1", "optimized_2"),
        ("optimized_repeat", "optimized_2", "optimized_3"),
    )
    for comparison_kind, legacy_name, optimized_name in pairs:
        legacy_dir = benchmark_root / legacy_name / "raw" / "keypoints"
        optimized_dir = benchmark_root / optimized_name / "raw" / "keypoints"
        legacy_files = {p.stem: p for p in legacy_dir.glob("*.npz")}
        optimized_files = {p.stem: p for p in optimized_dir.glob("*.npz")}
        ids = sorted(legacy_files.keys() & optimized_files.keys())
        per_clip = []
        for clip_id in ids:
            per_clip.append({"clip_id": clip_id, **compare_pose_payloads(_payload(legacy_files[clip_id]), _payload(optimized_files[clip_id]))})
        pose_stats = [item["usable_body_joint_parity"] for item in per_clip]
        eligible_total = sum(item["eligible_joint_count"] for item in pose_stats)
        within_px_total = sum(
            item["eligible_joint_count"] * item["within_tolerance_ratio"]
            for item in pose_stats if item["within_tolerance_ratio"] is not None
        )
        comparison_rows.append({
            "comparison_kind": comparison_kind,
            "legacy_run": legacy_name,
            "optimized_run": optimized_name,
            "legacy_npz_count": len(legacy_files),
            "optimized_npz_count": len(optimized_files),
            "matched_clip_count": len(ids),
            "strict_raw_equivalent_clip_count": sum(item["equivalent"] for item in per_clip),
            "confident_in_frame_body_joint_count": eligible_total,
            "confident_body_joints_within_1px_ratio": within_px_total / eligible_total if eligible_total else None,
            "confidence_threshold_disagreement_count": sum(item["confidence_threshold_disagreement_count"] for item in pose_stats),
            "median_clip_p95_body_joint_error_px": statistics.median(item["p95_coordinate_error_px"] for item in pose_stats if item["p95_coordinate_error_px"] is not None) if any(item["p95_coordinate_error_px"] is not None for item in pose_stats) else None,
            "comparisons": per_clip,
        })
    (pilot_root / "legacy_optimized_parity.json").write_text(json.dumps(comparison_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    benchmark_summary = {}
    for mode in ("legacy", "optimized"):
        completed = [row for row in benchmark_rows if row.get("mode") == mode and row.get("run_status") == "completed"]
        benchmark_summary[mode] = {
            "runs_completed": len(completed),
            "median_wall_seconds": statistics.median(row["wall_seconds_end_to_end"] for row in completed) if completed else None,
            "median_profiled_wall_seconds": statistics.median(row["profiled_wall_seconds_after_model_load"] for row in completed if row.get("profiled_wall_seconds_after_model_load") is not None) if any(row.get("profiled_wall_seconds_after_model_load") is not None for row in completed) else None,
            "median_videos_per_minute": statistics.median(row["videos_per_min_end_to_end"] for row in completed) if completed else None,
            "median_source_fps": statistics.median(row["source_fps_end_to_end"] for row in completed) if completed else None,
        }
    legacy_wall = benchmark_summary["legacy"]["median_wall_seconds"]
    optimized_wall = benchmark_summary["optimized"]["median_wall_seconds"]
    benchmark_summary["optimized_wall_speedup_ratio"] = legacy_wall / optimized_wall if legacy_wall and optimized_wall else None

    statuses: dict[str, int] = {}
    reasons: dict[str, int] = {}
    for row in annotations:
        status = str(row.get("qc_status") or "unknown")
        statuses[status] = statuses.get(status, 0) + 1
        for reason in row.get("automated_review_reasons") or []:
            reasons[reason] = reasons.get(reason, 0) + 1
    hand_counts: dict[str, int] = {}
    type_counts: dict[str, int] = {}
    season_counts: dict[str, int] = {}
    camera_view_counts: dict[str, int] = {}
    for row in catalog_rows:
        for counts, key, fallback in (
            (hand_counts, "pitcher_hand", "unknown"),
            (type_counts, "pitch_type", "unknown"),
            (season_counts, "season", "unknown"),
            (camera_view_counts, "camera_view_source", "unknown"),
        ):
            value = str(row.get(key) or fallback)
            counts[value] = counts.get(value, 0) + 1
    raw_pose_frames = sum(int(np.asarray(payload.get("keypoints_xy", [])).shape[0]) for payload in raw_payloads.values())
    confidence_values = [np.asarray(payload["keypoint_scores"], dtype=np.float64).reshape(-1) for payload in raw_payloads.values() if "keypoint_scores" in payload]
    mean_pose_confidence = float(np.concatenate(confidence_values).mean()) if confidence_values else None

    reproducibility_summary = _reproducibility_metrics(comparison_rows)
    reproducibility_ratio = reproducibility_summary["combined_ratio"]
    scorecard = score_pilot_qc(
        annotations,
        reproducibility_ratio=reproducibility_ratio,
        pose_accuracy_threshold=pose_accuracy_threshold,
    )
    write_parquet(annotations_path, annotations)
    (pilot_root / "pilot_qc_scorecard.json").write_text(json.dumps(scorecard, ensure_ascii=False, indent=2), encoding="utf-8")

    report_summary = {
        "sample_count": len(catalog_rows),
        "pose_npz_count": len(raw_payloads),
        "raw_pose_frame_count": raw_pose_frames,
        "mean_pose_confidence": mean_pose_confidence,
        "viewer_clip_count": len(viewer_clips),
        "verified_video_cache_count": sum(row.get("status") == "verified" and row.get("sidecar_sha256_valid") and row.get("pts_valid") for row in catalog_rows),
        "qc_status_counts": statuses,
        "qc_reason_counts": dict(sorted(reasons.items())),
        "pitcher_hand_counts": hand_counts,
        "pitch_type_counts": type_counts,
        "season_counts": season_counts,
        "camera_view_source_counts": camera_view_counts,
        "benchmark_rows": benchmark_rows,
        "benchmark_summary": benchmark_summary,
        "parity": comparison_rows,
        "qc_scorecard": scorecard,
        "reproducibility_metrics": reproducibility_summary,
    }
    (pilot_root / "pilot_summary.json").write_text(json.dumps(report_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report_lines = [
        "# MLB 2D Pose Pilot — 검증 보고서",
        "",
        "> 범위: MLB 2D COCO-17 시계열 Pose만 포함. 모든 3D Reconstruction 작업은 제외.",
        "",
        "## 실제 영상 표본 및 캐시",
        "",
        f"- 선택 영상: {len(catalog_rows)}개 (고유 video asset 기준, 최대 20개).",
        f"- 완전 디코딩·PTS·SHA-256 sidecar 검증을 통과한 캐시: {report_summary['verified_video_cache_count']}/{len(catalog_rows)}.",
        f"- 투수 좌우: `{json.dumps(hand_counts, ensure_ascii=False, sort_keys=True)}`.",
        f"- 구종 코드: `{json.dumps(type_counts, ensure_ascii=False, sort_keys=True)}`.",
        f"- 시즌: `{json.dumps(season_counts, ensure_ascii=False, sort_keys=True)}`.",
        f"- 카메라 뷰 출처: `{json.dumps(camera_view_counts, ensure_ascii=False, sort_keys=True)}`; unknown은 사람의 시각 확인 전 유지.",
        f"- Raw COCO-17 프레임: {raw_pose_frames:,}개, 전체 keypoint 평균 confidence {mean_pose_confidence:.4f}." if mean_pose_confidence is not None else f"- Raw COCO-17 프레임: {raw_pose_frames:,}개; confidence 산출 불가.",
        "- 선택은 카탈로그 기반, 고정 seed 2026이며, 영상은 공식 Baseball Savant MP4 소스에서 캐시함.",
        "",
        "## GPU 벤치마크",
        "",
        "| Run | Mode | 성공/전체 | 경과시간(s) | 영상/min | 원본 FPS | GPU 사용률 평균 | VRAM 피크 MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in benchmark_rows:
        fmt = lambda value: "—" if value is None else f"{value:.2f}"
        report_lines.append(
            f"| {row.get('run_name')} | {row.get('mode')} | {int(row.get('successful_videos') or 0)}/{int(row.get('videos') or 0)} | "
            f"{fmt(row.get('wall_seconds_end_to_end'))} | {fmt(row.get('videos_per_min_end_to_end'))} | {fmt(row.get('source_fps_end_to_end'))} | "
            f"{fmt(row.get('gpu_util_avg_pct'))} | {fmt(row.get('gpu_mem_peak_mib'))} |"
        )
    report_lines.extend(["", "## Legacy / Optimized 2D 결과 대조", ""])
    for pair in comparison_rows:
        ratio = pair["confident_body_joints_within_1px_ratio"]
        ratio_text = f"{100 * ratio:.3f}%" if ratio is not None else "계산 불가"
        report_lines.append(
            f"- {pair['comparison_kind']} {pair['legacy_run']} ↔ {pair['optimized_run']}: 공통 {pair['matched_clip_count']}개, "
            f"전체 Raw 배열 1e-3 엄격동등 {pair['strict_raw_equivalent_clip_count']}개, "
            f"confidence≥0.30·화면 내 어깨/팔꿈치/손목/골반/무릎/발목 좌표 중 1px 이내 {ratio_text} "
            f"({pair['confident_in_frame_body_joint_count']:,}개 관절 위치), threshold 불일치 {pair['confidence_threshold_disagreement_count']}개."
        )
    speedup = benchmark_summary["optimized_wall_speedup_ratio"]
    format_seconds = lambda value: "—" if value is None else f"{value:.2f}"
    report_lines.extend([
        "",
        f"- 3회 반복 완료 기준 중앙값: Legacy {format_seconds(benchmark_summary['legacy']['median_wall_seconds'])}초, Optimized {format_seconds(benchmark_summary['optimized']['median_wall_seconds'])}초.",
        f"- End-to-end 처리 시간 기준 Optimized/Legacy 속도 비율: {speedup:.3f}x." if speedup is not None else "- 속도 비율: 완료된 3회 반복이 없어 계산하지 않음.",
    ])
    report_lines.extend([
        "",
        "대조 필드: frame index, PTS/timebase, release segment 경계, source frame count는 정확 비교함. 전체 Raw 좌표·confidence·bbox·detector 값의 1e-3 비교는 원본 수치 변화 탐지용이며, 신뢰할 수 있는 Pose 합의율과 분리함. 최적화는 원본 COCO-17 좌표를 수정하거나 필터링하지 않음.",
        "",
        "## QC 결과 및 안전 판단",
        "",
        f"- 프로젝트 기준 점수: {scorecard['process_score']:.3f}/100 (`{scorecard['score_kind']}`); 90+ 근거 충족: `{scorecard['supports_90_plus_readiness_claim']}`.",
        f"- 독립 held-out 클립 성공: {scorecard['held_out']['success_count']}/{scorecard['held_out']['adjudicated_count']}; exact one-sided 95% lower bound: {scorecard['held_out']['one_sided_95_lower_bound']!r}; 90% 신뢰 하한 충족: `{scorecard['held_out']['supports_90_percent_claim']}`.",
        f"- QC annotation은 development={sum(row.get('evaluation_split') == 'development' for row in annotations)}, held-out={sum(row.get('evaluation_split') == 'held_out' for row in annotations)}, 미검토={scorecard['unreviewed_count']}개.",
        "- 점수는 공개된 COCO AP/OKS 벤치마크 점수가 아니라 아래 프로젝트 증거 루브릭이다. 수동 시각 판정과 landmark reference PCK는 별도로 보며, confidence/반복 실행 일치율을 landmark 정확도로 해석하지 않는다.",
        "",
        f"- QC pass/review/reject: pass={statuses.get('pass', 0)}, review={statuses.get('review', 0)}, reject={statuses.get('reject', 0)}; 사람 검토 완료={scorecard['reviewed_count']}/{len(annotations)}.",
        f"- 자동 검토 사유 집계: `{json.dumps(dict(sorted(reasons.items())), ensure_ascii=False, sort_keys=True)}`.",
        f"- 자동 camera-cut 후보가 포함된 영상: {reasons.get('pose_qc:scene_cut_detected', 0)}개; 모호하거나 수동 장면 선택이 필요한 영상: {reasons.get('ambiguous_or_manual_segment_selection', 0)}개; 연속 유효 Pose 비율 기준 review: {reasons.get('pose_qc:low_contiguous_valid_ratio', 0)}개.",
        "- 투수 신원, 선택된 사람 연결, 좌우 관절 대응, 카메라 컷 경계, 투구 동작 전체 포함 여부는 영상과 Skeleton Overlay를 사람이 확인해야 하므로 미검토 상태를 유지함.",
        (
            "- **대규모 추출 판단: GO.** 프로젝트 90+ 증거 점수와 독립 표본 hard gate를 충족함."
            if scorecard["supports_90_plus_readiness_claim"]
            else "- **대규모 추출 판단: NO-GO.** 프로젝트 90+ 증거 점수 또는 독립 표본 hard gate가 아직 충족되지 않음. 자동 Confidence와 실행 간 반복성만으로 실제 landmark 정확성을 대신할 수 없음."
        ),
        "",
        "## 재현 정보",
        "",
        "- GPU: NVIDIA GeForce RTX 5070 Ti 16 GB; CUDA 12.8; PyTorch 2.9.0+cu128.",
        "- Python 3.11 원격 inference env `/home/dlckdals/miniconda3/envs/tsp`; local tests use `./ts_env` (Python 3.12).",
        "- 모델 revisions: RT-DETR `457857cec8ac28ddede40ecee9eed2beca321af8`; ViTPose `a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45`.",
        "- 각 모드 20개 동일 캐시 영상, 3회 반복, seed 2026, 모델 캐시 오프라인, 매 run 독립 output root.",
        "- 실제 benchmark 실행 명령 (각 run에서 `PICKLEBOT_EXTRACTION_MODE`를 `legacy` 또는 `optimized`로 바꾸고 output root를 분리):",
        "```bash",
        "cd /tmp/timeseriesdataset_pilot_src_6c2f",
        "PYTHONPATH=\"$PWD\" TIMESERIESDATASET_OUTPUT_ROOT=<independent-run-root> PICKLEBOT_EXTRACTION_MODE=legacy \\",
        "PICKLEBOT_VIDEO_CACHE_DIR=/home/dlckdals/timeseriesproject/timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031/video_cache \\",
        "PICKLEBOT_KEEP_VIDEO_CACHE=1 PICKLEBOT_REQUIRE_CACHED_VIDEO=1 PICKLEBOT_FORCE_REPROCESS=1 \\",
        "PICKLEBOT_CUDA_EVENT_PROFILING=1 PICKLEBOT_DOWNLOAD_WORKERS=4 PICKLEBOT_DOWNLOAD_AHEAD=4 \\",
        "PICKLEBOT_DETECTOR_REVISION=457857cec8ac28ddede40ecee9eed2beca321af8 \\",
        "PICKLEBOT_VITPOSE_REVISION=a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45 \\",
        "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \\",
        "/home/dlckdals/miniconda3/envs/tsp/bin/python -u -m timeseriesdataset.v2 extract --dataset-root <independent-run-root> --sample-limit 20 --seed 2026",
        "```",
        "- 초기 잘못된 import 경로의 run은 유효 측정에서 제외했고, 원격 작업 경로의 별도 `benchmarks/legacy_1` 및 `benchmarks/optimized_1` 폴더에 격리함. 이 두 실행은 이 보고서의 `benchmarks/verified` 결과에 포함하지 않음.",
        "- 수동 판정은 실행하지 않았으며, annotation은 reviewer 미지정·unreviewed로 저장.",
        "",
    ])
    (pilot_root / "pilot_validation_final_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    (pilot_root / "pilot_benchmark_report.md").write_text("\n".join(report_lines[:report_lines.index("## QC 결과 및 안전 판단")]) + "\n", encoding="utf-8")
    return report_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--catalog-root", type=Path, help="Optional v2 catalog root for validation runs larger than the original pilot manifest")
    parser.add_argument("--raw-root", type=Path, help="Raw extraction root containing manifest.csv, keypoints/ and detections/")
    parser.add_argument("--video-cache-dir", type=Path, help="Video cache directory used by the QC Viewer")
    parser.add_argument("--evaluation-split", choices=("development", "held_out"), default="development")
    parser.add_argument(
        "--import-annotation-json", type=Path, action="append", default=[],
        help="Import one viewer JSON export (repeat for multiple exports). Existing matching annotations are preserved.",
    )
    parser.add_argument(
        "--pose-accuracy-threshold", type=float, default=None,
        help="Calibrated PCK threshold for the project readiness rubric; omit until independently calibrated.",
    )
    args = parser.parse_args()
    print(json.dumps(finalize(
        args.pilot_root,
        args.benchmark_root,
        import_annotation_json=args.import_annotation_json,
        pose_accuracy_threshold=args.pose_accuracy_threshold,
        catalog_root=args.catalog_root,
        raw_root=args.raw_root,
        video_cache_dir=args.video_cache_dir,
        evaluation_split=args.evaluation_split,
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
