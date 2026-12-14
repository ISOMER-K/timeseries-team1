"""On-demand QC from local cached video and immutable saved inference outputs.

Examples::

    python -m timeseriesdataset.qc_review --dataset-root DATASET --list-review
    python -m timeseriesdataset.qc_review --dataset-root DATASET --video-id ID --output NEW_DIR --images

No models, CUDA, downloads, or extraction entry points are imported or called.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .inference_runtime import draw_qc_frame
from .pilot_validation import render_qc_viewer, source_time_origin_from_detection_payload
from .raw_dataset_support import (
    SourceVideoReader, source_file_provenance, validate_detection_payload, validate_raw_payload,
)


def review_queue(dataset_root):
    """Read the durable extraction manifest as a queue; never rewrite QC state."""
    with (Path(dataset_root) / "raw/manifest.csv").open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle)
                if row.get("status") in {"needs_review", "failed"}
                or row.get("qc_decision") in {"review", "reject"}]


def _load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def _scalar(payload, name, default=None):
    return np.asarray(payload[name]).item() if name in payload else default


def _snapshots(video, raw, trace):
    positions = sorted({round((len(raw["frame_indices"]) - 1) * fraction) for fraction in (.2, .5, .8)})
    wanted = {int(raw["frame_indices"][pos]): pos for pos in positions}
    reader = SourceVideoReader(video)
    frames = {}
    try:
        reader.__enter__()
        for packet in reader.iter_segment(min(wanted), max(wanted), trace["pts"], force_sequential=True):
            index = int(packet["frame_index"])
            if index not in wanted:
                continue
            pos = wanted[index]
            if (int(packet["pts"]) != int(raw["pts"][pos])
                    or (packet["time_base_num"], packet["time_base_den"])
                    != (_scalar(raw, "time_base_num"), _scalar(raw, "time_base_den"))):
                raise ValueError(f"Cached video PTS mismatch at source frame {index}; review required")
            image = np.asarray(packet["frame_bgr"])
            if image.shape[:2] != tuple(raw["resolution"])[::-1]:
                raise ValueError("Cached frame resolution does not match saved coordinates")
            frames[index] = image
    finally:
        reader.close()
    if set(frames) != set(wanted):
        raise ValueError("Cached video did not provide every requested QC frame")
    return wanted, frames


def _write_images(output, video_id, raw, trace, positions, frames):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for index, pos in positions.items():
        box = None if bool(raw["detector_missed"][pos]) else raw["pitcher_boxes_xyxy"][pos]
        overlay = draw_qc_frame(frames[index], raw["keypoints_xy"][pos], raw["keypoint_scores"][pos], box)
        for folder, image in (("source_frames", frames[index]), ("raw_pose_qc", overlay)):
            path = output / folder / f"{video_id}_frame_{index:05d}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), image, []):
                raise OSError(f"Could not encode QC image: {path}")
    times = trace["timestamps_sec"]
    fig, axis = plt.subplots(figsize=(12, 3.5))
    try:
        axis.plot(times, trace["selected_person_confidences"], linewidth=1, label="selected candidate (source PTS)")
        for field, color in (("detection_threshold", "gray"), ("segment_min_confidence", "orange")):
            axis.axhline(float(_scalar(trace, field)), color=color, linestyle="--", linewidth=1, label=field)
        start, end = map(int, trace["selected_segment_frames"])
        axis.axvspan(times[start], times[end], color="green", alpha=.18, label="selected segment")
        for position in np.flatnonzero(trace["scene_cut_flags"]):
            axis.axvline(times[position], color="red", alpha=.35, linewidth=.8)
        axis.set(title=f"{video_id}: detector pass and selected interval",
                 xlabel="source PTS time (sec; original offset retained)", ylabel="detector confidence", ylim=(0, 1.02))
        axis.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        path = output / "detection" / f"{video_id}_detection_timeline.png"
        path.parent.mkdir()
        fig.savefig(path, dpi=120)
    finally:
        plt.close(fig)


def render_review(dataset_root, video_id, output_dir, *, images=False):
    """Publish one requested viewer/still set in a new directory, never infer."""
    root, output = Path(dataset_root).resolve(), Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing QC output: {output}")
    with (root / "raw/manifest.csv").open(newline="", encoding="utf-8") as handle:
        matches = [row for row in csv.DictReader(handle) if row.get("video_id") == video_id]
    if len(matches) != 1:
        raise ValueError("video_id must match exactly one manifest row; identity requires review")
    row = matches[0]
    if row.get("extraction_complete", "").lower() != "true":
        raise ValueError("No completed stored pose is available; preserve this item for review")
    # video_id names the cache file, so it must be a single local filename.
    if Path(video_id).name != video_id or video_id in {".", ".."}:
        raise ValueError("video_id is not a local cache filename")
    raw_path, trace_path = (Path(row[key]) for key in ("keypoint_file", "detection_file"))
    raw_path = raw_path if raw_path.is_absolute() else root / raw_path
    trace_path = trace_path if trace_path.is_absolute() else root / trace_path
    raw, trace = _load_npz(raw_path), _load_npz(trace_path)
    fingerprint = row["extraction_fingerprint"]
    validate_raw_payload(raw, expected_video_id=video_id, expected_fingerprint=fingerprint)
    validate_detection_payload(trace, raw=raw, expected_video_id=video_id, expected_fingerprint=fingerprint)
    video = root / "video_cache" / f"{video_id}.mp4"
    sidecar = json.loads(video.with_suffix(".json").read_text(encoding="utf-8"))
    source = source_file_provenance(video, resolved_url=sidecar.get("resolved_video_url", ""))
    if (source["video_sha256"] != sidecar.get("video_sha256")
            or source["video_sha256"] != row.get("video_sha256")
            or source["video_sha256"] != _scalar(raw, "video_sha256")
            or source["video_bytes"] != sidecar.get("video_bytes")
            or source["video_bytes"] != int(float(row["video_bytes"]))):
        raise ValueError("Cached video provenance mismatch; no download or inference will be attempted")
    origin = source_time_origin_from_detection_payload(trace)
    if origin is None:
        raise ValueError("Source frame-zero time origin is unknown; synchronized QC requires review")
    positions, frames = _snapshots(video, raw, trace) if images else ({}, {})
    clip = {key: raw[key].tolist() for key in (
        "frame_indices", "timestamps_sec", "pts", "keypoints_xy", "keypoint_scores",
        "pitcher_boxes_xyxy", "detector_confidence", "scene_cut_score",
    )}
    clip.update({
        "video_id": video_id, "video_asset_id": row.get("video_asset_id"), "pitch_uid": row.get("pitch_uid"),
        "pitcher": row.get("pitcher"), "pitcher_hand": row.get("p_throws"), "pitch_type": row.get("pitch"),
        "season": row.get("season"), "video_src": os.path.relpath(video, output),
        "source_time_origin_sec": origin, "source_time_origin_source": "detection_trace_source_frame_0",
        "fps": _scalar(raw, "original_fps"), "source_frame_count": _scalar(raw, "original_frame_count"),
        "segment_start_frame": _scalar(raw, "segment_start_frame"), "segment_end_frame": _scalar(raw, "segment_end_frame"),
        "pose_quality_status": row.get("pose_quality_status"), "annotation": {"review_status": "unreviewed"},
    })
    evidence = {
        "renderer_version": "qc-review-v1", "source": source, "source_video": str(video),
        "raw_pose_file": str(raw_path), "detection_file": str(trace_path),
        "raw_pose_sha256": source_file_provenance(raw_path)["video_sha256"],
        "detection_sha256": source_file_provenance(trace_path)["video_sha256"],
        "extraction_fingerprint": fingerprint, "manifest_row": row,
        "time_base_num": _scalar(raw, "time_base_num"), "time_base_den": _scalar(raw, "time_base_den"),
        "rendered_frame_indices": list(positions), "rendered_pts": [int(raw["pts"][pos]) for pos in positions.values()],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".qc-review-", dir=output.parent) as temporary:
        stage = Path(temporary)
        render_qc_viewer(stage / "index.html", [clip])
        if images:
            _write_images(stage, video_id, raw, trace, positions, frames)
        (stage / "provenance.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite existing QC output: {output}")
        os.rename(stage, output)
    return output / "index.html"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list-review", action="store_true")
    action.add_argument("--video-id")
    parser.add_argument("--output", type=Path, help="New output directory; existing files are never overwritten")
    parser.add_argument("--images", action="store_true", help="Also export three source/overlay pairs and a detection timeline")
    args = parser.parse_args(argv)
    if args.list_review:
        print(json.dumps(review_queue(args.dataset_root), ensure_ascii=False, indent=2))
    elif args.output is None:
        parser.error("--output NEW_DIR is required with --video-id")
    else:
        print(render_review(args.dataset_root, args.video_id, args.output, images=args.images))


if __name__ == "__main__":
    main()
