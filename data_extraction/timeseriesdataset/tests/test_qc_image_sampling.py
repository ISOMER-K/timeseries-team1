"""Offline extraction fixtures: on-demand images never promote review to pass."""

from pathlib import Path

import numpy as np
import pytest
import json

from timeseriesdataset import timeseriesdataset as extractor
from timeseriesdataset.inference_runtime import PipelineProfiler
from timeseriesdataset.raw_dataset_support import source_file_provenance


@pytest.fixture
def clip(tmp_path, monkeypatch):
    class Reader:
        def __init__(self, path):
            self.metadata = {
                "fps": 5.0, "declared_frame_count": 12, "width": 100,
                "height": 100, "time_base_num": 1, "time_base_den": 1000,
                "codec_name": "h264", "decoder_backend": "offline_fixture",
            }

        def __enter__(self):
            return self

        def close(self):
            pass

        def iter_frames(self):
            for index in range(12):
                yield {"frame_index": index, "frame_bgr": np.full((100, 100, 3), index, np.uint8),
                       "pts": 1000 + 200 * index, "timestamp_sec": 1.0 + .2 * index,
                       "time_base_num": 1, "time_base_den": 1000}

        def iter_segment(self, start, end, pts, **kwargs):
            yield from (packet for packet in self.iter_frames() if start <= packet["frame_index"] <= end)

    class CV2:
        COLOR_BGR2RGB = 1
        FONT_HERSHEY_SIMPLEX = 0

        @staticmethod
        def cvtColor(frame, conversion):
            return frame[:, :, ::-1].copy()

        @staticmethod
        def imwrite(path, frame, params):
            # The real atomic image publisher still writes/fsyncs/renames this.
            Path(path).write_bytes(frame.tobytes())
            return True

        @staticmethod
        def putText(*args):
            pass

    def timeline(video_id, records, segment, fps):
        path = tmp_path / "visualization" / "detection" / f"{video_id}_detection_timeline.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"frames={len(records)}; segment={segment is not None}")
        return path

    def pose(frames):
        points = np.column_stack((np.arange(17) + 30, np.arange(17) + 40)).astype(np.float32)
        return [(points.copy(), np.full(17, .95, np.float32)) for _ in frames]

    for name, value in {
        "SourceVideoReader": Reader, "cv2": CV2,
        "make_frame_histogram": lambda rgb: np.zeros(2),
        "scene_change_score": lambda previous, current: 0.0,
        "detect_people_batch": lambda frames: [[{"box": np.array([20, 20, 50, 90]),
                                                   "confidence": .99, "person_id": 0}] for _ in frames],
        "run_vitpose_batch": pose,
        "draw_qc_frame": lambda frame, points, scores, box: frame.copy(),
        "save_detection_timeline": timeline,
        "PITCHER_SELECTOR_VERSION": "v2", "EXTRACTION_MODE": "optimized",
        "PITCHER_PERSON_INDEX_OVERRIDE": {}, "VIDEO_SEGMENT_OVERRIDE": {},
        "KEEP_RAW_VIDEOS": True, "SAVE_SEGMENT_DETECTION_PREVIEWS": False,
        "PIPELINE_PROFILER": PipelineProfiler(),
        "MODEL_REVISIONS": {key: "offline_revision" for key in ("detector_model", "detector_processor", "pose_model", "pose_processor")},
        "KEYPOINT_DIR": tmp_path / "raw/keypoints", "DETECTION_DIR": tmp_path / "raw/detections",
        "VISUALIZATION_DIR": tmp_path / "visualization",
        "SOURCE_FRAME_DIR": tmp_path / "qc/source", "POSE_OVERLAY_DIR": tmp_path / "qc/overlay",
    }.items():
        monkeypatch.setattr(extractor, name, value)
    video = tmp_path / "video_cache/clip.mp4"
    video.parent.mkdir()
    video.write_bytes(b"offline source bytes")
    video.with_suffix(".json").write_text(json.dumps(source_file_provenance(video)))
    row = {"video_id": "clip", "play_id": "clip", "pitch": "FF", "season": "2020",
           "p_throws": "R", "camera_view": "unknown", "video_link": "https://example.invalid/video"}
    return row, video, tmp_path


def test_unsampled_provisional_review_keeps_raw_and_review_without_images(clip):
    row, video, root = clip
    record = extractor.process_one_clip(row, video_path=video)

    assert record["status"] == "needs_review"
    assert record["qc_decision"] == "review"
    assert "camera_view_unknown" in record["qc_reasons"]
    assert "pitcher_selector_v2_requires_pose_and_identity_review" in record["review_reasons"]
    assert Path(record["keypoint_file"]).exists()
    assert Path(record["detection_file"]).exists()
    assert list(root.rglob("*.jpg")) == []
    assert list(root.rglob("*.png")) == []
    with np.load(record["keypoint_file"], allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["pts"], np.arange(1000, 3400, 200))
        assert raw["extraction_fingerprint"].item() == record["extraction_fingerprint"]


@pytest.mark.parametrize("manual", [False, True], ids=["explicit_request", "manual_override"])
def test_only_explicit_image_request_keeps_three_source_overlay_pairs(clip, monkeypatch, manual):
    row, video, root = clip
    if manual:
        monkeypatch.setattr(extractor, "VIDEO_SEGMENT_OVERRIDE", {"clip": (0, 11)})
    record = extractor.process_one_clip(row, save_qc=not manual, video_path=video)

    assert record["extraction_complete"] is True
    assert len(list((root / "qc/source").glob("*.jpg"))) == (0 if manual else 3)
    assert len(list((root / "qc/overlay").glob("*.jpg"))) == (0 if manual else 3)
    assert len(list(root.rglob("*.png"))) == (0 if manual else 1)


def test_late_out_of_bounds_pose_keeps_review_without_automatic_images(clip, monkeypatch):
    row, video, root = clip
    calls = []

    def pose(frames):
        calls.append(len(frames))
        return [(np.full((17, 2), 150, np.float32), np.full(17, .95, np.float32)) for _ in frames]

    monkeypatch.setattr(extractor, "run_vitpose_batch", pose)
    record = extractor.process_one_clip(row, video_path=video)

    assert "out_of_bounds_keypoints" in record["qc_reasons"]
    assert calls == [12]
    assert len(list(root.rglob("*.jpg"))) == 0
    assert len(list(root.rglob("*.png"))) == 0


def test_no_segment_failure_keeps_trace_without_automatic_images(clip, monkeypatch):
    row, video, root = clip
    monkeypatch.setattr(extractor, "SEGMENT_MIN_STABLE_SECONDS", 100)
    with pytest.raises(extractor.SegmentReviewError):
        extractor.process_one_clip(row, video_path=video)
    assert len(list(root.rglob("*.png"))) == 0
    assert (root / "raw/detections/clip.npz").exists()
    assert video.exists()


def test_optional_qc_image_failure_does_not_discard_raw(clip, monkeypatch):
    row, video, root = clip

    def broken_draw(*args):
        raise RuntimeError("offline renderer failed")

    monkeypatch.setattr(extractor, "draw_qc_frame", broken_draw)
    record = extractor.process_one_clip(row, save_qc=True, video_path=video)
    assert record["extraction_complete"] is True
    assert "offline renderer failed" in record["qc_error"]
    assert Path(record["keypoint_file"]).exists()


@pytest.mark.parametrize("reason,expected", [
    ("camera_view_unknown | tracking_id_switch_risk_unknown", False),
    ("joint_motion_outlier_requires_review | joint_geometry_instability_requires_review", False),
    ("out_of_bounds_keypoints", True), ("low_throwing_arm_valid_ratio", True),
    ("low_contiguous_valid_ratio", True), ("scene_cut_detected", True),
    ("future_unrecognized_anomaly", True),
])
def test_pose_image_policy_preserves_actionable_and_unknown_anomalies(reason, expected):
    assert extractor.pose_qc_images_required("valid", {"qc_decision": "review", "qc_reasons": reason}) is expected


def test_image_policy_is_recorded_without_changing_inference_fingerprint(clip):
    row, _, _ = clip
    assert extractor.current_run_config()["qc_image_policy"] == "on_demand_v1"
    assert "qc_image_policy" not in extractor.extraction_config_for_video(row)


def test_explicit_images_do_not_change_raw_or_numeric_qc(clip):
    row, video, root = clip
    without_images = extractor.process_one_clip(row, video_path=video)
    with np.load(without_images["keypoint_file"], allow_pickle=False) as data:
        before = {key: data[key].copy() for key in data.files}
    with_images = extractor.process_one_clip(row, save_qc=True, video_path=video)
    assert with_images == without_images
    with np.load(with_images["keypoint_file"], allow_pickle=False) as data:
        assert data.files == list(before)
        for key in before:
            np.testing.assert_array_equal(data[key], before[key])


def _manifest_for_review(clip):
    import csv
    row, video, root = clip
    record = extractor.process_one_clip(row, video_path=video)
    with (root / "raw/manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(record))
        writer.writeheader()
        writer.writerow(record)
    return record, root


def test_on_demand_viewer_uses_cached_source_and_exact_pts_without_changing_inputs(clip):
    from timeseriesdataset.qc_review import render_review, review_queue
    record, root = _manifest_for_review(clip)
    queue = review_queue(root)
    assert queue[0]["review_reasons"] == record["review_reasons"]
    assert queue[0]["qc_decision"] == "review"
    inputs = [root / "raw/manifest.csv", root / "video_cache/clip.mp4", root / "video_cache/clip.json",
              Path(record["keypoint_file"]), Path(record["detection_file"])]
    before = {path: path.read_bytes() for path in inputs}
    output = root / "derived/qc_review_v1/request"
    viewer = render_review(root, "clip", output)
    html = viewer.read_text()
    payload = json.loads(html.split("const clips = ", 1)[1].split(";\n", 1)[0])[0]
    assert payload["pts"] == list(range(1000, 3400, 200))
    assert payload["source_time_origin_sec"] == 1.0
    assert (viewer.parent / payload["video_src"]).resolve() == (root / "video_cache/clip.mp4").resolve()
    assert payload["annotation"]["review_status"] == "unreviewed"
    assert list(output.rglob("*.jpg")) == []
    assert record["extraction_fingerprint"] == json.loads((output / "provenance.json").read_text())["extraction_fingerprint"]
    assert {path: path.read_bytes() for path in inputs} == before
    with pytest.raises(FileExistsError):
        render_review(root, "clip", output)


def test_on_demand_stills_render_only_requested_video_without_inference(clip, monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace
    from timeseriesdataset import qc_review
    _, root = _manifest_for_review(clip)
    monkeypatch.setattr(qc_review, "SourceVideoReader", extractor.SourceVideoReader)
    monkeypatch.setattr(qc_review, "draw_qc_frame", lambda image, *args: image.copy())
    monkeypatch.setitem(sys.modules, "cv2", extractor.cv2)
    # Plot/codec packages are optional locally; keep the real output publishing
    # and frame selection, replacing only those external rendering backends.
    plotted = []
    class Axis:
        def plot(self, times, values, **kwargs):
            plotted.append((times.tolist(), values.tolist()))
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    figure = SimpleNamespace(tight_layout=lambda: None,
                             savefig=lambda path, **kwargs: Path(path).write_bytes(b"offline PNG"))
    matplotlib = ModuleType("matplotlib")
    matplotlib.use = lambda *args: None
    pyplot = ModuleType("matplotlib.pyplot")
    pyplot.subplots = lambda **kwargs: (figure, Axis())
    pyplot.close = lambda *args: None
    matplotlib.pyplot = pyplot
    monkeypatch.setitem(sys.modules, "matplotlib", matplotlib)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot)
    monkeypatch.setattr(extractor, "run_vitpose_batch", lambda *args: pytest.fail("rendering must not infer"))
    output = root / "derived/qc_review_v1/stills"
    qc_review.render_review(root, "clip", output, images=True)
    assert len(list((output / "source_frames").glob("*.jpg"))) == 3
    assert len(list((output / "raw_pose_qc").glob("*.jpg"))) == 3
    assert len(list((output / "detection").glob("*.png"))) == 1
    evidence = json.loads((output / "provenance.json").read_text())
    assert evidence["rendered_frame_indices"] == [2, 6, 9]
    assert evidence["rendered_pts"] == [1400, 2200, 2800]
    assert plotted[0][0] == [1.0 + .2 * index for index in range(12)]


@pytest.mark.parametrize("corruption", ["source", "trace_pts"])
def test_on_demand_render_rejects_changed_source_or_misaligned_trace(clip, corruption):
    from timeseriesdataset.qc_review import render_review
    record, root = _manifest_for_review(clip)
    if corruption == "source":
        (root / "video_cache/clip.mp4").write_bytes(b"changed bytes")
    else:
        with np.load(record["detection_file"], allow_pickle=False) as data:
            trace = {key: data[key].copy() for key in data.files}
        trace["pts"][0] += 1
        np.savez_compressed(record["detection_file"], **trace)
    output = root / "derived/qc_review_v1/invalid"
    with pytest.raises(ValueError):
        render_review(root, "clip", output)
    assert not output.exists()


def test_review_queue_cli_never_imports_models_cuda_network_or_video_backends(clip):
    import subprocess
    import sys
    _, root = _manifest_for_review(clip)
    script = """
import builtins, sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'transformers', 'requests', 'av', 'cv2'}:
        raise AssertionError('Forbidden import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from timeseriesdataset.qc_review import main
main(['--dataset-root', sys.argv[1], '--list-review'])
"""
    result = subprocess.run([sys.executable, "-c", script, str(root)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)[0]["video_id"] == "clip"
