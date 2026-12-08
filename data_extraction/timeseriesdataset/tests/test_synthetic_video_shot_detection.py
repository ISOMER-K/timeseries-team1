from fractions import Fraction

import numpy as np
import pytest


def _write_two_shot_clip(path):
    av = pytest.importorskip("av")
    cv2 = pytest.importorskip("cv2")

    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=30)
    stream.width = 64
    stream.height = 64
    stream.pix_fmt = "yuv420p"
    try:
        for index in range(18):
            level = 24 if index < 9 else 224
            image = np.full((64, 64, 3), level, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, 30)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    assert cv2 is not None


def test_synthetic_video_cut_keeps_contiguous_frames_and_source_pts(tmp_path):
    from timeseriesdataset import timeseriesdataset as extractor

    source_path = tmp_path / "two_shots.mp4"
    _write_two_shot_clip(source_path)
    prepared = extractor.prepare_clip_source(source_path)
    try:
        packets = list(prepared.iter_packets())
        assert len(packets) == 18
        assert [packet["frame_index"] for packet in packets] == list(range(18))
        pts = np.asarray([packet["pts"] for packet in packets], dtype=np.int64)
        assert np.all(np.diff(pts) > 0)

        scores = [
            extractor.scene_change_score(packets[index - 1]["histogram"], packets[index]["histogram"])
            for index in range(1, len(packets))
        ]
        cut_indices = [index for index, score in enumerate(scores, start=1)
                       if score >= extractor.SCENE_CUT_HISTOGRAM_THRESHOLD]
        assert cut_indices == [9]

        records = []
        for packet, score in zip(packets, [np.nan, *scores]):
            candidate = {"box": np.asarray([20, 8, 44, 58], dtype=np.float32), "confidence": 0.9}
            records.append({
                "candidate": candidate,
                "candidate_valid": True,
                "scene_cut": bool(np.isfinite(score) and score >= extractor.SCENE_CUT_HISTOGRAM_THRESHOLD),
                "timestamp_sec": packet["timestamp_sec"],
            })
        segments = extractor.build_pitcher_segments(records, 30.0, 64, 64)
        assert [(segment["start_frame"], segment["end_frame"]) for segment in segments] == [
            (0, 8), (9, 17),
        ]
        assert all(segment["duration_seconds"] > 0 for segment in segments)
    finally:
        prepared.close()
