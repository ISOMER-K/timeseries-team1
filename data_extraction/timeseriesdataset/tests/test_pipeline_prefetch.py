import threading
import inspect
from concurrent.futures import ThreadPoolExecutor, TimeoutError

import numpy as np
import pytest
from timeseriesdataset.inference_runtime import prefetch_batches, prefetch_downloads


def test_completed_download_is_available_before_slower_earlier_download():
    release_slow = threading.Event()
    slow_started = threading.Event()

    def download(row):
        if row == "slow":
            slow_started.set()
            release_slow.wait(3)
        else:
            assert slow_started.wait(3)
        return row + "-downloaded"

    downloads = prefetch_downloads(["slow", "fast"], download, max_workers=2, max_ahead=2)
    with ThreadPoolExecutor(max_workers=1) as consumer:
        first = consumer.submit(next, downloads)
        try:
            try:
                result = first.result(timeout=1)
            except TimeoutError:
                result = None
            assert result == ("fast", "fast-downloaded")
        finally:
            release_slow.set()
            first.result(timeout=3)
            downloads.close()


def test_cpu_packet_preparation_preserves_source_timing_and_pixel_coordinates(monkeypatch):
    from timeseriesdataset import timeseriesdataset as extractor

    class FakeCV2:
        COLOR_BGR2RGB = 1

        @staticmethod
        def cvtColor(frame, conversion):
            assert conversion == FakeCV2.COLOR_BGR2RGB
            return frame[:, :, ::-1].copy()

    monkeypatch.setattr(extractor, "cv2", FakeCV2)
    monkeypatch.setattr(extractor, "make_frame_histogram", lambda rgb: rgb[0, 0].copy())
    prepare = getattr(extractor, "prepare_detection_packets", None)
    assert callable(prepare), "the detection producer must prepare frames before GPU inference"
    image = np.array([[[5, 10, 250], [7, 20, 240]]], dtype=np.uint8)
    source = {"frame_index": 4, "frame_bgr": image, "pts": 125,
              "timestamp_sec": 1.25, "time_base_num": 1, "time_base_den": 100}
    packet = next(iter(prepare([source])))
    assert packet["frame_index"] == 4
    assert (packet["pts"], packet["timestamp_sec"], packet["time_base_num"], packet["time_base_den"]) == (125, 1.25, 1, 100)
    np.testing.assert_array_equal(packet["frame_rgb"], [[[250, 10, 5], [240, 20, 7]]])
    np.testing.assert_array_equal(packet["histogram"], extractor.make_frame_histogram(packet["frame_rgb"]))
    np.testing.assert_array_equal(source["frame_bgr"], image)


def test_duplicate_video_identity_is_never_processed_twice_or_guessed():
    from timeseriesdataset import timeseriesdataset as extractor

    deduplicate = getattr(extractor, "deduplicate_video_candidates", None)
    assert callable(deduplicate), "video ids must be resolved before concurrent download"
    rows = [
        {"video_id": "same", "video_link": "url-a", "pitch_uid": "p1"},
        {"video_id": "same", "video_link": "url-a", "pitch_uid": "p1"},
        {"video_id": "conflict", "video_link": "url-b", "pitch_uid": "p2"},
        {"video_id": "conflict", "video_link": "url-c", "pitch_uid": "p3"},
    ]
    unique, conflicts = deduplicate(rows)
    assert unique == [rows[0]]
    assert conflicts == [rows[2]]


def test_decode_producer_prepares_next_frame_during_inference(monkeypatch):
    from timeseriesdataset import timeseriesdataset as extractor

    prepared_second = threading.Event()
    consumer_thread = threading.get_ident()
    producer_threads = []

    class FakeCV2:
        COLOR_BGR2RGB = 1

        @staticmethod
        def cvtColor(frame, conversion):
            producer_threads.append(threading.get_ident())
            if frame[0, 0, 0] == 2:
                prepared_second.set()
            return frame[:, :, ::-1].copy()

    monkeypatch.setattr(extractor, "cv2", FakeCV2)
    monkeypatch.setattr(extractor, "make_frame_histogram", lambda rgb: rgb[0, 0].copy())
    packets = [{"frame_index": i, "frame_bgr": np.full((1, 1, 3), i, dtype=np.uint8)}
               for i in (1, 2)]
    stream = prefetch_batches(extractor.prepare_detection_packets(packets), max_prefetch=2)
    try:
        assert next(stream)["frame_index"] == 1
        assert prepared_second.wait(1), "next frame should prepare while the consumer is busy"
        assert next(stream)["frame_index"] == 2
        assert all(thread != consumer_thread for thread in producer_threads)
    finally:
        stream.close()


def test_download_failure_does_not_discard_other_results():
    def download(row):
        if row == "bad":
            raise ValueError("unavailable")
        return "downloaded"

    results = dict(prefetch_downloads(["bad", "good"], download, max_workers=2, max_ahead=2))
    assert isinstance(results["bad"], ValueError)
    assert results["good"] == "downloaded"


def test_abandoned_prepared_clip_is_closed_and_current_clip_is_not():
    assert "on_discard" in inspect.signature(prefetch_batches).parameters
    second_ready = threading.Event()
    closed = []

    def clips():
        yield "current"
        second_ready.set()
        yield "next"

    pending = prefetch_batches(clips(), max_prefetch=1, on_discard=closed.append)
    assert next(pending) == "current"
    assert second_ready.wait(1)
    pending.close()
    assert closed == ["next"]


def test_next_video_decodes_while_current_video_is_owned_by_consumer(monkeypatch):
    from timeseriesdataset import timeseriesdataset as extractor

    prepare = getattr(extractor, "prepare_clip_source", None)
    assert callable(prepare), "each downloaded clip must be prepared ahead of GPU consumption"
    opened = {}
    second_decoded = threading.Event()

    class FakeCV2:
        COLOR_BGR2RGB = 1

        @staticmethod
        def cvtColor(frame, conversion):
            return frame[:, :, ::-1].copy()

    class Reader:
        def __init__(self, path):
            self.path, self.metadata, self.closed = str(path), {"fps": 30}, False
            opened[self.path] = self

        def __enter__(self):
            return self

        def close(self):
            self.closed = True

        def iter_frames(self):
            for i in range(3):
                if self.path == "next" and i == 0:
                    second_decoded.set()
                yield {"frame_index": i, "frame_bgr": np.full((1, 1, 3), i, dtype=np.uint8),
                       "pts": 10 + i * 3, "timestamp_sec": 1 + i * 0.3,
                       "time_base_num": 1, "time_base_den": 10}

    monkeypatch.setattr(extractor, "cv2", FakeCV2)
    monkeypatch.setattr(extractor, "make_frame_histogram", lambda rgb: rgb[0, 0].copy())
    monkeypatch.setattr(extractor, "SourceVideoReader", Reader)
    ready = prefetch_batches((prepare(path) for path in ("current", "next")),
                             max_prefetch=1, on_discard=lambda item: item.close())
    current = next(ready)
    try:
        assert second_decoded.wait(1)
        packets = list(current.iter_packets())
        assert [p["frame_index"] for p in packets] == [0, 1, 2]
        assert [p["pts"] for p in packets] == [10, 13, 16]
    finally:
        current.close()
        ready.close()
    assert opened["current"].closed
    assert opened["next"].closed


@pytest.mark.parametrize("mode", ["optimized", "legacy"])
def test_candidate_loop_mode_controls_cross_video_preparation(monkeypatch, tmp_path, mode):
    from timeseriesdataset import timeseriesdataset as extractor
    import pandas as pd

    inference_started, next_prepared = threading.Event(), threading.Event()
    owner = threading.get_ident()
    processed = []

    class Prepared:
        def __init__(self, path):
            self.video_path = path
            if path == "next":
                next_prepared.set()

        def close(self):
            pass

    def download(row):
        if row["video_id"] == "next":
            assert inference_started.wait(2)
        return row["video_id"]

    def process(row, save_qc=False, video_path=None, prepared_source=None):
        assert threading.get_ident() == owner
        assert (prepared_source is not None) == (mode == "optimized")
        if row["video_id"] == "first":
            inference_started.set()
            if mode == "optimized":
                assert next_prepared.wait(2), "next video must prepare during current inference"
        processed.append(row["video_id"])
        return {"video_id": row["video_id"], "status": "success"}

    def prepare(path):
        if mode != "optimized":
            pytest.fail("legacy mode must not prepare the next video on a CPU worker")
        return Prepared(path)

    monkeypatch.setattr(extractor, "download_video", download)
    monkeypatch.setattr(extractor, "prepare_clip_source", prepare, raising=False)
    monkeypatch.setattr(extractor, "PreparedClipSource", Prepared)
    monkeypatch.setattr(extractor, "process_one_clip", process)
    monkeypatch.setattr(extractor, "archive_unverified_artifacts", lambda *a, **k: None)
    monkeypatch.setattr(extractor, "extraction_config_for_video", lambda row: {"video_id": row["video_id"]})
    monkeypatch.setattr(extractor, "current_run_config", lambda: {})
    monkeypatch.setattr(extractor, "PIPELINE_PROFILER", extractor.PipelineProfiler())
    monkeypatch.setattr(extractor, "tqdm", lambda iterable, **kwargs: iterable)
    monkeypatch.setattr(extractor, "SAVE_QC_FRAMES", False)
    monkeypatch.setattr(extractor, "EXTRACTION_MODE", mode)
    monkeypatch.setattr(extractor, "PLAIN_LOG_OUTPUT", True)
    monkeypatch.setattr(extractor, "KEYPOINT_DIR", tmp_path / "keypoints")
    monkeypatch.setattr(extractor, "DETECTION_DIR", tmp_path / "detections")
    monkeypatch.setattr(extractor, "MANIFEST_PATH", tmp_path / "manifest.csv")
    monkeypatch.setattr(extractor, "RUN_CONFIG_DIR", tmp_path / "runs")
    monkeypatch.setattr(extractor, "OUTPUT_ROOT", tmp_path)
    (tmp_path / "runs").mkdir()
    (tmp_path / "configs").mkdir()
    candidates = pd.DataFrame([{"video_id": "first"}, {"video_id": "next"}])
    result = extractor.process_candidate_table(candidates)
    assert processed == ["first", "next"]
    assert set(result["status"]) == {"success"}
