import numpy as np


def test_cpu_preparation_reports_stage_time_and_frame_count(monkeypatch):
    from timeseriesdataset import timeseriesdataset as extractor
    from timeseriesdataset.inference_runtime import PipelineProfiler

    class FakeCV2:
        COLOR_BGR2RGB = 1

        @staticmethod
        def cvtColor(frame, conversion):
            return frame[:, :, ::-1].copy()

    profiler = PipelineProfiler()
    monkeypatch.setattr(extractor, "cv2", FakeCV2)
    monkeypatch.setattr(extractor, "PIPELINE_PROFILER", profiler)
    monkeypatch.setattr(extractor, "make_frame_histogram", lambda rgb: rgb[0, 0].copy())
    packet = {
        "frame_index": 0,
        "frame_bgr": np.zeros((2, 2, 3), dtype=np.uint8),
        "pts": 0,
        "timestamp_sec": 0.0,
        "time_base_num": 1,
        "time_base_den": 30,
    }

    prepared = list(extractor.prepare_detection_packets([packet]))
    profile = profiler.to_dict()

    assert len(prepared) == 1
    assert profile["stages"]["detector_cpu_prepare"]["items"] == 1
    assert profile["counters"]["source_frames_prepared"] == 1


def test_source_decode_reports_only_decoded_frames(monkeypatch):
    from timeseriesdataset import timeseriesdataset as extractor
    from timeseriesdataset.inference_runtime import PipelineProfiler

    profiler = PipelineProfiler()
    monkeypatch.setattr(extractor, "PIPELINE_PROFILER", profiler)
    frames = [{"frame_index": index} for index in range(3)]

    assert list(extractor.measure_source_decode(frames)) == frames
    profile = profiler.to_dict()

    assert profile["stages"]["source_video_decode"]["items"] == 3
    assert profile["counters"]["source_frames_decoded"] == 3
