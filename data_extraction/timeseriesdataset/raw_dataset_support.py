"""Source-timed video reading and strict raw artifact validation.

This module deliberately preserves source frame coordinates and timestamps. It
does not normalize, smooth, resample, or align events in time.
"""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np


RAW_SCHEMA_VERSION = "raw_pose_v2"
DETECTION_SCHEMA_VERSION = "detection_trace_v2"


def _import_av():
    try:
        import av
    except ImportError as exc:  # pragma: no cover - depends on runtime install
        raise RuntimeError(
            "PyAV is required for source-PTS decoding. Install the project "
            "requirements (av) in the active environment."
        ) from exc
    return av


def _positive_time_base(value: Any, *, context: str) -> tuple[int, int]:
    if value is None:
        raise RuntimeError(f"{context} has no presentation time base; source timing cannot be verified.")
    try:
        fraction = Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise RuntimeError(f"{context} has an invalid presentation time base {value!r}.") from exc
    if fraction.numerator <= 0 or fraction.denominator <= 0:
        raise RuntimeError(f"{context} has a non-positive presentation time base {fraction}.")
    return int(fraction.numerator), int(fraction.denominator)


def _scalar(payload: Mapping[str, Any], key: str) -> Any:
    value = np.asarray(payload[key])
    if value.size != 1:
        raise ValueError(f"{key} must be a scalar value; got shape {value.shape}.")
    return value.reshape(()).item()


def _require_fields(payload: Mapping[str, Any], required: set[str], label: str) -> None:
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(f"{label} payload is missing required recovery fields: {missing}")


def _string(payload: Mapping[str, Any], key: str, *, allow_empty: bool = False) -> str:
    value = _scalar(payload, key)
    if not isinstance(value, (str, np.str_)):
        raise ValueError(f"{key} must be a string scalar.")
    result = str(value)
    if not allow_empty and not result.strip():
        raise ValueError(f"{key} must be a non-empty string.")
    return result


def _int_scalar(payload: Mapping[str, Any], key: str) -> int:
    value = _scalar(payload, key)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{key} must be an integer scalar.")
    return int(value)


def _float_scalar(payload: Mapping[str, Any], key: str) -> float:
    value = _scalar(payload, key)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{key} must be a numeric scalar.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{key} must be finite.")
    return result


def _bool_scalar(payload: Mapping[str, Any], key: str) -> bool:
    value = _scalar(payload, key)
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{key} must be a boolean scalar.")
    return bool(value)


def _validate_sha256(value: str, key: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdefABCDEF" for character in value):
        raise ValueError(f"{key} must be a 64-character hexadecimal SHA-256 digest.")


def _reported_fps(payload: Mapping[str, Any], *, label: str) -> tuple[float, str]:
    status = _string(payload, "fps_status")
    value = np.asarray(payload["original_fps"])
    if value.size != 1 or value.dtype.kind not in "fiu":
        raise ValueError(f"{label} original_fps must be a numeric scalar; use NaN with fps_status='unavailable'.")
    fps = float(value.reshape(()).item())
    if status == "reported":
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"{label} original_fps must be positive finite when fps_status='reported'.")
    elif status == "unavailable":
        if not math.isnan(fps):
            raise ValueError(f"{label} original_fps must be NaN when fps_status='unavailable'; do not synthesize FPS.")
    else:
        raise ValueError(f"{label} fps_status must be 'reported' or 'unavailable'.")
    return fps, status


def _int_vector(value: Any, key: str) -> np.ndarray:
    result = np.asarray(value)
    if result.ndim != 1 or result.dtype.kind not in "iu":
        raise ValueError(f"{key} must be a one-dimensional integer array.")
    if result.dtype.kind == "u" and result.size and np.any(result > np.iinfo(np.int64).max):
        raise ValueError(f"{key} contains integers outside the supported signed 64-bit range.")
    return result.astype(np.int64, copy=False)


def _float64_vector(value: Any, key: str) -> np.ndarray:
    result = np.asarray(value)
    if result.ndim != 1 or result.dtype != np.dtype(np.float64):
        raise ValueError(f"{key} must be a one-dimensional float64 array.")
    if not np.isfinite(result).all():
        raise ValueError(f"{key} must contain only finite values.")
    return result


def _timestamps_from_pts(pts: np.ndarray, numerator: int, denominator: int) -> np.ndarray:
    # Fraction conversion retains correct rounding for negative/non-zero source offsets.
    return np.fromiter(
        (float(Fraction(int(value) * numerator, denominator)) for value in pts),
        dtype=np.float64,
        count=len(pts),
    )


def _check_timestamps(pts: np.ndarray, times: np.ndarray, numerator: int, denominator: int, label: str) -> None:
    if pts.shape != times.shape:
        raise ValueError(f"{label} PTS and timestamps must have the same length.")
    if len(pts) == 0:
        raise ValueError(f"{label} must contain at least one source frame.")
    if np.any(np.diff(pts) <= 0):
        raise ValueError(f"{label} PTS must be strictly increasing; duplicate or reordered source PTS require review.")
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{label} timestamps must be strictly increasing.")
    expected = _timestamps_from_pts(pts, numerator, denominator)
    scale = max(1.0, float(np.max(np.abs(expected))))
    tolerance = max(1e-12, np.finfo(np.float64).eps * scale * 4)
    if not np.allclose(times, expected, rtol=0.0, atol=tolerance):
        raise ValueError(
            f"{label} timestamps do not equal source PTS × time_base; "
            "FPS-derived or rebased timestamps are not accepted."
        )


def _json_native(value: Any, path: str = "config") -> Any:
    """Reject NumPy/custom values and non-finite floats before canonical JSON."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise TypeError(f"{path} contains a non-finite float, which is not JSON-native.")
        return value
    if type(value) is list:
        return [_json_native(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if type(value) is dict:
        result = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError(f"{path} has non-string object key {key!r}; JSON-native dictionaries use string keys.")
            result[key] = _json_native(item, f"{path}.{key}")
        return result
    raise TypeError(f"{path} contains unsupported {type(value).__name__}; use JSON-native values only.")


def extraction_fingerprint(config: dict) -> str:
    """Hash a deterministic JSON-native extraction configuration with SHA-256."""
    if type(config) is not dict:
        raise TypeError("extraction config must be a plain dict containing JSON-native values.")
    canonical = json.dumps(
        _json_native(config),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class SourceVideoReader:
    """Stream one video stream while preserving decoded frame PTS and time base.

    ``iter_frames`` decodes actual EOF and never derives timestamps from FPS.
    ``iter_segment`` uses one PTS-verified seek/decode pass when it can map
    every requested frame to the complete first-pass PTS vector. If the seek
    cannot be anchored before selected output, it restarts from the beginning
    and verifies the full source timeline while yielding the requested range.
    """

    def __init__(self, video_path: str | Path):
        self.video_path = Path(video_path)
        self._container = None
        self._stream = None
        self._stream_index: int | None = None
        self._started = False
        self.metadata: dict[str, Any] = {}

    def _open(self):
        try:
            container = _import_av().open(str(self.video_path), mode="r")
        except Exception as exc:
            raise RuntimeError(f"Could not open source video {self.video_path}: {exc}") from exc
        try:
            streams = list(container.streams.video)
        except Exception:
            container.close()
            raise
        if not streams:
            container.close()
            raise RuntimeError(f"Source video has no decodable video stream: {self.video_path}")
        stream = streams[0]
        return container, stream

    def __enter__(self) -> "SourceVideoReader":
        if self._container is not None:
            raise RuntimeError("SourceVideoReader is already open.")
        self._container, self._stream = self._open()
        try:
            self._initialize_metadata()
        except Exception:
            self.close()
            raise
        return self

    def _initialize_metadata(self) -> None:
        stream = self._stream
        time_base_num, time_base_den = _positive_time_base(stream.time_base, context="Video stream")
        width, height = int(stream.width or 0), int(stream.height or 0)
        rate = stream.average_rate or stream.base_rate or stream.guessed_rate
        try:
            fps = float(rate) if rate is not None else None
        except (TypeError, ValueError, ZeroDivisionError):
            fps = None
        if fps is not None and (not math.isfinite(fps) or fps <= 0):
            fps = None
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Video stream reports invalid source resolution {width}×{height}.")

        codec_context = stream.codec_context
        codec_name = getattr(codec_context, "name", None) or getattr(codec_context, "codec", None)
        if not isinstance(codec_name, str):
            codec_name = getattr(codec_name, "name", None) or "unknown"
        format_name = getattr(getattr(self._container, "format", None), "name", None) or "unknown"
        try:
            declared = int(stream.frames or 0)
        except (TypeError, ValueError, OverflowError):
            declared = 0
        self._stream_index = int(stream.index)
        self.metadata = {
            "fps": fps,
            "width": width,
            "height": height,
            "declared_frame_count": max(0, declared),
            "time_base_num": time_base_num,
            "time_base_den": time_base_den,
            "codec_name": str(codec_name),
            "container_format": str(format_name),
            "decoder_backend": "PyAV/FFmpeg",
            "pyav_version": str(getattr(_import_av(), "__version__", "unknown")),
        }
        self._started = False

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Close the active PyAV container; safe to call more than once."""
        if self._container is not None:
            self._container.close()
        self._container = self._stream = None

    def _require_open(self) -> None:
        if self._container is None or self._stream is None:
            raise RuntimeError("Use SourceVideoReader inside a `with` block.")

    def _frame_timing(self, frame: Any, frame_index: int, previous_pts: int | None) -> tuple[int, int, int]:
        pts_value = getattr(frame, "pts", None)
        if pts_value is None:
            raise RuntimeError(
                f"Source frame {frame_index} in {self.video_path} has no PTS; "
                "the frame cannot be assigned a verified source timestamp."
            )
        try:
            pts = int(pts_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError(f"Source frame {frame_index} has an invalid PTS {pts_value!r}.") from exc
        if previous_pts is not None and pts <= previous_pts:
            raise RuntimeError(
                f"Source PTS is duplicate or non-monotonic at decoded frame {frame_index} "
                f"({previous_pts} then {pts}); review the source timeline."
            )
        frame_time_base = getattr(frame, "time_base", None)
        time_base_num, time_base_den = _positive_time_base(
            frame_time_base,
            context=f"Source frame {frame_index}",
        )
        expected_num = int(self.metadata["time_base_num"])
        expected_den = int(self.metadata["time_base_den"])
        if (time_base_num, time_base_den) != (expected_num, expected_den):
            raise RuntimeError(
                f"Source frame {frame_index} time base changed from "
                f"{expected_num}/{expected_den} to {time_base_num}/{time_base_den}; "
                "a single-stream timeline can no longer be mapped safely."
            )
        frame_width = int(getattr(frame, "width", self.metadata["width"]))
        frame_height = int(getattr(frame, "height", self.metadata["height"]))
        expected_dimensions = (int(self.metadata["width"]), int(self.metadata["height"]))
        if (frame_width, frame_height) != expected_dimensions:
            raise RuntimeError(
                f"Source frame {frame_index} decoded at {frame_width}×{frame_height}; "
                f"the stream started at {expected_dimensions[0]}×{expected_dimensions[1]}. "
                "Dynamic resolution is unsupported."
            )
        return pts, time_base_num, time_base_den

    def _frame_record(self, frame: Any, frame_index: int, previous_pts: int | None) -> dict[str, Any]:
        pts, time_base_num, time_base_den = self._frame_timing(frame, frame_index, previous_pts)
        frame_bgr = frame.to_ndarray(format="bgr24")
        expected_shape = (int(self.metadata["height"]), int(self.metadata["width"]), 3)
        if frame_bgr.dtype != np.uint8 or frame_bgr.shape != expected_shape:
            raise RuntimeError(
                f"Source frame {frame_index} decoded as shape/dtype {frame_bgr.shape}/{frame_bgr.dtype}; "
                f"stream metadata says {expected_shape}/uint8. Dynamic resolution is unsupported."
            )
        timestamp_sec = float(Fraction(pts * time_base_num, time_base_den))
        return {
            "frame_index": int(frame_index),
            "frame_bgr": frame_bgr,
            "pts": pts,
            "timestamp_sec": timestamp_sec,
            "time_base_num": time_base_num,
            "time_base_den": time_base_den,
        }

    def iter_frames(self) -> Iterator[dict[str, Any]]:
        """Yield source frames through actual EOF, keeping only the current frame."""
        self._require_open()
        if self._started:
            raise RuntimeError("iter_frames() can be consumed only once per reader context.")
        self._started = True
        previous_pts = None
        frame_index = 0
        try:
            for frame in self._container.decode(self._stream):
                record = self._frame_record(frame, frame_index, previous_pts)
                previous_pts = record["pts"]
                yield record
                frame_index += 1
        except Exception:
            raise

    def _open_matching_stream(self):
        container, stream = self._open()
        try:
            if int(stream.index) != self._stream_index:
                raise RuntimeError("The source video stream changed between passes; source coordinates are unsafe.")
            stream_tb = _positive_time_base(stream.time_base, context="Reopened video stream")
            if stream_tb != (self.metadata["time_base_num"], self.metadata["time_base_den"]):
                raise RuntimeError("The source video time base changed between passes; source coordinates are unsafe.")
            if (int(stream.width or 0), int(stream.height or 0)) != (self.metadata["width"], self.metadata["height"]):
                raise RuntimeError("The source video resolution changed between passes; source coordinates are unsafe.")
        except Exception:
            container.close()
            raise
        return container, stream

    def iter_segment(
        self,
        start_frame: int,
        end_frame: int,
        expected_pts: Any,
        *,
        force_sequential: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Decode an inclusive source interval using a verified PTS seek.

        ``expected_pts`` must contain the complete first-pass PTS vector.
        Successful seeks decode the selected interval once and verify each
        decoded PTS against its source index. If the seek cannot be anchored
        before selected output, decoding restarts from frame zero and verifies
        the full source timeline through actual EOF. A divergence after any
        selected frame has been yielded raises :class:`PartialSegmentDecodeError`;
        the caller must discard pending rows and may retry with
        ``force_sequential=True`` in a fresh reader context.
        """
        self._require_open()
        pts_vector = _int_vector(expected_pts, "expected_pts")
        if len(pts_vector) == 0 or np.any(np.diff(pts_vector) <= 0):
            raise ValueError("expected_pts must be the complete, non-empty, strictly increasing first-pass PTS vector.")
        if (isinstance(start_frame, (bool, np.bool_)) or not isinstance(start_frame, (int, np.integer))
                or isinstance(end_frame, (bool, np.bool_)) or not isinstance(end_frame, (int, np.integer))):
            raise ValueError("start_frame and end_frame must be integer source-frame coordinates.")
        start = int(start_frame)
        end = int(end_frame)
        if start < 0 or end < start or end >= len(pts_vector):
            raise ValueError(f"Requested source frame interval [{start}, {end}] is outside {len(pts_vector)} known frames.")

        if not isinstance(force_sequential, bool):
            raise ValueError("force_sequential must be a boolean.")

        if not force_sequential:
            seek_container = None
            yielded_requested_frame = False
            try:
                seek_container, seek_stream = self._open_matching_stream()
                # PyAV interprets this offset in stream.time_base units.
                seek_container.seek(int(pts_vector[start]), stream=seek_stream, backward=True, any_frame=False)
                previous_index = None
                previous_pts = None
                anchored = False
                next_index = start
                for frame in seek_container.decode(seek_stream):
                    pts_value = getattr(frame, "pts", None)
                    if pts_value is None:
                        raise _SeekUnproven("seek decoder returned a frame without PTS")
                    pts = int(pts_value)
                    index = int(np.searchsorted(pts_vector, pts))
                    if index >= len(pts_vector) or int(pts_vector[index]) != pts:
                        raise _SeekUnproven("seek PTS is absent from the first-pass source vector")
                    if previous_index is not None and index != previous_index + 1:
                        raise _SeekUnproven("seek decoder skipped source frames")
                    if not anchored:
                        if index > start:
                            raise _SeekUnproven("seek skipped the requested source frame")
                        if index < start:
                            self._frame_timing(frame, index, previous_pts)
                            previous_index, previous_pts = index, pts
                            continue
                        anchored = True
                    if index != next_index:
                        raise _SeekUnproven("seek output diverged from the first-pass frame-to-PTS mapping")
                    record = self._frame_record(frame, index, previous_pts)
                    yielded_requested_frame = True
                    yield record
                    previous_index, previous_pts = index, pts
                    next_index = index + 1
                    if index == end:
                        return
                raise _SeekUnproven("seek decoder reached EOF before the selected source interval ended")
            except _SeekUnproven as exc:
                if yielded_requested_frame:
                    raise PartialSegmentDecodeError(start, end, str(exc)) from exc
                # No selected row was emitted, so sequential fallback is safe.
            except Exception as exc:
                if yielded_requested_frame:
                    raise PartialSegmentDecodeError(start, end, str(exc)) from exc
                # A failed second seek before output also falls back from 0.
            finally:
                if seek_container is not None:
                    seek_container.close()

        # Sequential fallback verifies every decoded frame against the full
        # first-pass vector and reaches actual EOF to detect count changes.
        fallback_container, fallback_stream = self._open_matching_stream()
        try:
            frame_index = 0
            previous_pts = None
            for frame in fallback_container.decode(fallback_stream):
                if frame_index >= len(pts_vector):
                    raise RuntimeError("Source decoded more frames than the first-pass PTS vector; timeline changed.")
                record = self._frame_record(frame, frame_index, previous_pts)
                previous_pts = record["pts"]
                if record["pts"] != int(pts_vector[frame_index]):
                    raise RuntimeError(
                        f"Sequential fallback PTS mismatch at source frame {frame_index}: "
                        f"expected {int(pts_vector[frame_index])}, got {record['pts']}."
                    )
                if start <= frame_index <= end:
                    yield record
                frame_index += 1
            if frame_index != len(pts_vector):
                raise RuntimeError(
                    f"Sequential fallback decoded {frame_index} frames, while the first pass recorded "
                    f"{len(pts_vector)} source frames."
                )
        finally:
            fallback_container.close()


class _SeekUnproven(Exception):
    """Internal signal to restart a PTS seek from the source beginning."""


class PartialSegmentDecodeError(RuntimeError):
    """A seek diverged after output began, so its partial selected rows must be discarded."""

    def __init__(self, start_frame: int, end_frame: int, detail: str):
        self.start_frame = int(start_frame)
        self.end_frame = int(end_frame)
        self.detail = str(detail)
        super().__init__(
            f"Seek decode for source frames [{self.start_frame}, {self.end_frame}] diverged after selected "
            f"output began ({self.detail}); discard pending rows and retry from frame zero."
        )


RAW_REQUIRED_FIELDS = {
    "schema_version", "video_id", "inference_version", "extraction_fingerprint",
    "frame_indices", "timestamps_sec", "pts", "time_base_num", "time_base_den",
    "keypoints_xy", "keypoint_scores", "pose_valid_mask", "pose_valid_ratio",
    "pose_quality_status", "pitcher_boxes_xyxy", "detector_confidence", "detector_missed",
    "segment_start_frame", "segment_end_frame", "original_fps", "fps_status", "resolution",
    "declared_frame_count", "original_frame_count", "extraction_complete",
    "decoder_backend", "codec_name", "resolved_video_url", "video_sha256", "video_bytes",
    "timestamp_source",
}


def validate_raw_payload(
    payload: Mapping[str, Any],
    expected_video_id: str | None = None,
    expected_fingerprint: str | None = None,
) -> None:
    """Validate a recoverable raw_pose_v2 NPZ mapping; raise ValueError on mismatch."""
    _require_fields(payload, RAW_REQUIRED_FIELDS, "raw_pose_v2")
    if _string(payload, "schema_version") != RAW_SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {RAW_SCHEMA_VERSION!r}; legacy artifacts remain legacy.")
    video_id = _string(payload, "video_id")
    fingerprint = _string(payload, "extraction_fingerprint")
    _validate_sha256(fingerprint, "extraction_fingerprint")
    _string(payload, "inference_version")
    if expected_video_id is not None and video_id != str(expected_video_id):
        raise ValueError(f"Raw video_id mismatch: expected {expected_video_id!r}, found {video_id!r}.")
    if expected_fingerprint is not None and fingerprint != str(expected_fingerprint):
        raise ValueError("Raw extraction_fingerprint does not match the active extraction configuration.")

    if not _bool_scalar(payload, "extraction_complete"):
        raise ValueError("Raw extraction_complete is false; incomplete artifacts cannot be resumed as complete.")
    pose_quality_status = _string(payload, "pose_quality_status")
    ratio = _float_scalar(payload, "pose_valid_ratio")
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("pose_valid_ratio must be between 0 and 1.")

    frames = _int_vector(payload["frame_indices"], "frame_indices")
    pts = _int_vector(payload["pts"], "pts")
    times = _float64_vector(payload["timestamps_sec"], "timestamps_sec")
    if len(frames) == 0 or frames.shape != pts.shape or frames.shape != times.shape:
        raise ValueError("Raw source frame indices, PTS, and timestamps must be non-empty aligned vectors.")
    time_base_num = _int_scalar(payload, "time_base_num")
    time_base_den = _int_scalar(payload, "time_base_den")
    if time_base_num <= 0 or time_base_den <= 0:
        raise ValueError("Raw source time_base_num and time_base_den must be positive integers.")
    _check_timestamps(pts, times, time_base_num, time_base_den, "Raw source")

    start = _int_scalar(payload, "segment_start_frame")
    end = _int_scalar(payload, "segment_end_frame")
    source_count = _int_scalar(payload, "original_frame_count")
    declared_count = _int_scalar(payload, "declared_frame_count")
    if source_count <= 0 or declared_count < 0:
        raise ValueError("original_frame_count must be positive and declared_frame_count must be non-negative (0 means unknown).")
    if start < 0 or end < start or end >= source_count:
        raise ValueError("Raw selected segment bounds must be inclusive source frame coordinates within the decoded video.")
    expected_frames = np.arange(start, end + 1, dtype=np.int64)
    if not np.array_equal(frames, expected_frames):
        raise ValueError("Raw frame_indices must be contiguous source coordinates matching the inclusive selected segment (FRAME_STEP=1).")
    if len(frames) != end - start + 1:
        raise ValueError("Raw selected segment length does not match its inclusive source bounds.")

    _reported_fps(payload, label="Raw source")
    resolution = np.asarray(payload["resolution"])
    if resolution.shape != (2,) or resolution.dtype.kind not in "iu" or np.any(resolution <= 0):
        raise ValueError("resolution must be an integer [width, height] pair with positive source dimensions.")
    width, height = int(resolution[0]), int(resolution[1])
    _string(payload, "decoder_backend")
    _string(payload, "codec_name")
    _string(payload, "timestamp_source")
    _string(payload, "resolved_video_url", allow_empty=True)
    digest = _string(payload, "video_sha256")
    _validate_sha256(digest, "video_sha256")
    if _int_scalar(payload, "video_bytes") <= 0:
        raise ValueError("video_bytes must be positive for a recoverable source artifact.")

    coordinates = np.asarray(payload["keypoints_xy"])
    scores = np.asarray(payload["keypoint_scores"])
    mask = np.asarray(payload["pose_valid_mask"])
    boxes = np.asarray(payload["pitcher_boxes_xyxy"])
    confidence = np.asarray(payload["detector_confidence"])
    missed = np.asarray(payload["detector_missed"])
    n = len(frames)
    if coordinates.shape != (n, 17, 2) or coordinates.dtype.kind not in "fiu":
        raise ValueError("keypoints_xy must have numeric shape (frames, 17, 2).")
    if scores.shape != (n, 17) or scores.dtype.kind not in "fiu":
        raise ValueError("keypoint_scores must have numeric shape (frames, 17).")
    if mask.shape != (n, 17) or mask.dtype.kind != "b":
        raise ValueError("pose_valid_mask must be a boolean array aligned to (frames, 17).")
    if np.isinf(coordinates).any() or np.isinf(scores).any():
        raise ValueError("Raw pose coordinates and scores may contain NaN for missing estimates, but never infinity.")
    xy_finite = np.isfinite(coordinates)
    if np.any(xy_finite[..., 0] != xy_finite[..., 1]):
        raise ValueError("A missing keypoint must have both XY coordinates NaN; half-finite pairs are invalid.")
    joint_estimate = xy_finite.all(axis=-1)
    score_finite = np.isfinite(scores)
    if not np.array_equal(joint_estimate, score_finite):
        raise ValueError("Finite keypoint scores must match finite XY coordinate pairs; missing estimates use NaN in both.")
    if not np.array_equal(mask, joint_estimate):
        raise ValueError("pose_valid_mask must exactly describe finite coordinate-and-score estimates.")
    observed_ratio = float(np.any(mask, axis=1).mean())
    if not math.isclose(ratio, observed_ratio, rel_tol=0.0, abs_tol=1e-7):
        raise ValueError("pose_valid_ratio must equal the fraction of selected frames with at least one valid joint.")
    if pose_quality_status == "valid" and observed_ratio == 0.0:
        raise ValueError("pose_quality_status='valid' contradicts a raw sequence with no finite pose estimates.")
    if pose_quality_status == "no_valid_pose" and observed_ratio > 0.0:
        raise ValueError("pose_quality_status='no_valid_pose' contradicts finite pose estimates in the raw sequence.")

    if boxes.shape != (n, 4) or boxes.dtype.kind not in "fiu":
        raise ValueError("pitcher_boxes_xyxy must be numeric shape (frames, 4).")
    if np.isinf(boxes).any():
        raise ValueError("pitcher_boxes_xyxy may use NaN for missing boxes but cannot contain infinity.")
    box_finite = np.isfinite(boxes)
    if np.any(box_finite != box_finite[:, :1]):
        raise ValueError("Each pitcher box must be fully finite or fully NaN; finite out-of-frame coordinates are preserved.")
    if confidence.shape != (n,) or confidence.dtype.kind not in "fiu" or np.isinf(confidence).any():
        raise ValueError("detector_confidence must be a finite-or-NaN numeric vector aligned with selected frames.")
    if missed.shape != (n,) or missed.dtype.kind != "b":
        raise ValueError("detector_missed must be a boolean vector aligned with selected frames.")
    if not np.array_equal(np.isfinite(confidence), box_finite[:, 0]):
        raise ValueError("Finite detector confidence must align with a finite selected pitcher box.")
    if not np.array_equal(missed, ~box_finite[:, 0]):
        raise ValueError("detector_missed must be true exactly where no selected pitcher box is stored.")


DETECTION_REQUIRED_FIELDS = {
    "schema_version", "trace_scope", "video_id", "inference_version", "extraction_fingerprint",
    "original_fps", "fps_status", "resolution", "source_video_frame_count", "trace_frame_start", "trace_frame_end",
    "frame_indices", "pts", "timestamps_sec", "time_base_num", "time_base_den",
    "selected_segment_frames", "frame_detection_offsets", "person_boxes_xyxy_px",
    "person_boxes_xyxy_normalized", "person_footpoints_normalized", "person_confidences",
    "person_ids_frame_local", "person_detection_counts", "scene_cut_scores", "scene_cut_flags",
    "mound_roi_candidate_counts", "selected_person_boxes_xyxy_px", "selected_person_boxes_xyxy_normalized",
    "selected_person_confidences", "selected_person_ids_frame_local", "selected_person_footpoints_normalized",
    "selected_person_valid", "segment_candidates", "segment_candidate_columns", "candidate_segment_count", "segment_selection_method",
    "segment_review_required", "full_video_detection_total", "timestamp_source", "decoder_backend", "codec_name",
}


def validate_detection_payload(
    payload: Mapping[str, Any],
    raw: Mapping[str, Any] | None = None,
    expected_video_id: str | None = None,
    expected_fingerprint: str | None = None,
) -> None:
    """Validate a detection_trace_v2 mapping, optionally against its raw sequence.

    Backfilled selected-segment traces can be structurally validated without a
    raw argument, but passing a successful raw artifact requires a verified
    full-video trace so a backfill cannot masquerade as complete coverage.
    """
    _require_fields(payload, DETECTION_REQUIRED_FIELDS, "detection_trace_v2")
    if _string(payload, "schema_version") != DETECTION_SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {DETECTION_SCHEMA_VERSION!r}; legacy traces remain legacy.")
    scope = _string(payload, "trace_scope")
    if scope not in {"full_video", "selected_pose_segment_backfilled", "shot_selected_shots"}:
        raise ValueError(f"Unsupported detection trace_scope {scope!r}; old partial traces need explicit archival/review.")
    video_id = _string(payload, "video_id")
    fingerprint = _string(payload, "extraction_fingerprint")
    _validate_sha256(fingerprint, "extraction_fingerprint")
    inference_version = _string(payload, "inference_version")
    if expected_video_id is not None and video_id != str(expected_video_id):
        raise ValueError(f"Detection video_id mismatch: expected {expected_video_id!r}, found {video_id!r}.")
    if expected_fingerprint is not None and fingerprint != str(expected_fingerprint):
        raise ValueError("Detection extraction_fingerprint does not match the active extraction configuration.")

    fps, fps_status = _reported_fps(payload, label="Detection source")
    resolution = np.asarray(payload["resolution"])
    if resolution.shape != (2,) or resolution.dtype.kind not in "iu" or np.any(resolution <= 0):
        raise ValueError("Detection resolution must be a positive integer [width, height] pair.")
    width, height = int(resolution[0]), int(resolution[1])
    source_count = _int_scalar(payload, "source_video_frame_count")
    trace_start = _int_scalar(payload, "trace_frame_start")
    trace_end = _int_scalar(payload, "trace_frame_end")
    if source_count <= 0 or trace_start < 0 or trace_end < trace_start or trace_end >= source_count:
        raise ValueError("Detection source count or trace frame bounds are invalid.")
    frames = _int_vector(payload["frame_indices"], "frame_indices")
    pts = _int_vector(payload["pts"], "pts")
    times = _float64_vector(payload["timestamps_sec"], "timestamps_sec")
    expected_trace_frames = np.arange(trace_start, trace_end + 1, dtype=np.int64)
    if not np.array_equal(frames, expected_trace_frames):
        raise ValueError("Detection frame_indices must be contiguous and match trace_frame_start/end.")
    if pts.shape != frames.shape or times.shape != frames.shape:
        raise ValueError("Detection PTS and timestamps must align with trace frame indices.")
    time_base_num = _int_scalar(payload, "time_base_num")
    time_base_den = _int_scalar(payload, "time_base_den")
    if time_base_num <= 0 or time_base_den <= 0:
        raise ValueError("Detection time_base_num and time_base_den must be positive integers.")
    _check_timestamps(pts, times, time_base_num, time_base_den, "Detection source")
    _string(payload, "timestamp_source")
    _string(payload, "decoder_backend")
    _string(payload, "codec_name")

    selected_segment = np.asarray(payload["selected_segment_frames"])
    if selected_segment.shape != (2,) or selected_segment.dtype.kind not in "iu":
        raise ValueError("selected_segment_frames must be an integer [start, end] pair, or [-1, -1] when no segment exists.")
    selected_start, selected_end = int(selected_segment[0]), int(selected_segment[1])
    if (selected_start, selected_end) != (-1, -1):
        if selected_start < 0 or selected_end < selected_start or selected_end >= source_count:
            raise ValueError("Detection selected segment bounds are invalid source frame coordinates.")
        if selected_start < trace_start or selected_end > trace_end:
            raise ValueError("Detection trace does not cover its selected segment.")
    elif raw is not None:
        raise ValueError("A raw sequence cannot correspond to a detection trace with no selected segment.")

    if scope in {"full_video", "shot_selected_shots"}:
        if trace_start != 0 or trace_end != source_count - 1 or len(frames) != source_count:
            raise ValueError("A full-timeline detection trace must cover every decoded source frame from 0 through EOF.")
    elif scope == "selected_pose_segment_backfilled":
        if selected_start < 0 or trace_start != selected_start or trace_end != selected_end:
            raise ValueError("A selected_pose_segment_backfilled trace must explicitly cover only its selected segment.")
        if raw is not None:
            raise ValueError(
                "Backfilled detection trace is selected-segment-only; a successful raw artifact requires a full_video trace."
            )

    offsets = _int_vector(payload["frame_detection_offsets"], "frame_detection_offsets")
    boxes = np.asarray(payload["person_boxes_xyxy_px"])
    normalized_boxes = np.asarray(payload["person_boxes_xyxy_normalized"])
    footpoints = np.asarray(payload["person_footpoints_normalized"])
    confidences = np.asarray(payload["person_confidences"])
    ids = np.asarray(payload["person_ids_frame_local"])
    counts = np.asarray(payload["person_detection_counts"])
    frame_count = len(frames)
    detection_count = len(boxes) if boxes.ndim else -1
    if offsets.shape != (frame_count + 1,) or len(offsets) == 0 or offsets[0] != 0:
        raise ValueError("frame_detection_offsets must have one cumulative offset per frame plus a leading zero.")
    if np.any(np.diff(offsets) < 0) or offsets[-1] != detection_count:
        raise ValueError("frame_detection_offsets must be cumulative, nondecreasing, and end at the flattened detection count.")
    if boxes.shape != (detection_count, 4) or boxes.dtype.kind not in "fiu" or not np.isfinite(boxes).all():
        raise ValueError("person_boxes_xyxy_px must contain finite numeric XYXY rows, preserving finite out-of-frame boxes.")
    if normalized_boxes.shape != (detection_count, 4) or normalized_boxes.dtype.kind not in "fiu" or not np.isfinite(normalized_boxes).all():
        raise ValueError("person_boxes_xyxy_normalized must be finite and aligned with flattened person boxes.")
    if footpoints.shape != (detection_count, 2) or footpoints.dtype.kind not in "fiu" or not np.isfinite(footpoints).all():
        raise ValueError("person_footpoints_normalized must be finite and aligned with flattened detections.")
    scale = np.asarray([width, height, width, height], dtype=np.float64)
    if not np.allclose(normalized_boxes, boxes / scale, rtol=1e-6, atol=1e-6):
        raise ValueError("Normalized detection boxes do not match source pixel boxes and original resolution.")
    if confidences.shape != (detection_count,) or confidences.dtype.kind not in "fiu" or not np.isfinite(confidences).all():
        raise ValueError("person_confidences must be finite and aligned with flattened detections.")
    if ids.shape != (detection_count,) or ids.dtype.kind not in "iu":
        raise ValueError("person_ids_frame_local must be an integer vector aligned with flattened detections.")
    if counts.shape != (frame_count,) or counts.dtype.kind not in "iu" or np.any(counts < 0):
        raise ValueError("person_detection_counts must be a non-negative integer value per trace frame.")
    if not np.array_equal(np.diff(offsets), counts.astype(np.int64)):
        raise ValueError("person_detection_counts must equal the differences in frame_detection_offsets.")
    if scope == "shot_selected_shots":
        coverage = np.asarray(payload.get("detector_coverage_mask"))
        if coverage.shape != (frame_count,) or coverage.dtype.kind != "b":
            raise ValueError("shot_selected_shots traces require a boolean detector_coverage_mask for every source frame.")
        if np.any(counts[~coverage] != 0):
            raise ValueError("A shot-first frame outside detector coverage cannot claim stored person detections.")
        if selected_start >= 0 and not np.all(coverage[selected_start:selected_end + 1]):
            raise ValueError("A shot-first selected pose interval must be covered by dense RT-DETR detections.")

    def frame_array(name: str, shape_tail: tuple[int, ...], kind: str) -> np.ndarray:
        arr = np.asarray(payload[name])
        if arr.shape != (frame_count,) + shape_tail or arr.dtype.kind not in kind:
            raise ValueError(f"{name} must have shape {(frame_count,) + shape_tail} and dtype kind {kind!r}.")
        return arr

    scene_scores = frame_array("scene_cut_scores", (), "fiu")
    if np.isinf(scene_scores).any():
        raise ValueError("scene_cut_scores may be NaN when unavailable but cannot contain infinity.")
    scene_flags = frame_array("scene_cut_flags", (), "b")
    mound_counts = frame_array("mound_roi_candidate_counts", (), "iu")
    if np.any(mound_counts < -1):
        raise ValueError("mound_roi_candidate_counts may be -1 only when backfilled without original candidate counts.")
    if scope == "full_video" and np.any(mound_counts < 0):
        raise ValueError("Full-video traces must retain the actual mound ROI candidate count for every frame.")

    selected_boxes = frame_array("selected_person_boxes_xyxy_px", (4,), "fiu")
    selected_norm = frame_array("selected_person_boxes_xyxy_normalized", (4,), "fiu")
    selected_confidence = frame_array("selected_person_confidences", (), "fiu")
    selected_ids = frame_array("selected_person_ids_frame_local", (), "iu")
    selected_footpoints = frame_array("selected_person_footpoints_normalized", (2,), "fiu")
    selected_valid = frame_array("selected_person_valid", (), "b")
    for name, array in (("selected_person_boxes_xyxy_px", selected_boxes),
                        ("selected_person_boxes_xyxy_normalized", selected_norm),
                        ("selected_person_confidences", selected_confidence),
                        ("selected_person_footpoints_normalized", selected_footpoints)):
        if np.isinf(array).any():
            raise ValueError(f"{name} may contain NaN for an absent candidate but cannot contain infinity.")
    selected_box_finite = np.isfinite(selected_boxes)
    if np.any(selected_box_finite != selected_box_finite[:, :1]):
        raise ValueError("Selected person boxes must be fully finite or fully NaN per frame.")
    if not np.array_equal(np.isfinite(selected_confidence), selected_box_finite[:, 0]):
        raise ValueError("Selected confidence must be finite exactly when a selected box is present.")
    if not np.array_equal(np.isfinite(selected_norm), selected_box_finite):
        raise ValueError("Selected normalized boxes must have the same finite pattern as source pixel boxes.")
    if np.isfinite(selected_boxes).any():
        finite_rows = selected_box_finite[:, 0]
        if not np.allclose(selected_norm[finite_rows], selected_boxes[finite_rows] / scale, rtol=1e-6, atol=1e-6):
            raise ValueError("Selected normalized boxes do not match their source pixel boxes.")
    track_id_present = "provisional_track_id_by_frame" in payload
    track_status_present = "tracking_status_by_frame" in payload
    if track_id_present != track_status_present:
        raise ValueError("Provisional track IDs and tracking status must be stored together.")
    if track_id_present:
        track_ids = _int_vector(payload["provisional_track_id_by_frame"], "provisional_track_id_by_frame")
        track_status = np.asarray(payload["tracking_status_by_frame"])
        if track_ids.shape != (frame_count,) or track_status.shape != (frame_count,) or track_status.dtype.kind not in "US":
            raise ValueError("Provisional track IDs and tracking status must align with every source frame.")
        if np.any(track_ids < -1):
            raise ValueError("provisional_track_id_by_frame uses -1 for unassigned frames; smaller values are invalid.")
        assigned = track_ids >= 0
        if scope == "shot_selected_shots" and np.any(assigned & ~np.asarray(payload["detector_coverage_mask"], dtype=bool)):
            raise ValueError("A provisional track cannot be assigned outside dense detector coverage.")
        if np.any(assigned & ~selected_box_finite[:, 0]):
            raise ValueError("A provisional track ID requires a selected person box on that frame.")
        ambiguous = track_status.astype(str) == "ambiguous_person_match"
        if np.any(ambiguous & (assigned | selected_valid)):
            raise ValueError("Ambiguous person matches must remain unassigned for review.")
    _int_scalar(payload, "candidate_segment_count")
    if _int_scalar(payload, "candidate_segment_count") < 0:
        raise ValueError("candidate_segment_count cannot be negative.")
    candidate_segments = np.asarray(payload["segment_candidates"])
    if candidate_segments.ndim != 2 or candidate_segments.shape[1] != 7 or candidate_segments.dtype.kind not in "fiu":
        raise ValueError("segment_candidates must be a numeric array with seven documented columns per candidate.")
    if np.isinf(candidate_segments).any():
        raise ValueError("segment_candidates may use NaN for unavailable metrics but cannot contain infinity.")
    if candidate_segments.shape[0] != _int_scalar(payload, "candidate_segment_count"):
        raise ValueError("candidate_segment_count must match segment_candidates rows.")
    candidate_columns = np.asarray(payload["segment_candidate_columns"])
    expected_columns = np.asarray([
        "start_frame", "end_frame", "duration_sec", "valid_ratio",
        "mean_confidence", "mean_continuity", "quality_score",
    ])
    if candidate_columns.shape != (7,) or candidate_columns.dtype.kind not in "US" or not np.array_equal(candidate_columns.astype(str), expected_columns):
        raise ValueError("segment_candidate_columns must document the seven segment_candidates columns in the v2 order.")
    if len(candidate_segments):
        bounds = candidate_segments[:, :2]
        if not np.isfinite(bounds).all() or np.any(bounds != np.floor(bounds)):
            raise ValueError("Candidate segment start/end values must be finite integer source frame coordinates.")
        if np.any(bounds[:, 0] < 0) or np.any(bounds[:, 1] < bounds[:, 0]) or np.any(bounds[:, 1] >= source_count):
            raise ValueError("Candidate segment bounds must lie within the actual decoded source frame count.")
    _string(payload, "segment_selection_method")
    _bool_scalar(payload, "segment_review_required")
    detection_total = _int_scalar(payload, "full_video_detection_total")
    if scope == "full_video" and detection_total != detection_count:
        raise ValueError("full_video_detection_total must equal the detections stored in the full-video trace.")
    if scope == "selected_pose_segment_backfilled" and detection_total != -1:
        raise ValueError("Backfilled traces must use full_video_detection_total=-1 to mark unavailable coverage.")
    if scope == "shot_selected_shots":
        if detection_total != -1:
            raise ValueError("shot_selected_shots traces must use full_video_detection_total=-1 to avoid claiming full-video detector coverage.")
        selected_total = _int_scalar(payload, "selected_shot_detection_total")
        if selected_total != detection_count:
            raise ValueError("selected_shot_detection_total must match detections stored in shot-selected intervals.")

    if raw is not None:
        validate_raw_payload(raw, expected_video_id=video_id, expected_fingerprint=fingerprint)
        if _string(raw, "inference_version") != inference_version:
            raise ValueError("Detection inference_version does not match its raw sequence.")
        if scope not in {"full_video", "shot_selected_shots"}:
            raise ValueError("A successful raw sequence must be paired with full-video or explicitly covered shot-selected detections.")
        raw_resolution = np.asarray(raw["resolution"], dtype=np.int64)
        if not np.array_equal(raw_resolution, resolution):
            raise ValueError("Raw and detection source resolutions do not match.")
        raw_fps, raw_fps_status = _reported_fps(raw, label="Raw source")
        if raw_fps_status != fps_status:
            raise ValueError("Raw and detection fps_status values do not match.")
        if fps_status == "reported" and not math.isclose(raw_fps, fps, rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError("Raw and detection original_fps values do not match.")
        if _int_scalar(raw, "original_frame_count") != source_count:
            raise ValueError("Raw and detection source decoded frame counts do not match.")
        if (_int_scalar(raw, "time_base_num"), _int_scalar(raw, "time_base_den")) != (time_base_num, time_base_den):
            raise ValueError("Raw and detection source time bases do not match.")
        raw_start = _int_scalar(raw, "segment_start_frame")
        raw_end = _int_scalar(raw, "segment_end_frame")
        if (selected_start, selected_end) != (raw_start, raw_end):
            raise ValueError("Detection selected segment bounds do not match raw segment bounds.")
        row_positions = np.asarray(raw["frame_indices"], dtype=np.int64)
        if not np.array_equal(frames[row_positions], row_positions):
            raise ValueError("The detection trace does not contain every raw source frame coordinate.")
        if scope == "shot_selected_shots":
            coverage = np.asarray(payload["detector_coverage_mask"], dtype=bool)
            if not np.all(coverage[row_positions]):
                raise ValueError("A successful shot-first raw sequence must have dense RT-DETR coverage for every raw pose frame.")
        if not np.array_equal(pts[row_positions], np.asarray(raw["pts"], dtype=np.int64)):
            raise ValueError("Detection PTS values do not match the raw selected source frames.")
        if not np.array_equal(times[row_positions], np.asarray(raw["timestamps_sec"], dtype=np.float64)):
            raise ValueError("Detection timestamps do not match the raw selected source frames.")
        raw_missed = np.asarray(raw["detector_missed"], dtype=bool)
        trace_valid = np.asarray(payload["selected_person_valid"], dtype=bool)[row_positions]
        if not np.array_equal(trace_valid, ~raw_missed):
            raise ValueError("Detection selected-person validity does not match the raw detector miss mask.")
        raw_boxes = np.asarray(raw["pitcher_boxes_xyxy"], dtype=np.float64)
        trace_boxes = selected_boxes[row_positions].astype(np.float64)
        valid_rows = ~raw_missed
        if not np.allclose(trace_boxes[valid_rows], raw_boxes[valid_rows], rtol=0.0, atol=1e-5):
            raise ValueError("Detection selected-person boxes do not match raw pitcher_boxes_xyxy.")
        raw_conf = np.asarray(raw["detector_confidence"], dtype=np.float64)
        if not np.allclose(selected_confidence[row_positions][valid_rows], raw_conf[valid_rows], rtol=0.0, atol=1e-6):
            raise ValueError("Detection selected-person confidence does not match raw detector_confidence.")


def source_file_provenance(path: str | Path, resolved_url: str = "") -> dict[str, Any]:
    """Return JSON-friendly source URL, streaming SHA-256, and file byte count."""
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source video does not exist as a regular file: {source_path}")
    digest = hashlib.sha256()
    byte_count = 0
    with source_path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            byte_count += len(chunk)
    return {
        "resolved_video_url": str(resolved_url or ""),
        "video_sha256": digest.hexdigest(),
        "video_bytes": int(byte_count),
    }
