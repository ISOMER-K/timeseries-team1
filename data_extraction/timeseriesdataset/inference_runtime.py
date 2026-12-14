"""Small, CPU-safe runtime helpers for the raw Gerrit Cole pipeline.

No model, video backend, OpenCV, or CUDA context is initialized at import time.
The OpenCV ViTPose crop path is an optimization of Transformers 5.19.0's
ViTPose affine preprocessing. It preserves that processor's UDP crop matrix,
box padding, output geometry, and normalization; interpolation can differ
slightly from SciPy's implementation and is therefore versioned separately.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import math
import queue
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Sequence, TypeVar

import numpy as np


VITPOSE_PREPROCESSING_VERSION = "opencv_udp_rgb_v1"
_COCO17_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)
_COCO17_EDGE_COLOR = (0, 220, 255)  # BGR
_COCO17_POINT_COLOR = (40, 255, 40)  # BGR
_COCO17_BOX_COLOR = (255, 160, 30)  # BGR
_MAX_PENDING_CUDA_EVENTS = 256


def _cv2_module():
    """Import OpenCV only when an image helper is actually used."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise RuntimeError("OpenCV is required for image runtime helpers") from exc
    return cv2


def draw_qc_frame(
    frame_bgr: np.ndarray,
    points: np.ndarray,
    scores: np.ndarray,
    box: np.ndarray | Sequence[float] | None = None,
    confidence_threshold: float = 0.30,
) -> np.ndarray:
    """Return a BGR overlay of raw COCO-17 points, links, and an optional box.

    Confidence filtering is visual only. This function never mutates the
    source image, keypoints, scores, or box arrays; callers keep those raw
    values for storage even when a point is hidden from the QC image.
    Non-finite keypoints/scores/boxes are skipped safely.
    """
    cv2 = _cv2_module()
    image = np.asarray(frame_bgr)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"frame_bgr must have shape (height, width, 3), got {image.shape}")
    if not 0.0 <= float(confidence_threshold) <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1")

    keypoints = np.asarray(points, dtype=np.float64)
    confidence = np.asarray(scores, dtype=np.float64).reshape(-1)
    if keypoints.shape != (17, 2):
        raise ValueError(f"points must have shape (17, 2), got {keypoints.shape}")
    if confidence.shape != (17,):
        raise ValueError(f"scores must contain 17 values, got {confidence.shape}")

    output = image.copy()
    height, width = output.shape[:2]
    visible = np.isfinite(keypoints).all(axis=1) & np.isfinite(confidence)
    visible &= confidence >= float(confidence_threshold)
    # A confident prediction beyond the source image is not a visible joint.
    # Skip it instead of pinning it to the border, which would mislead QC.
    visible &= (keypoints[:, 0] >= 0) & (keypoints[:, 0] <= width - 1)
    visible &= (keypoints[:, 1] >= 0) & (keypoints[:, 1] <= height - 1)

    def pixel(index: int) -> tuple[int, int]:
        x = int(np.clip(np.rint(keypoints[index, 0]), 0, max(width - 1, 0)))
        y = int(np.clip(np.rint(keypoints[index, 1]), 0, max(height - 1, 0)))
        return x, y

    for left, right in _COCO17_EDGES:
        if visible[left] and visible[right]:
            cv2.line(output, pixel(left), pixel(right), _COCO17_EDGE_COLOR, 2, cv2.LINE_AA)
    for index in np.flatnonzero(visible):
        cv2.circle(output, pixel(int(index)), 3, _COCO17_POINT_COLOR, -1, cv2.LINE_AA)

    if box is not None:
        coordinates = np.asarray(box, dtype=np.float64).reshape(-1)
        if coordinates.size != 4:
            raise ValueError(f"box must contain four XYXY values, got {coordinates.shape}")
        if np.isfinite(coordinates).all():
            x1, y1, x2, y2 = coordinates
            p1 = (int(np.clip(np.rint(x1), 0, max(width - 1, 0))),
                  int(np.clip(np.rint(y1), 0, max(height - 1, 0))))
            p2 = (int(np.clip(np.rint(x2), 0, max(width - 1, 0))),
                  int(np.clip(np.rint(y2), 0, max(height - 1, 0))))
            cv2.rectangle(output, p1, p2, _COCO17_BOX_COLOR, 2)
    return output


def _size_value(size: Any, name: str) -> int:
    if isinstance(size, dict):
        value = size.get(name)
    else:
        value = getattr(size, name, None)
    if value is None:
        raise ValueError(f"ViTPose processor size must define {name!r}")
    return int(value)


def _validate_vitpose_processor(processor: Any) -> tuple[int, int, np.ndarray, np.ndarray, float]:
    """Check that the supplied processor matches the crop contract we clone."""
    size = getattr(processor, "size", None)
    width, height = _size_value(size, "width"), _size_value(size, "height")
    if (width, height) != (192, 256):
        raise ValueError(f"OpenCV ViTPose preprocessing requires size 192x256, got {width}x{height}")
    if getattr(processor, "do_affine_transform", True) is not True:
        raise ValueError("ViTPose processor must enable affine transforms")
    if getattr(processor, "do_rescale", True) is not True:
        raise ValueError("ViTPose processor must enable rescaling")
    if getattr(processor, "do_normalize", True) is not True:
        raise ValueError("ViTPose processor must enable normalization")
    normalize_factor = float(getattr(processor, "normalize_factor", 200.0))
    if not math.isclose(normalize_factor, 200.0, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"ViTPose normalize_factor must be 200, got {normalize_factor}")
    rescale_factor = float(getattr(processor, "rescale_factor", 1.0 / 255.0))
    if not math.isclose(rescale_factor, 1.0 / 255.0, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(f"ViTPose rescale_factor must be 1/255, got {rescale_factor}")

    mean = np.asarray(getattr(processor, "image_mean", (0.485, 0.456, 0.406)), dtype=np.float32)
    std = np.asarray(getattr(processor, "image_std", (0.229, 0.224, 0.225)), dtype=np.float32)
    expected_mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
    expected_std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
    if mean.shape != (3,) or std.shape != (3,):
        raise ValueError("ViTPose image_mean and image_std must each have three channels")
    if not np.allclose(mean, expected_mean, rtol=0, atol=1e-7):
        raise ValueError(f"Unsupported ViTPose image_mean: {mean.tolist()}")
    if not np.allclose(std, expected_std, rtol=0, atol=1e-7):
        raise ValueError(f"Unsupported ViTPose image_std: {std.tolist()}")
    return width, height, mean, std, rescale_factor


def _vitpose_center_scale(box: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Transform XYWH to the Transformers 5.19.0 ViTPose center and scale."""
    x, y, box_width, box_height = map(float, box[:4])
    if not np.isfinite((x, y, box_width, box_height)).all() or box_width <= 0 or box_height <= 0:
        raise ValueError("ViTPose boxes must be finite XYWH values with positive width and height")
    center = np.asarray((x + box_width * 0.5, y + box_height * 0.5), dtype=np.float32)
    aspect_ratio = width / height
    if box_width > aspect_ratio * box_height:
        box_height = box_width / aspect_ratio
    elif box_width < aspect_ratio * box_height:
        box_width = box_height * aspect_ratio
    scale = np.asarray((box_width / 200.0, box_height / 200.0), dtype=np.float32)
    scale *= np.float32(1.25)
    return center, scale


def _vitpose_udp_warp_matrix(center: np.ndarray, scale: np.ndarray, width: int, height: int) -> np.ndarray:
    """Build the UDP affine matrix used by the official ViTPose processor."""
    # Keep the same float32 inputs and dimensions (destination size - 1) as
    # Transformers 5.19.0's get_warp_matrix implementation.
    size_input = center * 2.0
    size_dst = np.asarray((width, height), dtype=np.float32) - 1.0
    size_target = scale * 200.0
    matrix = np.zeros((2, 3), dtype=np.float32)
    scale_x = size_dst[0] / size_target[0]
    scale_y = size_dst[1] / size_target[1]
    matrix[0, 0] = scale_x
    matrix[0, 2] = scale_x * (-0.5 * size_input[0] + 0.5 * size_target[0])
    matrix[1, 1] = scale_y
    matrix[1, 2] = scale_y * (-0.5 * size_input[1] + 0.5 * size_target[1])
    return matrix


def vitpose_pixels_from_rgb(
    frame_and_boxes: Sequence[tuple[np.ndarray, Sequence[float] | np.ndarray]],
    processor: Any,
    *,
    backend: str = "opencv",
) -> np.ndarray:
    """Create normalized float32 ViTPose BCHW pixels from RGB frames and XYWH boxes.

    The optimized path uses CPU OpenCV affine warps and consumes RGB NumPy
    arrays directly, avoiding PIL conversion and SciPy's per-channel affine
    calls. The `transformers` path calls the supplied processor unchanged and
    serves as a parity/reference backend. Boxes must use the same XYWH values
    subsequently passed to `post_process_pose_estimation`.
    """
    if backend not in {"opencv", "transformers"}:
        raise ValueError("backend must be 'opencv' or 'transformers'")
    values = list(frame_and_boxes)
    width, height, mean, std, rescale_factor = _validate_vitpose_processor(processor)
    frames: list[np.ndarray] = []
    boxes: list[np.ndarray] = []
    for index, item in enumerate(values):
        if len(item) != 2:
            raise ValueError(f"frame_and_boxes[{index}] must be an (RGB frame, XYWH box) pair")
        frame = np.asarray(item[0])
        box = np.asarray(item[1], dtype=np.float32).reshape(-1)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"frame_and_boxes[{index}] RGB frame must be HWC with three channels")
        if frame.dtype != np.uint8:
            raise ValueError(f"frame_and_boxes[{index}] RGB pixels must use uint8 source frames")
        if box.shape != (4,):
            raise ValueError(f"frame_and_boxes[{index}] XYWH box must contain four values")
        _vitpose_center_scale(box, width, height)  # Validate before calling either backend.
        frames.append(frame)
        boxes.append(box)

    if not values:
        return np.empty((0, 3, height, width), dtype=np.float32)

    if backend == "transformers":
        model_inputs = processor(
            images=frames,
            boxes=[[box.tolist()] for box in boxes],
            return_tensors="np",
        )
        pixels = model_inputs["pixel_values"] if isinstance(model_inputs, dict) else model_inputs.pixel_values
        if hasattr(pixels, "detach"):
            pixels = pixels.detach().cpu().numpy()
        pixels = np.asarray(pixels, dtype=np.float32)
        if pixels.shape != (len(values), 3, height, width):
            raise ValueError(f"ViTPose processor returned unexpected pixel shape {pixels.shape}")
        return np.ascontiguousarray(pixels)

    cv2 = _cv2_module()
    output = np.empty((len(values), 3, height, width), dtype=np.float32)
    mean_hwc = mean.reshape(1, 1, 3)
    std_hwc = std.reshape(1, 1, 3)
    dst_y, dst_x = np.mgrid[:height, :width]
    for index, (frame, box) in enumerate(zip(frames, boxes)):
        center, scale = _vitpose_center_scale(box, width, height)
        matrix = _vitpose_udp_warp_matrix(center, scale, width, height)
        source = np.ascontiguousarray(frame)
        warped = cv2.warpAffine(
            source,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        # SciPy ndimage's mode="constant" returns the whole cval outside the
        # source domain, while OpenCV blends edge pixels near the boundary.
        # Mask those destinations to preserve SciPy's constant-border rule.
        inverse = cv2.invertAffineTransform(matrix)
        src_x = inverse[0, 0] * dst_x + inverse[0, 1] * dst_y + inverse[0, 2]
        src_y = inverse[1, 0] * dst_x + inverse[1, 1] * dst_y + inverse[1, 2]
        inside = ((src_x >= 0) & (src_x <= frame.shape[1] - 1)
                  & (src_y >= 0) & (src_y <= frame.shape[0] - 1))
        warped[~inside] = 0
        warped = warped.astype(np.float32)
        warped *= rescale_factor
        warped -= mean_hwc
        warped /= std_hwc
        output[index] = warped.transpose(2, 0, 1)
    return output


class PipelineProfiler:
    """Accumulate stage wall times, optional CUDA event times, and counters.

    CUDA and PyTorch are imported only when an event-timed stage is entered.
    In normal mode this helper adds only perf-counter bookkeeping and never
    synchronizes the device. `to_dict()` synchronizes CUDA only if event
    profiling was explicitly requested.
    """

    def __init__(self, cuda_events: bool = False, cuda_device: Any = None) -> None:
        self.cuda_events = bool(cuda_events)
        self.cuda_device = cuda_device
        self._started = time.perf_counter()
        self._lock = threading.Lock()
        self._stages: dict[str, dict[str, Any]] = {}
        self._counters: dict[str, int] = defaultdict(int)
        self._cuda_pairs: list[tuple[str, Any, Any]] = []
        self._cuda_totals: dict[str, dict[str, float | int]] = {}

    def stage(self, name: str, *, items: int = 0, cuda: bool | None = None) -> "StageTimer":
        return StageTimer(self, name, items=items, cuda=cuda)

    def add_count(self, name: str, count: int = 1) -> None:
        if not name:
            raise ValueError("counter name cannot be empty")
        amount = int(count)
        with self._lock:
            self._counters[str(name)] += amount

    def record_elapsed(self, name: str, elapsed: float, *, items: int = 0) -> None:
        """Record a completed CPU operation whose result count is known afterward."""
        if not name:
            raise ValueError("stage name cannot be empty")
        duration = float(elapsed)
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("elapsed time must be a finite non-negative value")
        self._record(str(name), duration, int(items), None)

    def _record(
        self,
        name: str,
        elapsed: float,
        items: int,
        cuda_pair: tuple[Any, Any] | None,
    ) -> None:
        pairs_to_flush: list[tuple[str, Any, Any]] = []
        with self._lock:
            stage = self._stages.setdefault(name, {"calls": 0, "items": 0, "wall_sec": 0.0})
            stage["calls"] += 1
            stage["items"] += items
            stage["wall_sec"] += elapsed
            if cuda_pair is not None:
                self._cuda_pairs.append((name, cuda_pair[0], cuda_pair[1]))
                if len(self._cuda_pairs) >= _MAX_PENDING_CUDA_EVENTS:
                    pairs_to_flush, self._cuda_pairs = self._cuda_pairs, []
        if pairs_to_flush:
            self._flush_cuda_pairs(pairs_to_flush)

    def _flush_cuda_pairs(self, pairs: list[tuple[str, Any, Any]]) -> None:
        """Resolve a bounded event batch to numeric totals and release handles."""
        if not pairs:
            return
        torch = _torch_for_cuda_events(self.cuda_device)
        if self.cuda_device is None:
            torch.cuda.synchronize()
        else:
            torch.cuda.synchronize(self.cuda_device)
        totals: dict[str, tuple[float, int]] = defaultdict(lambda: (0.0, 0))
        for name, start, end in pairs:
            seconds, calls = totals[name]
            totals[name] = (seconds + float(start.elapsed_time(end)) / 1000.0, calls + 1)
        with self._lock:
            for name, (seconds, calls) in totals.items():
                stage_totals = self._cuda_totals.setdefault(name, {"cuda_sec": 0.0, "cuda_calls": 0})
                stage_totals["cuda_sec"] += seconds
                stage_totals["cuda_calls"] += calls

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            stages = {name: dict(values) for name, values in self._stages.items()}
            counters = dict(self._counters)
            pending_cuda_pairs, self._cuda_pairs = self._cuda_pairs, []
        self._flush_cuda_pairs(pending_cuda_pairs)
        # Include queued GPU work resolved by the optional synchronization.
        elapsed = max(time.perf_counter() - self._started, 0.0)
        with self._lock:
            cuda_totals = {name: dict(values) for name, values in self._cuda_totals.items()}

        for name, values in stages.items():
            wall = float(values["wall_sec"])
            values["wall_items_per_sec"] = (values["items"] / wall) if wall > 0 else None
            cuda_sec = float(cuda_totals.get(name, {}).get("cuda_sec", 0.0))
            cuda_count = int(cuda_totals.get(name, {}).get("cuda_calls", 0))
            values["cuda_sec"] = cuda_sec if cuda_count else None
            values["cuda_calls"] = cuda_count
            values["cuda_items_per_sec"] = (
                values["items"] / cuda_sec
                if cuda_count and cuda_sec > 0 else None
            )
        return {
            "profiled_wall_sec": elapsed,
            "counters": counters,
            "throughput_per_sec": {
                name: (count / elapsed if elapsed > 0 else None)
                for name, count in counters.items()
            },
            "stages": stages,
        }


class StageTimer:
    """Context manager returned by `PipelineProfiler.stage`."""

    def __init__(self, profiler: PipelineProfiler, name: str, *, items: int, cuda: bool | None) -> None:
        if not name:
            raise ValueError("stage name cannot be empty")
        self.profiler = profiler
        self.name = str(name)
        self.items = int(items)
        if self.items < 0:
            raise ValueError("items must be non-negative")
        self.cuda = profiler.cuda_events if cuda is None else bool(cuda)
        self._started = 0.0
        self._cuda_pair: tuple[Any, Any] | None = None

    def __enter__(self) -> "StageTimer":
        self._started = time.perf_counter()
        if self.cuda:
            torch = _torch_for_cuda_events(self.profiler.cuda_device)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            if self.profiler.cuda_device is None:
                start.record()
            else:
                with torch.cuda.device(self.profiler.cuda_device):
                    start.record()
            self._cuda_pair = (start, end)
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        elapsed = max(time.perf_counter() - self._started, 0.0)
        if self._cuda_pair is not None:
            end = self._cuda_pair[1]
            if self.profiler.cuda_device is None:
                end.record()
            else:
                torch = _torch_for_cuda_events(self.profiler.cuda_device)
                with torch.cuda.device(self.profiler.cuda_device):
                    end.record()
        self.profiler._record(self.name, elapsed, self.items, self._cuda_pair)
        return False


def _torch_for_cuda_events(device: Any) -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise RuntimeError("PyTorch is required when CUDA event profiling is enabled") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA event profiling was requested but CUDA is unavailable")
    if device is not None:
        with torch.cuda.device(device):
            pass
    return torch


T = TypeVar("T")
_QUEUE_ITEM = object()
_QUEUE_END = object()


def prefetch_batches(
    iterable: Iterable[T], max_prefetch: int = 2,
    on_discard: Callable[[T], None] | None = None,
) -> Iterator[T]:
    """Yield items in order from a bounded producer thread.

    The queue capacity is fixed at `max_prefetch`. Producer exceptions are
    re-raised in the consumer. Closing the iterator sets cancellation and
    joins the producer before returning, so callers can safely close a video
    reader after this iterator closes. An in-progress `next()` call must first
    return; the source iterator is then closed from the producer thread.
    """
    capacity = int(max_prefetch)
    if capacity < 1:
        raise ValueError("max_prefetch must be at least 1")
    items: queue.Queue[tuple[object, Any]] = queue.Queue(maxsize=capacity)
    slots = threading.BoundedSemaphore(capacity)
    cancelled = threading.Event()
    source = iter(iterable)

    def put_until_cancelled(message: tuple[object, Any]) -> bool:
        while not cancelled.is_set():
            try:
                items.put(message, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def produce() -> None:
        try:
            while not cancelled.is_set():
                if not slots.acquire(timeout=0.05):
                    continue
                try:
                    value = next(source)
                except StopIteration:
                    slots.release()
                    put_until_cancelled((_QUEUE_END, None))
                    return
                except BaseException as exc:
                    if not put_until_cancelled((exc, exc)):
                        slots.release()
                    return
                if not put_until_cancelled((_QUEUE_ITEM, value)):
                    if on_discard is not None:
                        on_discard(value)
                    slots.release()
                    return
        except BaseException as exc:
            # Errors raised while acquiring/handing off are also delivered to
            # the consumer. A reserved queue slot is available for this item.
            if not put_until_cancelled((exc, exc)):
                slots.release()
        finally:
            close = getattr(source, "close", None)
            if close is not None:
                close()

    worker = threading.Thread(target=produce, name="pipeline-batch-prefetch", daemon=True)
    worker.start()
    try:
        while True:
            kind, payload = items.get()
            if kind is not _QUEUE_END:
                slots.release()
            if kind is _QUEUE_END:
                return
            if kind is not _QUEUE_ITEM:
                raise payload
            yield payload
    finally:
        cancelled.set()
        worker.join()
        while True:
            try:
                kind, payload = items.get_nowait()
            except queue.Empty:
                break
            if kind is _QUEUE_ITEM and on_discard is not None:
                on_discard(payload)


R = TypeVar("R")


def prefetch_downloads(
    rows: Iterable[R],
    download_fn: Callable[[R], T],
    max_workers: int = 2,
    max_ahead: int = 2,
) -> Iterator[tuple[R, T | Exception]]:
    """Download rows concurrently, yielding each available result promptly.

    No more than `max_ahead` futures are unresolved at a time; the single
    result currently being yielded is additional. Download exceptions
    are returned as the second tuple item so a pipeline
    can record one failed clip and continue. Results are passed through as-is,
    including `(Path, resolved_url_metadata)` tuples. If iteration stops early,
    not-yet-started futures are cancelled and executor shutdown does not wait
    for a blocking callback; callbacks should set their own network timeout.
    """
    workers, ahead = int(max_workers), int(max_ahead)
    if workers < 1 or ahead < 1:
        raise ValueError("max_workers and max_ahead must both be at least 1")
    ahead = min(ahead, workers)
    source = iter(rows)
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="clip-download")
    pending: dict[Future[T], R] = {}
    exhausted = False
    completed_normally = False

    def submit_one() -> bool:
        nonlocal exhausted
        if exhausted:
            return False
        try:
            row = next(source)
        except StopIteration:
            exhausted = True
            return False
        pending[executor.submit(download_fn, row)] = row
        return True

    try:
        while len(pending) < ahead and submit_one():
            pass
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            future = next(item for item in pending if item in done)
            row = pending.pop(future)
            try:
                result: T | Exception = future.result()
            except Exception as exc:
                result = exc
            if not exhausted:
                submit_one()
            yield row, result
        completed_normally = True
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=completed_normally, cancel_futures=True)
        close = getattr(source, "close", None)
        if close is not None:
            close()
