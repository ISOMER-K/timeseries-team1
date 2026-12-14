#!/usr/bin/env python3
"""Compatibility extraction script with opt-in network and GPU execution.

Selection variables: PICKLEBOT_PITCHER_IDS, PICKLEBOT_PITCHER_NAMES (JSON array
or CSV), PICKLEBOT_HANDS, PICKLEBOT_PITCH_TYPES, PICKLEBOT_SEASONS,
PICKLEBOT_SAMPLE_LIMIT, PICKLEBOT_SEED. Omitted selectors mean all source rows.
PICKLEBOT_LEGACY_GERRIT_COLE_FF_SI=1 selects the historical pilot preset.
Use TIMESERIESDATASET_OUTPUT_ROOT for output; historical GERRIT_COLE_* path
variables remain supported. Direct execution requires PICKLEBOT_RUN_METADATA=1
to fetch metadata and PICKLEBOT_RUN_VIDEO_EXTRACTION=1 to run the GPU pipeline.
URL preflight and checkpoint import have separate PICKLEBOT_RUN_VIDEO_LINK_PREFLIGHT
and PICKLEBOT_IMPORT_EXISTING_CHECKPOINTS flags. Imports perform none of these.
"""

from __future__ import annotations

# Plotting is optional for importing selectors and inspecting cached metadata.
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


# %% [markdown]
# # MLB Pitch Pose Time-Series — WSL2 + RTX 5070 Ti
# ## 최초 설정
# ## 진행 중인 34% 결과 이어받기

# %% [markdown]
# ## 1. Project Overview 및 실행 설정

# %% [cell 2]
# Terminal setup for WSL2. Install project packages separately; do not replace CUDA PyTorch.
from pathlib import Path
import importlib.metadata
import os
import sys

IS_SCRIPT_RUN = __name__ == "__main__"


def _env_enabled(name):
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


# Importing this notebook-style module must never start downloads or inference.
# Explicit extract callers set these variables before running this file.
RUN_METADATA_DOWNLOAD = IS_SCRIPT_RUN and _env_enabled("PICKLEBOT_RUN_METADATA")
RUN_VIDEO_LINK_PREFLIGHT = IS_SCRIPT_RUN and _env_enabled("PICKLEBOT_RUN_VIDEO_LINK_PREFLIGHT")
RUN_VIDEO_EXTRACTION = IS_SCRIPT_RUN and _env_enabled("PICKLEBOT_RUN_VIDEO_EXTRACTION")
PICKLEBOT_CATALOG_TARGETS = os.environ.get("PICKLEBOT_CATALOG_TARGETS", "").strip()

LOCAL_PROJECT_ROOT = Path(os.environ.get(
    "TIMESERIESDATASET_OUTPUT_ROOT",
    os.environ.get("GERRIT_COLE_PROJECT_ROOT", str(Path(__file__).resolve().parent / "output")),
)).expanduser()
LOCAL_WORK_ROOT = LOCAL_PROJECT_ROOT / "work"
if IS_SCRIPT_RUN:
    LOCAL_PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
    LOCAL_WORK_ROOT.mkdir(parents=True, exist_ok=True)

required_distributions = [
    ("transformers", "5.19.0"), ("pyarrow", None), ("pandas", None),
    ("numpy", None), ("requests", None), ("tqdm", None), ("Pillow", None),
    ("matplotlib", None), ("seaborn", None), ("scipy", None),
    ("opencv-python", None), ("av", None), ("torchvision", None),
]


def require_extraction_dependencies():
    """Fail only when inference is requested, not for empty/cache-only runs."""
    missing = []
    for distribution, wanted in required_distributions:
        try:
            installed = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if installed is None or (wanted is not None and installed != wanted):
            missing.append(f"{distribution}" + (f"=={wanted}" if wanted else ""))
    if torch is None:
        missing.append("torch (CUDA 12.8+ build)")
    if missing:
        raise RuntimeError(
            "Missing or incompatible inference packages: " + ", ".join(missing)
            + ". Activate tsp on the CUDA host and run: python -m pip install -r requirements.txt"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Video candidates exist, but CUDA is unavailable; no inference was started.")
    if torch.version.cuda is None or tuple(map(int, torch.version.cuda.split(".")[:2])) < (12, 8):
        raise RuntimeError(f"RTX 5070 Ti requires a CUDA 12.8+ PyTorch runtime; got {torch.version.cuda}.")


try:
    import torch
except ImportError:
    torch = None
if IS_SCRIPT_RUN:
    print("Project root:", LOCAL_PROJECT_ROOT)
    print("Temporary/cache root:", LOCAL_WORK_ROOT)
    print("CUDA torch:", getattr(torch, "__version__", "not installed"), "runtime:", getattr(getattr(torch, "version", None), "cuda", None))

# %% [cell 3]

import hashlib
import json
import math
import os
import shutil
import uuid
import re
import time
import warnings
from collections import Counter
from html import unescape as html_unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit

import numpy as np
import pandas as pd
try:
    import requests
except ImportError:
    requests = None
try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None
from itertools import chain, islice

# tqdm rewrites the current terminal line with carriage returns. When stdout or
# stderr is redirected (for example under nohup), keep logs line-oriented.
# Set GERRIT_COLE_PLAIN_LOG=1 to use line-oriented progress even inside tmux.
PLAIN_LOG_OUTPUT = (
    not (sys.stdout.isatty() and sys.stderr.isatty())
    or os.environ.get("GERRIT_COLE_PLAIN_LOG", "").strip().lower()
    in {"1", "true", "yes", "on"}
)

try:
    import cv2
except ImportError:
    cv2 = None

if __package__:
    from .raw_dataset_support import (
        PartialSegmentDecodeError, SourceVideoReader, extraction_fingerprint,
        source_file_provenance, validate_detection_payload, validate_raw_payload,
    )
    from .inference_runtime import (
        PipelineProfiler, VITPOSE_PREPROCESSING_VERSION, draw_qc_frame,
        prefetch_batches, prefetch_downloads, vitpose_pixels_from_rgb,
    )
    from .v2.metadata import throwing_hand as metadata_throwing_hand
    from .v2.pose_qc import compute_pose_qc
    from .shot_first import (
        anchor_is_ambiguous, evaluate_shot_candidates, infer_camera_view,
        person_candidate_scores, representative_frame_indices, reviewed_manual_camera_view,
        segment_shots,
    )
    from .clip_scene_filter import (
        CLIP_SCENE_FILTER_VERSION, OpenAIClipSceneScorer, classify_shot_scenes,
    )
else:
    from raw_dataset_support import (
        PartialSegmentDecodeError, SourceVideoReader, extraction_fingerprint,
        source_file_provenance, validate_detection_payload, validate_raw_payload,
    )
    from inference_runtime import (
        PipelineProfiler, VITPOSE_PREPROCESSING_VERSION, draw_qc_frame,
        prefetch_batches, prefetch_downloads, vitpose_pixels_from_rgb,
    )
    from v2.metadata import throwing_hand as metadata_throwing_hand
    from v2.pose_qc import compute_pose_qc
    from shot_first import (
        anchor_is_ambiguous, evaluate_shot_candidates, infer_camera_view,
        person_candidate_scores, representative_frame_indices, reviewed_manual_camera_view,
        segment_shots,
    )
    from clip_scene_filter import (
        CLIP_SCENE_FILTER_VERSION, OpenAIClipSceneScorer, classify_shot_scenes,
    )


def display(value):
    """Print notebook tables and close figures after they have been saved."""
    if isinstance(value, pd.DataFrame):
        print(value.to_string(index=False))
    elif isinstance(value, pd.Series):
        print(value.to_string())
    elif hasattr(value, "savefig"):
        plt.close(value)
    else:
        print(value)


def _fsync_path(path):
    """Flush a completed temporary file before its atomic rename."""
    with open(path, "rb+") as handle:
        os.fsync(handle.fileno())


def atomic_to_csv(frame, path, **kwargs):
    """Replace a Drive CSV snapshot only after its complete temporary write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    frame.to_csv(temporary, **kwargs)
    _fsync_path(temporary)
    os.replace(temporary, path)
    return path


def atomic_write_text(path, text, encoding="utf-8"):
    """Write text/config files by same-directory temp file and atomic rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with open(temporary, "w", encoding=encoding) as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return path


def atomic_save_npz(path, **arrays):
    """Make an NPZ visible only after the full compressed archive is written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with open(temporary, "wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return path


def atomic_save_figure(figure, path, **kwargs):
    """Save a figure to a same-extension temp file before replacing its Drive artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".part" + path.suffix)
    figure.savefig(temporary, format=path.suffix.lstrip("."), **kwargs)
    _fsync_path(temporary)
    os.replace(temporary, path)
    return path


def atomic_cv2_imwrite(path, image, params=None):
    """Atomically save an OpenCV image; keep a codec-recognized file suffix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".part" + path.suffix)
    if not cv2.imwrite(str(temporary), image, params or []):
        return False
    _fsync_path(temporary)
    os.replace(temporary, path)
    return True


def verify_local_checkpoint_storage(root):
    """Verify atomic local SSD checkpoint writes before downloads."""
    root = Path(root)
    probe = root / (".checkpoint_write_test_" + uuid.uuid4().hex)
    probe.mkdir(parents=True, exist_ok=False)
    try:
        npz_path = atomic_save_npz(
            probe / "probe.npz",
            video_id=np.asarray("storage_probe"),
            values=np.arange(6, dtype=np.int32),
        )
        with np.load(npz_path, allow_pickle=False) as archive:
            assert str(archive["video_id"].item()) == "storage_probe"
            assert np.array_equal(archive["values"], np.arange(6, dtype=np.int32))
        csv_path = atomic_to_csv(pd.DataFrame([{"video_id": "storage_probe", "status": "success"}]), probe / "manifest.csv", index=False)
        assert pd.read_csv(csv_path).loc[0, "status"] == "success"
        json_path = atomic_write_text(probe / "config.json", json.dumps({"ok": True}) + "\n")
        assert json.loads(json_path.read_text(encoding="utf-8"))["ok"] is True
    finally:
        for path in probe.iterdir():
            path.unlink(missing_ok=True)
        probe.rmdir()
    print("Local checkpoint storage verified: NPZ + CSV + JSON atomic writes")


# Discover CUDA early, but require the supported accelerator only when there
# are actual clips to extract. Empty metadata/cache runs must not load models.
CUDA_AVAILABLE = bool(RUN_VIDEO_EXTRACTION and torch is not None and torch.cuda.is_available())
MPS_AVAILABLE = bool(RUN_VIDEO_EXTRACTION and torch is not None and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
DEVICE = torch.device("cuda:0") if CUDA_AVAILABLE else (torch.device("cpu") if torch is not None else "cpu")
DETECTOR_DEVICE = POSE_DEVICE = DEVICE
GPU_NAME = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else "unavailable"
GPU_CAPABILITY = torch.cuda.get_device_capability(0) if CUDA_AVAILABLE else (0, 0)
if CUDA_AVAILABLE and GPU_CAPABILITY < (12, 0):
    print(f"CUDA device capability {GPU_CAPABILITY} is below the RTX 5070 Ti target.")
if CUDA_AVAILABLE and "5070" not in GPU_NAME.upper():
    print(f"알림: 예상 GPU는 RTX 5070 Ti지만 감지된 장치는 {GPU_NAME!r}입니다.")
# Avoid CPU oversubscription: video decoding and Pillow/NumPy preprocessing share the 8-core CPU.
if RUN_VIDEO_EXTRACTION and torch is not None:
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    if CUDA_AVAILABLE:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
if RUN_VIDEO_EXTRACTION and cv2 is not None:
    cv2.setNumThreads(4)
if IS_SCRIPT_RUN:
    print("Local GPU:", GPU_NAME, "| capability:", GPU_CAPABILITY, "| CUDA:", getattr(getattr(torch, "version", None), "cuda", None))
    print("CPU worker threads:", "configured for extraction" if RUN_VIDEO_EXTRACTION else "default")

# Fail before metadata/video downloads if no accelerator is usable.
person_processor = person_model = pose_processor = pose_model = None
PERSON_LABEL_ID = None
if IS_SCRIPT_RUN:
    print("GPU backend:", getattr(DEVICE, "type", str(DEVICE)))
    print("Python notebook environment ready")
    print("pandas:", pd.__version__, "NumPy:", np.__version__)

# %% [cell 4]
# Dataset identity, extraction settings, and raw stores.
DATASET_ID = "hbfreed/Picklebot-2M"
PARQUET_API = "https://datasets-server.huggingface.co/parquet"


def _filter_values(values):
    """Accept optional iterables, CSV selectors, or JSON arrays; empty means all."""
    if values is None:
        return ()
    if isinstance(values, str):
        values = json.loads(values) if values.lstrip().startswith("[") else values.split(",")
    elif isinstance(values, (int, float)):
        values = (values,)
    return tuple(str(value).strip() for value in values if value is not None and str(value).strip())


LEGACY_GERRIT_COLE_FF_SI_PRESET = {
    "pitcher_names": ("Gerrit Cole",), "hands": ("R",), "pitch_types": ("FF", "SI"),
}
LEGACY_GERRIT_COLE_FF_SI = _env_enabled("PICKLEBOT_LEGACY_GERRIT_COLE_FF_SI")
SELECTION_PRESET = LEGACY_GERRIT_COLE_FF_SI_PRESET if LEGACY_GERRIT_COLE_FF_SI else {}
TARGET_PITCHER_IDS = _filter_values(os.environ.get("PICKLEBOT_PITCHER_IDS"))
TARGET_PITCHER_NAMES = _filter_values(os.environ.get("PICKLEBOT_PITCHER_NAMES", SELECTION_PRESET.get("pitcher_names")))
TARGET_HANDS = tuple(value.upper() for value in _filter_values(os.environ.get("PICKLEBOT_HANDS", SELECTION_PRESET.get("hands"))))
TARGET_PITCH_TYPES = tuple(value.upper() for value in _filter_values(os.environ.get("PICKLEBOT_PITCH_TYPES", SELECTION_PRESET.get("pitch_types"))))
TARGET_SEASONS = _filter_values(os.environ.get("PICKLEBOT_SEASONS"))
# Retain the old singular names for run metadata and legacy artifact fallbacks.
TARGET_PITCHER_NAME = TARGET_PITCHER_NAMES[0] if len(TARGET_PITCHER_NAMES) == 1 else ""
TARGET_PITCHER_LABEL = "Cole, Gerrit(R)" if TARGET_PITCHER_NAMES == ("Gerrit Cole",) else TARGET_PITCHER_NAME
TARGET_THROWING_HAND = TARGET_HANDS[0] if len(TARGET_HANDS) == 1 else None
SAMPLE_LIMIT = int(os.environ["PICKLEBOT_SAMPLE_LIMIT"]) if os.environ.get("PICKLEBOT_SAMPLE_LIMIT", "").strip() else None
if SAMPLE_LIMIT is not None and SAMPLE_LIMIT < 0:
    raise ValueError("PICKLEBOT_SAMPLE_LIMIT must be non-negative or omitted")
if set(TARGET_HANDS) - {"R", "L"}:
    raise ValueError("PICKLEBOT_HANDS must contain only R and/or L")
MAX_SAMPLES_PER_PITCH = None  # None attempts every eligible candidate. Counts below are always pre-cap.
RANDOM_SEED = int(os.environ.get("PICKLEBOT_SEED", "2026"))


def configured_selection():
    """Environment selectors used by the direct-script compatibility entry point."""
    return {
        "pitcher_ids": TARGET_PITCHER_IDS, "pitcher_names": TARGET_PITCHER_NAMES,
        "hands": TARGET_HANDS, "pitch_types": TARGET_PITCH_TYPES,
        "seasons": TARGET_SEASONS, "sample_limit": SAMPLE_LIMIT, "seed": RANDOM_SEED,
    }


def _load_pitcher_selector_v2():
    """Load the selector in both package imports and direct-script execution."""
    if __package__:
        from .pitcher_selector_v2 import apply_selector_to_detection_records
    else:
        # The direct compatibility script lives beside this module. Importing
        # through the package name would resolve this file as `timeseriesdataset`.
        from pitcher_selector_v2 import apply_selector_to_detection_records
    return apply_selector_to_detection_records


KEYPOINT_CONFIDENCE_THRESHOLD = 0.30
RESUME_FROM_CHECKPOINTS = True  # Skip valid completed clips; retry failed or missing ones.
FORCE_REPROCESS = os.environ.get("PICKLEBOT_FORCE_REPROCESS", "0").strip() == "1"
RAW_ONLY_MODE = True
# Video files are extraction intermediates; retain them only by explicit opt-in.
def _keep_video_cache(setting: str | None) -> bool:
    return setting is not None and setting.strip() == "1"


KEEP_RAW_VIDEOS = _keep_video_cache(os.environ.get("PICKLEBOT_RETAIN_VIDEO_CACHE"))
REQUIRE_CACHED_VIDEO = _env_enabled("PICKLEBOT_REQUIRE_CACHED_VIDEO")
EXTRACTION_MODE = os.environ.get("PICKLEBOT_EXTRACTION_MODE", "optimized").strip().casefold()
if EXTRACTION_MODE not in {"legacy", "optimized", "shot_first"}:
    raise ValueError("PICKLEBOT_EXTRACTION_MODE must be 'legacy', 'optimized', or 'shot_first'.")
PITCHER_SELECTOR_VERSION = os.environ.get("PICKLEBOT_PITCHER_SELECTOR_VERSION", "legacy").strip().casefold()
if PITCHER_SELECTOR_VERSION not in {"legacy", "v2"}:
    raise ValueError("PICKLEBOT_PITCHER_SELECTOR_VERSION must be 'legacy' or 'v2'.")
if PITCHER_SELECTOR_VERSION == "v2" and EXTRACTION_MODE == "shot_first":
    raise ValueError("Pitcher Selector v2 currently requires full-video detections; use legacy or optimized extraction mode.")
CLIP_SCENE_FILTER_ENABLED = _env_enabled("PICKLEBOT_CLIP_SCENE_FILTER")
if CLIP_SCENE_FILTER_ENABLED and EXTRACTION_MODE != "shot_first":
    raise ValueError("PICKLEBOT_CLIP_SCENE_FILTER=1 requires PICKLEBOT_EXTRACTION_MODE=shot_first.")
CLIP_SCENE_CHECKPOINT = Path(os.environ.get(
    "PICKLEBOT_CLIP_CHECKPOINT", str(Path.home() / ".cache" / "clip" / "ViT-B-32.pt")
)).expanduser()
CLIP_SCENE_MARGIN = float(os.environ.get("PICKLEBOT_CLIP_SCENE_MARGIN", "0.03"))
CLIP_SCENE_CONSENSUS = float(os.environ.get("PICKLEBOT_CLIP_SCENE_CONSENSUS", "0.70"))
CLIP_SCENE_MIN_CLASSIFIED_FRACTION = float(os.environ.get(
    "PICKLEBOT_CLIP_SCENE_MIN_CLASSIFIED_FRACTION", "0.60"
))
CLIP_SCENE_CUT_THRESHOLD = float(os.environ.get("PICKLEBOT_CLIP_SCENE_CUT_THRESHOLD", "0.30"))
CLIP_SCENE_CUT_MERGE_WINDOW_FRAMES = int(os.environ.get(
    "PICKLEBOT_CLIP_SCENE_CUT_MERGE_WINDOW_FRAMES", "12"
))
CLIP_SCENE_SCORER = None
if CLIP_SCENE_FILTER_ENABLED and ("clip", None) not in required_distributions:
    required_distributions.append(("clip", None))
IMPORT_EXISTING_CHECKPOINTS = IS_SCRIPT_RUN and _env_enabled("PICKLEBOT_IMPORT_EXISTING_CHECKPOINTS")
# Optional previous-run folder; configure GERRIT_COLE_SOURCE_OUTPUT_ROOT in WSL if needed.
SOURCE_OUTPUT_ROOT = Path(os.environ.get("PICKLEBOT_SOURCE_OUTPUT_ROOT", os.environ.get("GERRIT_COLE_SOURCE_OUTPUT_ROOT", str(LOCAL_PROJECT_ROOT / "source_checkpoints")))).expanduser()
# Optional checkpoint ZIP; override with GERRIT_COLE_SOURCE_CHECKPOINT_ZIP if needed.
SOURCE_CHECKPOINT_ZIP = Path(os.environ.get("PICKLEBOT_SOURCE_CHECKPOINT_ZIP", os.environ.get("GERRIT_COLE_SOURCE_CHECKPOINT_ZIP", str(LOCAL_PROJECT_ROOT / "gerrit_cole_ff_si_mac_checkpoints.zip")))).expanduser()
CHECKPOINT_IMPORT_WORK_ROOT = LOCAL_WORK_ROOT / "checkpoint_import"
INFERENCE_VERSION = "rtdetr_vitpose_picklebot2m_source_pts_v2"
RESUME_COMPATIBLE_INFERENCE_VERSIONS = {INFERENCE_VERSION}
USE_CUDA_FP16 = True
DETECTOR_MODEL_REVISION = os.environ.get("PICKLEBOT_DETECTOR_REVISION") or None
VITPOSE_MODEL_REVISION = os.environ.get("PICKLEBOT_VITPOSE_REVISION") or None
VITPOSE_CHECKPOINT = "usyd-community/vitpose-base-simple"
DETECTOR_CHECKPOINT = "PekingU/rtdetr_r50vd_coco_o365"
DETECTOR_CUDA_TORCHVISION_PREPROCESS = os.environ.get("PICKLEBOT_CUDA_TORCHVISION_PREPROCESS", "0").strip() == "1"
DETECTOR_PREPROCESSING_REQUESTED = (
    "transformers_torchvision_cuda_optional"
    if DETECTOR_CUDA_TORCHVISION_PREPROCESS else "transformers_numpy_processor"
)
DETECTOR_PREPROCESSING_BACKEND = "not_initialized"
DETECTOR_PREPROCESSING_FINGERPRINT_BACKEND = "not_initialized"
DETECTOR_PREPROCESSING_FALLBACK_REASON = ""
DETECTOR_PREPROCESSING_BATCHES_IN_CLIP = 0
FRAME_STEP = 1  # Preserve every source frame.
DETECTOR_BATCH_SIZE = 16
POSE_BATCH_SIZE = 32
ACTIVE_BATCH_SIZES = {"RT-DETR": DETECTOR_BATCH_SIZE, "ViTPose": POSE_BATCH_SIZE}
PERSON_DETECTION_THRESHOLD = 0.25
MIN_POSE_VALID_RATIO = 0.25
MIN_CONFIDENT_POSE_FRAME_RATIO = 0.25
MIN_THROWING_ARM_CONFIDENT_RATIO = 0.25
SEGMENT_MIN_DETECTOR_CONFIDENCE = 0.35
SEGMENT_DROP_PERSIST_SECONDS = 0.5
SEGMENT_MIN_STABLE_SECONDS = 1.0
SEGMENT_MIN_VALID_RATIO = 0.50
SCENE_CUT_HISTOGRAM_THRESHOLD = 0.55
MAX_VIDEO_BYTES = 80 * 1024 * 1024
PITCHER_PERSON_INDEX_OVERRIDE = {}  # video_id -> RT-DETR person ID at the source middle frame
VIDEO_SEGMENT_OVERRIDE = {}  # video_id -> inclusive (start_frame, end_frame)
CAMERA_VIEW_OVERRIDE = {}  # video_id -> reviewed view; unknown remains unknown otherwise
PITCHER_MOUND_ROI_NORMALIZED = (0.05, 0.62, 0.65, 1.00)
PITCHER_SELECTION_VERSION = "mound_roi_v1"
SHOT_FIRST_VERSION = "cpu_histogram_sparse_proposal_dense_selected_shots_v2"
SHOT_FIRST_SHORT_SHOT_MIN_FRAMES = 6
SHOT_FIRST_SCENE_CUT_UNCERTAINTY_MARGIN = 0.05
SHOT_FIRST_PROBE_RATE_HZ = 5.0
SAVE_SEGMENT_DETECTION_PREVIEWS = False  # Render sampled/review clips; full machine trace is always retained.
SAVE_QC_FRAMES = False  # Render only through explicit per-clip QC requests.
QC_VISUALIZATION_PER_PITCH_SEASON = 2
QC_IMAGE_POLICY = "on_demand_v1"
DOWNLOAD_PREFETCH_WORKERS = max(1, int(os.environ.get("PICKLEBOT_DOWNLOAD_WORKERS", "4")))
DOWNLOAD_PREFETCH_AHEAD = min(
    DOWNLOAD_PREFETCH_WORKERS,
    max(1, int(os.environ.get("PICKLEBOT_DOWNLOAD_AHEAD", str(DOWNLOAD_PREFETCH_WORKERS)))),
)
DECODE_PREFETCH_FRAMES = 2
VIDEO_SOURCE_LOOKAHEAD = 1
COMPILE_MODELS = os.environ.get("PICKLEBOT_COMPILE_MODELS", "0").strip() == "1"
CUDA_EVENT_PROFILING = os.environ.get("PICKLEBOT_CUDA_EVENT_PROFILING", "0").strip() == "1"

OUTPUT_ROOT = LOCAL_PROJECT_ROOT
METADATA_DIR = OUTPUT_ROOT / "metadata"
RAW_KEYPOINT_DIR = OUTPUT_ROOT / "raw/keypoints"
DETECTION_DIR = OUTPUT_ROOT / "raw/detections"
VIDEO_CACHE_DIR = Path(os.environ.get(
    "PICKLEBOT_VIDEO_CACHE_DIR", str(LOCAL_WORK_ROOT / "video_cache")
)).expanduser()
QC_DIR = OUTPUT_ROOT / "qc/frames"
SOURCE_FRAME_DIR = QC_DIR / "source_frames"
VISUALIZATION_DIR = OUTPUT_ROOT / ("GerritCole_visualization" if LEGACY_GERRIT_COLE_FF_SI else "visualization")
POSE_OVERLAY_DIR = VISUALIZATION_DIR / "raw_pose_qc"
KEYPOINT_DIR = RAW_KEYPOINT_DIR
OUTPUT_DIR = OUTPUT_ROOT
MANIFEST_PATH = OUTPUT_ROOT / "raw/manifest.csv"
PREFLIGHT_PATH = METADATA_DIR / "video_link_preflight.csv"
PIPELINE_VERSION = INFERENCE_VERSION
RUN_ID = uuid.uuid4().hex
RUN_CONFIG_DIR = OUTPUT_ROOT / "configs" / "runs"
MODEL_REVISIONS = {
    "detector_model": DETECTOR_MODEL_REVISION,
    "detector_processor": DETECTOR_MODEL_REVISION,
    "pose_model": VITPOSE_MODEL_REVISION,
    "pose_processor": VITPOSE_MODEL_REVISION,
}
MODEL_COMPILE_STATUS = {"detector": "disabled", "pose": "disabled"}
VIDEO_DOWNLOAD_INFO = {}
PIPELINE_PROFILER = None

if IS_SCRIPT_RUN:
    for directory in [METADATA_DIR, RAW_KEYPOINT_DIR, DETECTION_DIR, VIDEO_CACHE_DIR, QC_DIR, SOURCE_FRAME_DIR, VISUALIZATION_DIR, POSE_OVERLAY_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    print("Dataset:", DATASET_ID, "| pitchers:", TARGET_PITCHER_NAMES or "all", "| pitches:", TARGET_PITCH_TYPES or "all")
    print("Sample limit:", SAMPLE_LIMIT, "| metadata download enabled:", RUN_METADATA_DOWNLOAD)
    print("RTX 5070 Ti batching:", DETECTOR_BATCH_SIZE, "detector /", POSE_BATCH_SIZE, "pose | FP16:", USE_CUDA_FP16)
    verify_local_checkpoint_storage(OUTPUT_ROOT)


def plain_json_value(value):
    """Convert configuration values using only native JSON-compatible types."""
    if isinstance(value, dict):
        return {str(key): plain_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return plain_json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def package_versions():
    versions = {}
    for distribution in ("torch", "torchvision", "transformers", "clip", "numpy", "pandas", "pyarrow", "opencv-python", "av", "scipy"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


def current_run_config():
    return {
        "run_id": RUN_ID,
        "dataset_id": DATASET_ID,
        "dataset_metadata_revision": globals().get("metadata_dataset_revision"),
        "metadata_dataset_revision_verified": globals().get("metadata_revision_verified", False),
        "metadata_identity_kind": globals().get("metadata_identity", {}).get("identity_kind"),
        "metadata_descriptor_fingerprint": globals().get("metadata_descriptor_fingerprint"),
        "metadata_filter_fingerprint": globals().get("metadata_filter_fingerprint"),
        "pitcher_label": TARGET_PITCHER_LABEL,
        "throwing_hand": TARGET_THROWING_HAND,
        "pitch_types": list(TARGET_PITCH_TYPES),
        "selection_filters": configured_selection(),
        "inference_version": INFERENCE_VERSION,
        "detector_checkpoint": DETECTOR_CHECKPOINT,
        "detector_requested_revision": DETECTOR_MODEL_REVISION,
        "detector_model_revision": MODEL_REVISIONS.get("detector_model"),
        "detector_processor_revision": MODEL_REVISIONS.get("detector_processor"),
        "vitpose_checkpoint": VITPOSE_CHECKPOINT,
        "vitpose_requested_revision": VITPOSE_MODEL_REVISION,
        "vitpose_model_revision": MODEL_REVISIONS.get("pose_model"),
        "vitpose_processor_revision": MODEL_REVISIONS.get("pose_processor"),
        "frame_step": FRAME_STEP,
        "detector_batch_size": DETECTOR_BATCH_SIZE,
        "pose_batch_size": POSE_BATCH_SIZE,
        "active_batch_sizes_after_oom": dict(ACTIVE_BATCH_SIZES),
        "model_compile_status": dict(MODEL_COMPILE_STATUS),
        "cuda_fp16": USE_CUDA_FP16,
        "precision": "fp16_forward_fp32_pose_postprocess" if USE_CUDA_FP16 else "fp32",
        "detector_preprocessing_requested": globals().get("DETECTOR_PREPROCESSING_REQUESTED", "not_initialized"),
        "detector_preprocessing_mode": globals().get("DETECTOR_PREPROCESSING_FINGERPRINT_BACKEND", "not_initialized"),
        "detector_preprocessing_backend": globals().get("DETECTOR_PREPROCESSING_BACKEND", "not_initialized"),
        "detector_preprocessing_fallback_reason": globals().get("DETECTOR_PREPROCESSING_FALLBACK_REASON", ""),
        "cuda_torchvision_preprocessing_requested": globals().get("DETECTOR_CUDA_TORCHVISION_PREPROCESS", False),
        "pose_preprocessing_version": VITPOSE_PREPROCESSING_VERSION,
        "torch_compile_requested": COMPILE_MODELS,
        "download_prefetch": {"workers": DOWNLOAD_PREFETCH_WORKERS, "max_ahead": DOWNLOAD_PREFETCH_AHEAD},
        "decode_prefetch_frames": DECODE_PREFETCH_FRAMES,
        "next_video_cpu_lookahead": VIDEO_SOURCE_LOOKAHEAD,
        "extraction_mode": EXTRACTION_MODE,
        "pitcher_selector_version": PITCHER_SELECTOR_VERSION,
        "shot_first_version": SHOT_FIRST_VERSION if EXTRACTION_MODE == "shot_first" else None,
        "keep_video_cache": KEEP_RAW_VIDEOS,
        "require_cached_video": REQUIRE_CACHED_VIDEO,
        "video_cache_dir": str(VIDEO_CACHE_DIR),
        "cuda_event_profiling": CUDA_EVENT_PROFILING,
        "qc_image_policy": QC_IMAGE_POLICY,
        "backend": str(DEVICE),
        "python_version": sys.version.split()[0],
        "cuda_runtime": getattr(getattr(torch, "version", None), "cuda", None),
        "gpu_name": GPU_NAME,
        "library_versions": package_versions(),
        "pose_preprocessing": "ViTPose processor affine and normalization via OpenCV; raw coordinates restored by model processor",
        "camera_view_override": CAMERA_VIEW_OVERRIDE,
        "person_index_overrides": PITCHER_PERSON_INDEX_OVERRIDE,
        "segment_overrides": VIDEO_SEGMENT_OVERRIDE,
        "roi_normalized": PITCHER_MOUND_ROI_NORMALIZED,
        "shot_first_short_shot_min_frames": SHOT_FIRST_SHORT_SHOT_MIN_FRAMES,
        "shot_first_cut_uncertainty_margin": SHOT_FIRST_SCENE_CUT_UNCERTAINTY_MARGIN,
        "shot_first_probe_rate_hz": SHOT_FIRST_PROBE_RATE_HZ,
        "thresholds": {
            "person_detection": PERSON_DETECTION_THRESHOLD,
            "segment_detection": SEGMENT_MIN_DETECTOR_CONFIDENCE,
            "keypoint_confidence": KEYPOINT_CONFIDENCE_THRESHOLD,
            "minimum_pose_valid_ratio": MIN_POSE_VALID_RATIO,
            "minimum_confident_pose_frame_ratio": MIN_CONFIDENT_POSE_FRAME_RATIO,
            "minimum_throwing_arm_confident_ratio": MIN_THROWING_ARM_CONFIDENT_RATIO,
            "segment_drop_persistence_seconds": SEGMENT_DROP_PERSIST_SECONDS,
            "segment_min_stable_seconds": SEGMENT_MIN_STABLE_SECONDS,
            "segment_min_valid_ratio": SEGMENT_MIN_VALID_RATIO,
            "scene_cut_histogram": SCENE_CUT_HISTOGRAM_THRESHOLD,
            "multiple_eligible_segments_require_review": True,
        },
        "resume_from_checkpoints": RESUME_FROM_CHECKPOINTS,
        "force_reprocess": FORCE_REPROCESS,
        "metadata_download_enabled": RUN_METADATA_DOWNLOAD,
        "video_link_preflight_enabled": RUN_VIDEO_LINK_PREFLIGHT,
    }


def persist_run_config(stage="configured"):
    payload = plain_json_value(current_run_config())
    payload["stage"] = stage
    config_path = RUN_CONFIG_DIR / f"{RUN_ID}.json"
    atomic_write_text(config_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    atomic_write_text(OUTPUT_ROOT / "configs" / "active_run.json", json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return config_path


def load_checkpoint_pair(model_loader, processor_loader, checkpoint, requested_revision=None):
    """Resolve one immutable Hub commit, then load model and processor from it."""
    requested = str(requested_revision).strip() if requested_revision else None
    if requested and re.fullmatch(r"[0-9a-fA-F]{40,64}", requested):
        model_revision = requested.lower()
    else:
        try:
            from huggingface_hub import HfApi

            resolved = HfApi().model_info(
                checkpoint, revision=requested or "main", timeout=30
            ).sha
        except Exception as exc:
            raise RuntimeError(
                f"Could not resolve an immutable Hugging Face commit for {checkpoint} "
                f"(requested revision: {requested or 'main'}): {type(exc).__name__}: {exc}"
            ) from exc
        if not resolved or not re.fullmatch(r"[0-9a-fA-F]{40,64}", str(resolved)):
            raise RuntimeError(
                f"Hugging Face returned no valid immutable commit for {checkpoint} "
                f"(requested revision: {requested or 'main'})."
            )
        model_revision = str(resolved).lower()

    model = model_loader.from_pretrained(checkpoint, revision=model_revision)
    loaded_revision = getattr(getattr(model, "config", None), "_commit_hash", None)
    if loaded_revision and str(loaded_revision).lower() != model_revision:
        raise RuntimeError(
            f"{checkpoint} loaded model commit {loaded_revision} differs from pinned commit {model_revision}."
        )
    processor = processor_loader.from_pretrained(checkpoint, revision=model_revision)
    processor_revision = getattr(processor, "_commit_hash", None)
    init_kwargs = getattr(processor, "init_kwargs", None) or {}
    if not processor_revision and hasattr(init_kwargs, "get"):
        processor_revision = init_kwargs.get("_commit_hash")
    if processor_revision and str(processor_revision).lower() != model_revision:
        raise RuntimeError(
            f"{checkpoint} processor commit {processor_revision} differs from model commit {model_revision}."
        )
    # The loader received the exact resolved commit above. Record that pinned
    # request when Transformers omits commit metadata on the processor object.
    return model, processor, model_revision, str(processor_revision or model_revision).lower()


def make_pipeline_profiler(profiler_class, device):
    """Construct the profiler with CUDA event synchronization disabled by default."""
    return profiler_class(cuda_events=CUDA_EVENT_PROFILING, cuda_device=device)


def set_detector_preprocessing_status(backend, fallback_reason=""):
    """Persist the selected detector preprocessing path, including optional GPU fallback."""
    global DETECTOR_PREPROCESSING_BACKEND, DETECTOR_PREPROCESSING_FINGERPRINT_BACKEND
    global DETECTOR_PREPROCESSING_FALLBACK_REASON
    backend = str(backend)
    fallback_reason = str(fallback_reason)
    changed = (
        DETECTOR_PREPROCESSING_BACKEND != backend
        or DETECTOR_PREPROCESSING_FALLBACK_REASON != fallback_reason
    )
    DETECTOR_PREPROCESSING_BACKEND = backend
    DETECTOR_PREPROCESSING_FINGERPRINT_BACKEND = backend
    DETECTOR_PREPROCESSING_FALLBACK_REASON = fallback_reason
    if changed and "persist_run_config" in globals():
        persist_run_config("detector_preprocessing_resolved")


# Persist the immutable run identity and requested settings before metadata access.
if IS_SCRIPT_RUN:
    persist_run_config("configured_before_metadata")

if IMPORT_EXISTING_CHECKPOINTS:
    import shutil
    import zipfile
    from pathlib import PurePosixPath

    def find_checkpoint_keypoint_dir(root):
        keypoint_root = Path(root) / "raw" / "keypoints"
        candidates = (
            keypoint_root / INFERENCE_VERSION,
            keypoint_root / "rtdetr_vitpose_picklebot2m_v1",
            keypoint_root,
        )
        for candidate in candidates:
            if candidate.is_dir() and any(candidate.glob("*.npz")):
                return candidate
        return next((candidate for candidate in candidates if candidate.is_dir()), keypoint_root)

    source_root = SOURCE_OUTPUT_ROOT
    source_manifest = source_root / "raw/manifest.csv"
    source_keys = find_checkpoint_keypoint_dir(source_root)
    if not source_manifest.exists() and SOURCE_CHECKPOINT_ZIP.exists():
        shutil.rmtree(CHECKPOINT_IMPORT_WORK_ROOT, ignore_errors=True)
        CHECKPOINT_IMPORT_WORK_ROOT.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(SOURCE_CHECKPOINT_ZIP) as archive:
            for member in archive.infolist():
                member_path = PurePosixPath(member.filename)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError(f"Unsafe path in checkpoint ZIP: {member.filename}")
            archive.extractall(CHECKPOINT_IMPORT_WORK_ROOT)
        matches = list(CHECKPOINT_IMPORT_WORK_ROOT.rglob("raw/manifest.csv"))
        if matches:
            source_manifest = matches[0]
            source_root = source_manifest.parent.parent
            source_keys = find_checkpoint_keypoint_dir(source_root)
    # Import earlier versioned output layouts without removing the source files.
    legacy_roots = dict.fromkeys((
        LOCAL_PROJECT_ROOT / "outputs" / f"gerrit_cole_ff_si_{INFERENCE_VERSION}",
        Path.home() / "GerritCole_5070Ti" / "outputs" / f"gerrit_cole_ff_si_{INFERENCE_VERSION}",
    ))
    for legacy_root in legacy_roots:
        legacy_manifest = legacy_root / "raw/manifest.csv"
        if not source_manifest.exists() and legacy_manifest.exists():
            source_root = legacy_root
            source_manifest = legacy_manifest
            source_keys = find_checkpoint_keypoint_dir(source_root)
            break
    if source_manifest.exists() and source_keys.exists():
        imported = 0
        for source_file in source_keys.glob("*.npz"):
            destination = RAW_KEYPOINT_DIR / source_file.name
            if not destination.exists():
                shutil.copy2(source_file, destination)
                imported += 1

        # Keep the local run self-contained; source Drive files remain untouched.
        folder_map = {
            "metadata": "metadata",
            "qc": "qc",
            "configs": "configs",
            "raw/detections": "raw/detections",
        }
        for source_name, destination_name in folder_map.items():
            source_folder = source_root / source_name
            if source_folder.exists():
                for source_file in source_folder.rglob("*"):
                    if source_file.is_file():
                        destination = OUTPUT_ROOT / destination_name / source_file.relative_to(source_folder)
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        if not destination.exists():
                            shutil.copy2(source_file, destination)

        imported_manifest = pd.read_csv(source_manifest)
        if MANIFEST_PATH.exists():
            current_manifest = pd.read_csv(MANIFEST_PATH)
            imported_manifest = pd.concat([imported_manifest, current_manifest], ignore_index=True, sort=False)
            if "video_id" in imported_manifest.columns:
                imported_manifest = imported_manifest.drop_duplicates("video_id", keep="last")
        for index, row in imported_manifest.iterrows():
            video_id = str(row.get("video_id", ""))
            local_keypoint = RAW_KEYPOINT_DIR / f"{video_id}.npz"
            if video_id and local_keypoint.exists():
                imported_manifest.at[index, "keypoint_file"] = str(local_keypoint)
        atomic_to_csv(imported_manifest, MANIFEST_PATH, index=False)
        print("Imported checkpoint NPZ files:", imported, "new files")
        print("Resuming from local manifest:", MANIFEST_PATH)
    else:
        print("No checkpoint source found. Starting with a fresh local manifest.")

# %% [markdown]
# ## 2. Dataset: Picklebot-2M 메타데이터 구조 확인

# %% [cell 6]
CACHE_DIR = METADATA_DIR / "picklebot2m_metadata_cache"
if IS_SCRIPT_RUN:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
PARQUET_DATASET_COMMIT = None


def parquet_snapshot_identity(file_infos, explicit_revision=None):
    """Describe a Parquet snapshot without treating mutable URLs or sizes as identity."""
    records = []
    for item in file_infos:
        records.append({
            key: item.get(key)
            for key in ("split", "filename", "size", "url", "etag", "sha256", "last_modified")
        })
    records.sort(key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
    descriptor_fingerprint = hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    candidate_revision = str(explicit_revision or "").strip()
    if re.fullmatch(r"[0-9a-fA-F]{40,64}", candidate_revision):
        return {
            "dataset_revision": candidate_revision.lower(),
            "identity_kind": "dataset_commit",
            "revision_verified": True,
            "descriptor_fingerprint": descriptor_fingerprint,
        }

    shard_digests = [str(item.get("sha256", "")).strip().lower() for item in records]
    if records and all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in shard_digests):
        shard_identity = [
            {"split": item.get("split"), "filename": item.get("filename"), "sha256": digest}
            for item, digest in zip(records, shard_digests)
        ]
        revision = hashlib.sha256(
            json.dumps(shard_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return {
            "dataset_revision": revision,
            "identity_kind": "parquet_sha256_set",
            "revision_verified": True,
            "descriptor_fingerprint": descriptor_fingerprint,
        }
    return {
        "dataset_revision": None,
        "identity_kind": "unverified_descriptors",
        "revision_verified": False,
        "descriptor_fingerprint": descriptor_fingerprint,
    }

def get_parquet_files():
    """Return only Picklebot-2M Parquet metadata shard descriptors from Dataset Viewer."""
    global PARQUET_DATASET_COMMIT
    if requests is None:
        raise ImportError("Install requests to download Picklebot metadata.")
    response = requests.get(PARQUET_API, params={"dataset": DATASET_ID}, timeout=(10, 60))
    response.raise_for_status()
    payload = response.json()
    headers = getattr(response, "headers", {}) or {}
    commit = headers.get("X-Repo-Commit") or headers.get("X-Revision")
    if not commit and isinstance(payload.get("dataset_info"), dict):
        commit = payload["dataset_info"].get("sha") or payload["dataset_info"].get("revision")
    if not commit:
        commit = payload.get("dataset_revision") or payload.get("revision")
    PARQUET_DATASET_COMMIT = str(commit) if commit else None
    files = payload.get("parquet_files", [])
    if not files:
        raise RuntimeError(f"{DATASET_ID} returned no Parquet metadata shards")
    return files


def download_metadata_shard(file_info, dataset_revision="unversioned", max_attempts=5):
    """Stream/resume a metadata shard; never fetch the Picklebot archive."""
    if requests is None:
        raise ImportError("Install requests to download Picklebot metadata.")
    revision_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(dataset_revision))[:16]
    destination = CACHE_DIR / f"{file_info['split']}_{revision_tag}_{Path(file_info['filename']).name}"
    partial = destination.with_suffix(destination.suffix + ".part")
    expected = int(file_info.get("size", 0) or 0)
    expected_sha = str(file_info.get("sha256", "")).strip().lower()

    def destination_is_verified():
        if not destination.exists() or (expected and destination.stat().st_size != expected):
            return False
        if expected_sha:
            digest = hashlib.sha256()
            with open(destination, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest() == expected_sha
        return True

    if destination_is_verified():
        return destination
    for attempt in range(1, max_attempts + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(file_info["url"], headers=headers, stream=True, timeout=(10, 90)) as response:
                if offset and response.status_code != 206:
                    partial.unlink(missing_ok=True)
                    offset = 0
                    raise IOError("server did not honor resume range; retrying from byte zero")
                response.raise_for_status()
                with open(partial, "ab" if offset else "wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            if not expected or partial.stat().st_size == expected:
                if expected_sha:
                    digest = hashlib.sha256()
                    with open(partial, "rb") as handle:
                        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                            digest.update(chunk)
                    if digest.hexdigest() != expected_sha:
                        partial.unlink(missing_ok=True)
                        raise IOError("metadata shard SHA-256 did not match its descriptor")
                partial.replace(destination)
                return destination
            if partial.stat().st_size > expected:
                partial.unlink(missing_ok=True)
                raise IOError("metadata shard exceeded advertised size")
        except Exception as exc:
            if attempt == max_attempts:
                raise RuntimeError(f"metadata download failed after {max_attempts} attempts: {exc}") from exc
            time.sleep(min(2 ** (attempt - 1), 8))
    raise RuntimeError("unreachable metadata download state")


def inspect_metadata_schema(paths):
    """Inspect observed shard columns and dtypes without assuming optional identifiers."""
    try:
        import pyarrow.dataset as ds
    except ImportError as exc:
        raise ImportError("Install pyarrow in the project environment to inspect Picklebot-2M Parquet.") from exc
    rows = []
    for path in paths:
        dataset = ds.dataset(str(path), format="parquet")
        for field in dataset.schema:
            rows.append({"shard": Path(path).name, "column": field.name, "dtype": str(field.type)})
    schema = pd.DataFrame(rows).drop_duplicates(["shard", "column"]).reset_index(drop=True)
    if schema.empty:
        raise ValueError("No Parquet columns were observed.")
    return schema


def load_picklebot_metadata(paths, *, pitcher_ids=None, pitcher_names=None, hands=None,
                            pitch_types=None, seasons=None, sample_limit=None, seed=RANDOM_SEED):
    """Scan metadata in batches, preserving every source column and optional selectors.

    Omitted/empty selectors mean all rows. The returned DataFrame contains all
    matching source rows; the v2 catalog scanner is preferable for out-of-core
    consumers of an unfiltered full snapshot.
    """
    import pyarrow.dataset as ds
    import pyarrow.compute as pc

    dataset = ds.dataset([str(path) for path in paths], format="parquet")
    columns = set(dataset.schema.names)
    required = {"pitcher", "pitch", "video_link"}
    missing = required - columns
    if missing:
        raise KeyError(f"Picklebot-2M schema is missing required columns: {sorted(missing)}; observed={sorted(columns)}")
    pitches = tuple(value.upper() for value in _filter_values(pitch_types))
    predicate = pc.utf8_upper(pc.utf8_trim_whitespace(ds.field("pitch"))).isin(pitches) if pitches else None
    batches = []
    row_offset = 0
    for batch in dataset.scanner(filter=predicate, batch_size=65536).to_batches():
        frame = batch.to_pandas()
        frame.index = pd.RangeIndex(row_offset, row_offset + len(frame))
        row_offset += len(frame)
        selected = _filter_metadata_rows(frame, pitcher_ids=pitcher_ids, pitcher_names=pitcher_names,
                                         hands=hands, pitch_types=pitches, seasons=seasons)
        if not selected.empty:
            batches.append(selected)
        if sample_limit is not None and batches:
            # Keep only the deterministic reservoir between batches.
            batches = [_apply_sample_limit(pd.concat(batches), sample_limit, seed)]
    frame = pd.concat(batches) if batches else dataset.head(0).to_pandas()
    frame = _apply_sample_limit(frame, sample_limit, seed)
    if "date" not in frame:
        frame["date"] = pd.NA
        warnings.warn("Picklebot-2M schema has no date column; season will be recorded as unknown.")
    return frame


def pitcher_id_column(frame):
    return next((name for name in ("pitcher_id", "pitcherId", "pitcher_mlbam_id") if name in frame.columns), None)


def _normalise_name(value):
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def _row_throwing_hand(row):
    for column in ("p_throws", "throwing_hand", "pitcher_hand"):
        value = row.get(column, None)
        if value is None or pd.isna(value):
            continue
        value = str(value).strip().upper()
        if value in {"R", "RIGHT", "RIGHT-HANDED"}:
            return "R"
        if value in {"L", "LEFT", "LEFT-HANDED"}:
            return "L"
    text = str(row.get("pitcher", ""))
    match = re.search(r"\(\s*([RL])\s*\)\s*$", text, flags=re.IGNORECASE)
    return match.group(1).upper() if match else "unknown"


def _name_tokens(value):
    value = re.sub(r"\s*\(\s*[RL]\s*\)\s*$", "", str(value), flags=re.IGNORECASE)
    return tuple(sorted(re.findall(r"[a-z0-9]+", value.casefold())))


def _identifier_text(value):
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"^([0-9]+)\.0+$", r"\1", str(value).strip())


def _metadata_seasons(frame):
    dates = frame["date"] if "date" in frame else pd.Series(pd.NA, index=frame.index)
    seasons = pd.to_datetime(dates, errors="coerce").dt.year.astype("Int64").astype(str).replace("<NA>", "unknown")
    source = next((column for column in ("season", "game_year") if column in frame), None)
    if source:
        observed = frame[source].map(_identifier_text)
        seasons = observed.where(~observed.str.casefold().isin({"", "unknown", "nan", "none", "<na>"}), seasons)
    return seasons


def _filter_metadata_rows(frame, *, pitcher_ids=None, pitcher_names=None, hands=None,
                          pitch_types=None, seasons=None):
    """Select observed values only; names never supply a missing player ID."""
    ids = {_identifier_text(value) for value in _filter_values(pitcher_ids)}
    names = {_name_tokens(value) for value in _filter_values(pitcher_names)}
    hands = {value.upper() for value in _filter_values(hands)}
    pitches = {value.upper() for value in _filter_values(pitch_types)}
    seasons = {_identifier_text(value) for value in _filter_values(seasons)}
    if hands - {"R", "L"}:
        raise ValueError("hands must contain only R and/or L")
    mask = pd.Series(True, index=frame.index)
    if ids:
        column = pitcher_id_column(frame)
        if column is None:
            raise KeyError("A pitcher_ids filter requires an observed pitcher ID column")
        mask &= frame[column].map(_identifier_text).isin(ids)
    if names:
        mask &= frame["pitcher"].map(_name_tokens).isin(names)
    if hands:
        mask &= frame.apply(_row_throwing_hand, axis=1).isin(hands) if not frame.empty else False
    if pitches:
        mask &= frame["pitch"].fillna("").astype(str).str.strip().str.upper().isin(pitches)
    if seasons:
        mask &= _metadata_seasons(frame).isin(seasons)
    return frame.loc[mask].copy()


def _apply_sample_limit(frame, sample_limit=None, seed=RANDOM_SEED):
    if sample_limit is None:
        return frame.copy()
    limit = int(sample_limit)
    if limit < 0 or limit != float(sample_limit):
        raise ValueError("sample_limit must be a non-negative integer or None")
    if len(frame) <= limit:
        return frame.copy()
    keys = frame.apply(lambda row: hashlib.sha256(
        f"{seed}:{stable_play_id(row)}:{row.get('video_link', '')}".encode("utf-8")
    ).hexdigest(), axis=1)
    return frame.loc[keys.sort_values(kind="stable").index[:limit]].copy()


def stable_play_id(row):
    """Prefer playId, then an URL hash; retain URL-less source rows independently."""
    for key in ("playId", "play_id"):
        value = row.get(key)
        if value is not None and pd.notna(value) and str(value).strip():
            return str(value).strip()
    link_value = row.get("video_link", "")
    link = "" if link_value is None or pd.isna(link_value) else str(link_value).strip()
    if link:
        query = parse_qs(urlsplit(link).query)
        for key in ("playId", "playid", "play_id"):
            if query.get(key) and query[key][0].strip():
                return str(query[key][0]).strip()
        canonical = link.rstrip("/")
        return "url-" + hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:20]
    source_index = getattr(row, "name", None)
    if source_index is not None:
        identity = f"source-row:{source_index}"
    else:
        values = row.to_dict() if hasattr(row, "to_dict") else dict(row)
        identity = json.dumps({str(key): str(value) for key, value in sorted(values.items())}, sort_keys=True)
    return "row-" + hashlib.sha1(identity.encode("utf-8")).hexdigest()[:20]


def _valid_video_url(value):
    parts = urlsplit(str(value or "").strip())
    return parts.scheme in {"http", "https"} and bool(parts.netloc)


def build_candidate_manifest(metadata, pitcher_name=None, pitch_types=None, *, pitcher_ids=None,
                             pitcher_names=None, hands=None, seasons=None,
                             sample_limit=None, seed=RANDOM_SEED):
    """Build legacy-compatible clip IDs using only explicitly supplied selectors.

    ``pitcher_name`` remains the positional single-name compatibility argument.
    Use ``**LEGACY_GERRIT_COLE_FF_SI_PRESET`` for the previous Cole selection.
    Sample limits apply to deduplicated candidates; summary counts remain pre-cap.
    """
    required = {"pitcher", "pitch", "video_link"}
    missing = required - set(metadata.columns)
    if missing:
        raise KeyError(f"Metadata is missing required candidate fields: {sorted(missing)}")
    frame = metadata.copy()
    frame["pitch"] = frame["pitch"].fillna("").astype(str).str.strip().str.upper()
    frame["video_link"] = frame["video_link"].fillna("").astype(str).str.strip()

    if pitcher_name is not None:
        pitcher_names = _filter_values(pitcher_names) + (str(pitcher_name),)
    selected = _filter_metadata_rows(frame, pitcher_ids=pitcher_ids, pitcher_names=pitcher_names,
                                     hands=hands, pitch_types=pitch_types, seasons=seasons)
    # Validate the cap even when no source row matched.
    _apply_sample_limit(selected.iloc[0:0], sample_limit, seed)
    if selected.empty:
        candidate_columns = list(frame.columns)
        for column in (
            "season", "play_id", "video_url_valid", "pitcher_id_value", "group_key",
            "group_key_source", "video_id", "camera_view", "camera_view_source",
        ):
            if column not in candidate_columns:
                candidate_columns.append(column)
        candidates = pd.DataFrame(columns=candidate_columns)
        summary = pd.DataFrame(columns=[
            "pitch", "season", "metadata_rows", "distinct_links",
            "deduplicated_candidates", "valid_video_urls", "duplicates_removed",
        ])
        return candidates, summary
    selected["season"] = _metadata_seasons(selected)
    selected["play_id"] = selected.apply(stable_play_id, axis=1)
    selected["video_url_valid"] = selected["video_link"].map(_valid_video_url)
    id_column = pitcher_id_column(selected)
    selected["pitcher_id_value"] = selected[id_column].astype(str) if id_column else ""
    game_column = next((name for name in ("game_id", "gamePk", "game_pk") if name in selected.columns), None)

    def group_for_row(row):
        if game_column:
            value = row.get(game_column)
            if value is not None and pd.notna(value) and str(value).strip().casefold() not in {"", "nan", "none", "<na>"}:
                return str(value).strip(), game_column
        date_value = row.get("date")
        if date_value is not None and pd.notna(date_value) and str(date_value).strip().casefold() not in {"", "nan", "none", "<na>"}:
            parsed = pd.to_datetime(date_value, errors="coerce")
            key = parsed.date().isoformat() if pd.notna(parsed) else str(date_value).strip()
            source = f"date_proxy_missing_{game_column}" if game_column else "date_proxy"
            return key, source
        return "unknown", "unknown"

    groups = selected.apply(group_for_row, axis=1)
    selected["group_key"] = groups.map(lambda item: item[0])
    selected["group_key_source"] = groups.map(lambda item: item[1])
    # A pitch can have multiple distinct videos. Keep the historical first
    # clip ID (`play-<playId>`) for checkpoint compatibility, and assign
    # deterministic URL-derived IDs to additional assets of that pitch.
    selected["pitch_asset_key"] = selected.apply(
        lambda row: json.dumps([
            str(row.get("group_key", "unknown")), str(row.get("play_id", "")),
            str(row.get("pitcher_id_value", "")),
            str(row.get("at_bat_number", row.get("atBatNumber", ""))),
            str(row.get("pitch_number", row.get("pitchNumber", ""))),
        ], separators=(",", ":")), axis=1,
    )
    selected = selected.drop_duplicates(["pitch_asset_key", "video_link"], keep="first").copy()
    video_ids = pd.Series(index=selected.index, dtype=object)
    seen_play_groups = set()
    for pitch_key, group in selected.groupby("pitch_asset_key", sort=False):
        first_row = group.iloc[0]
        play_id = str(first_row["play_id"])
        group_suffix = ""
        if play_id in seen_play_groups:
            evidence = str(first_row.get("group_key", "unknown")) + ":" + str(first_row.get("pitcher_id_value", ""))
            group_suffix = "-g" + hashlib.sha1(evidence.encode("utf-8")).hexdigest()[:10]
        seen_play_groups.add(play_id)
        base_id = "play-" + play_id + group_suffix
        for ordinal, (row_index, row) in enumerate(group.iterrows()):
            if ordinal == 0:
                video_ids.at[row_index] = base_id
            else:
                link_digest = hashlib.sha1(str(row["video_link"]).encode("utf-8")).hexdigest()[:12]
                video_ids.at[row_index] = base_id + "-v" + link_digest
    selected["video_id"] = video_ids
    selected["camera_view"] = selected["video_id"].map(CAMERA_VIEW_OVERRIDE).fillna("unknown")

    before = selected.groupby(["pitch", "season"], dropna=False).agg(
        metadata_rows=("video_link", "size"), distinct_links=("video_link", "nunique"),
    ).reset_index()
    candidates = selected.sort_values(["pitch", "season", "video_id"], kind="stable").reset_index(drop=True)
    after = candidates.groupby(["pitch", "season"], dropna=False).agg(
        deduplicated_candidates=("video_id", "nunique"), valid_video_urls=("video_url_valid", "sum"),
    ).reset_index()
    summary = before.merge(after, on=["pitch", "season"], how="outer").fillna(0)
    summary["duplicates_removed"] = summary["metadata_rows"] - summary["deduplicated_candidates"]
    return _apply_sample_limit(candidates, sample_limit, seed).reset_index(drop=True), summary


def apply_pilot_cap(candidates, max_samples_per_pitch=MAX_SAMPLES_PER_PITCH):
    """Limit extraction attempts per pitch, preferring seasons shared by selected types."""
    if max_samples_per_pitch is None:
        return candidates.copy().reset_index(drop=True)
    limit = int(max_samples_per_pitch)
    if limit < 0:
        raise ValueError("max_samples_per_pitch must be non-negative or None")
    if candidates.empty or limit == 0:
        return candidates.iloc[0:0].copy()
    seasons_by_pitch = candidates.groupby("pitch")["season"].apply(lambda values: set(values.astype(str)))
    common_seasons = set.intersection(*(set(value) for value in seasons_by_pitch)) if len(seasons_by_pitch) > 1 else set()
    selected = []
    for _, group in candidates.groupby("pitch", sort=True):
        if len(group) <= limit:
            selected.append(group)
            continue
        ranked = group.copy()
        ranked["_shared_season"] = ranked["season"].astype(str).isin(common_seasons)
        ranked = ranked.sample(frac=1, random_state=RANDOM_SEED).sort_values(
            "_shared_season", ascending=False, kind="stable"
        )
        selected.append(ranked.head(limit).drop(columns="_shared_season"))
    return pd.concat(selected, ignore_index=True) if selected else candidates.iloc[0:0].copy()

# %% [markdown]
# ## 3. 선택된 투수·구종 필터링과 표본 제한

# %% [cell 8]
metadata_paths = []
if PICKLEBOT_CATALOG_TARGETS:
    catalog_target_path = Path(PICKLEBOT_CATALOG_TARGETS).expanduser()
    if not catalog_target_path.is_file():
        raise FileNotFoundError(f"v2 catalog extraction target manifest is missing: {catalog_target_path}")
    candidate_manifest = pd.read_csv(
        catalog_target_path,
        dtype={"video_id": str, "catalog_pitch_uid": str, "catalog_video_asset_id": str, "video_link": str},
    )
    required_catalog_columns = {
        "video_id", "video_link", "pitch", "pitcher", "catalog_pitch_uid", "catalog_video_asset_id",
    }
    missing_catalog_columns = required_catalog_columns - set(candidate_manifest.columns)
    if missing_catalog_columns:
        raise ValueError(f"Catalog target manifest is missing columns: {sorted(missing_catalog_columns)}")
    for identity_column in ("video_id", "catalog_pitch_uid", "catalog_video_asset_id", "video_link"):
        values = candidate_manifest[identity_column].fillna("").astype(str).str.strip()
        if values.eq("").any():
            raise ValueError(f"Catalog target manifest has an empty {identity_column}")
    if candidate_manifest["video_id"].duplicated().any():
        raise ValueError("Catalog target manifest has duplicate legacy video_id values")
    if candidate_manifest["catalog_video_asset_id"].duplicated().any():
        raise ValueError("Catalog target manifest has duplicate catalog video_asset_id values")
    candidate_manifest["catalog_target_source"] = "v2_catalog"
    extraction_candidates = candidate_manifest.copy().reset_index(drop=True)
    dataset_summary = extraction_candidates.groupby(["pitch", "season"], dropna=False).size().rename("catalog_video_assets").reset_index() if "season" in extraction_candidates else extraction_candidates.groupby("pitch", dropna=False).size().rename("catalog_video_assets").reset_index()
    atomic_to_csv(candidate_manifest, METADATA_DIR / "candidate_manifest.csv", index=False)
    atomic_to_csv(dataset_summary, METADATA_DIR / "dataset_summary.csv", index=False)
    print("Extraction targets loaded from v2 catalogs:", len(candidate_manifest))
    print("Catalog pitches:", candidate_manifest["catalog_pitch_uid"].nunique(),
          "| video assets:", candidate_manifest["catalog_video_asset_id"].nunique())
elif RUN_METADATA_DOWNLOAD:
    parquet_files = get_parquet_files()
    metadata_identity = parquet_snapshot_identity(parquet_files, PARQUET_DATASET_COMMIT)
    metadata_dataset_revision = metadata_identity["dataset_revision"]
    metadata_revision_verified = metadata_identity["revision_verified"]
    metadata_descriptor_fingerprint = metadata_identity["descriptor_fingerprint"]
    metadata_filter_fingerprint = extraction_fingerprint({
        "dataset_id": DATASET_ID,
        "dataset_revision": metadata_dataset_revision,
        "descriptor_fingerprint": metadata_descriptor_fingerprint,
        "run_id_if_unverified": None if metadata_revision_verified else RUN_ID,
        "selection": configured_selection(),
        "schema": "candidate_manifest_general_players_v1",
    })
    candidate_cache_path = METADATA_DIR / f"candidate_manifest_{metadata_filter_fingerprint[:16]}.csv" if metadata_revision_verified else None
    summary_cache_path = METADATA_DIR / f"dataset_summary_{metadata_filter_fingerprint[:16]}.csv" if metadata_revision_verified else None
    cache_marker_path = METADATA_DIR / f"candidate_manifest_{metadata_filter_fingerprint[:16]}.json" if metadata_revision_verified else None
    cache_valid = False
    if metadata_revision_verified and candidate_cache_path.exists() and summary_cache_path.exists() and cache_marker_path.exists():
        try:
            cache_marker = json.loads(cache_marker_path.read_text(encoding="utf-8"))
            cache_valid = (
                cache_marker.get("dataset_revision") == metadata_dataset_revision
                and cache_marker.get("filter_fingerprint") == metadata_filter_fingerprint
            )
        except Exception:
            cache_valid = False
    if cache_valid:
        candidate_manifest = pd.read_csv(candidate_cache_path)
        dataset_summary = pd.read_csv(summary_cache_path)
        print("Reused candidate cache for Picklebot revision:", metadata_dataset_revision[:16])
    else:
        shard_cache_identity = metadata_dataset_revision if metadata_revision_verified else f"unverified-{RUN_ID}"
        metadata_paths = [download_metadata_shard(item, shard_cache_identity) for item in parquet_files]
        schema_report = inspect_metadata_schema(metadata_paths)
        display(schema_report.groupby(["shard", "dtype"], as_index=False).size().head(40))
        # Apply the total sample limit after deduplication so duplicate source
        # rows do not consume the requested number of candidate clips.
        selection_without_cap = {**configured_selection(), "sample_limit": None}
        metadata = load_picklebot_metadata(metadata_paths, **selection_without_cap)
        candidate_manifest, dataset_summary = build_candidate_manifest(metadata, **configured_selection())
        if metadata_revision_verified:
            atomic_to_csv(candidate_manifest, candidate_cache_path, index=False)
            atomic_to_csv(dataset_summary, summary_cache_path, index=False)
            atomic_write_text(cache_marker_path, json.dumps({
                "dataset_id": DATASET_ID,
                "dataset_revision": metadata_dataset_revision,
                "metadata_identity_kind": metadata_identity["identity_kind"],
                "descriptor_fingerprint": metadata_descriptor_fingerprint,
                "filter_fingerprint": metadata_filter_fingerprint,
                "candidate_rows": len(candidate_manifest),
            }, indent=2) + "\n")
    extraction_candidates = apply_pilot_cap(candidate_manifest)
    atomic_to_csv(candidate_manifest, METADATA_DIR / "candidate_manifest.csv", index=False)
    atomic_to_csv(dataset_summary, METADATA_DIR / "dataset_summary.csv", index=False)
    print("Selected source metadata candidates:", len(candidate_manifest))
    print("Deduplicated video assets before pilot cap:", int(candidate_manifest["video_id"].nunique()))
    print("Pilot extraction rows:", len(extraction_candidates))
    display(dataset_summary)
elif IS_SCRIPT_RUN:
    print("Metadata extraction is disabled. Use the v2 catalog extract command or explicitly enable the legacy metadata path.")

# %% [markdown]
# ## 4. Raw Keypoint 추출 흐름 재사용

# %% [markdown]
# ## 5. Video Download & Validation

# %% [cell 11]
class VideoSourceParser(HTMLParser):
    """Collect embedded Baseball Savant video/source URLs from page HTML."""
    def __init__(self):
        super().__init__()
        self.urls = []
    def handle_starttag(self, tag, attrs):
        if tag.lower() not in {"video", "source"}:
            return
        attributes = dict(attrs)
        source = attributes.get("src") or attributes.get("data-src")
        if source:
            self.urls.append(source)


def extract_mp4_url(page_html, page_url):
    """Resolve an MP4 link embedded in the source pitch's Baseball Savant page."""
    parser = VideoSourceParser()
    parser.feed(page_html)
    found = list(parser.urls)
    decoded = html_unescape(page_html).replace("\\/", "/").replace("\\u0026", "&")
    found.extend(re.findall(r"(?:https?:)?//[^\"'<>\s]+?\.mp4(?:\?[^\"'<>\s]*)?|/[^\"'<>\s]+?\.mp4(?:\?[^\"'<>\s]*)?", decoded, flags=re.I))
    for value in found:
        url = urljoin(page_url, html_unescape(str(value)).strip().strip("\"'"))
        if urlsplit(url).scheme in {"http", "https"} and urlsplit(url).path.lower().endswith(".mp4"):
            return url
    raise ValueError("Baseball Savant page contains no MP4 source URL.")


def new_http_session():
    if requests is None:
        raise ImportError("Install requests to access source videos.")
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; PicklebotPoseNotebook/1.0)", "Accept": "text/html,video/*,*/*;q=0.8"})
    return session


def probe_video_link(row):
    """Check a page and a small MP4 range before loading model weights."""
    page_url = str(row.get("video_link", ""))
    session = new_http_session()
    try:
        page = session.get(page_url, timeout=(10, 30), allow_redirects=True)
        page.raise_for_status()
        content_type = page.headers.get("content-type", "").lower()
        mp4_url = page.url if "video/" in content_type else extract_mp4_url(page.text, page.url)
        response = session.get(mp4_url, headers={"Range": "bytes=0-1023", "Referer": page_url}, stream=True, timeout=(10, 30), allow_redirects=True)
        response.raise_for_status()
        ok = "text/html" not in response.headers.get("content-type", "").lower()
        return {"video_id": row.get("video_id", ""), "video_link": page_url, "mp4_url": mp4_url, "mp4_ok": bool(ok), "status": response.status_code, "error": "" if ok else "MP4 URL returned HTML"}
    except Exception as exc:
        return {"video_id": row.get("video_id", ""), "video_link": page_url, "mp4_url": "", "mp4_ok": False, "status": None, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        session.close()


def download_video(row, max_attempts=3):
    """Download one cached MP4 with bounded retries; keep partial files out of raw NPZ paths."""
    video_id = str(row["video_id"])
    destination = VIDEO_CACHE_DIR / f"{video_id}.mp4"
    partial = destination.with_suffix(".mp4.part")
    provenance_path = destination.with_suffix(".json")
    if destination.exists() and destination.stat().st_size > 1024:
        try:
            info = json.loads(provenance_path.read_text(encoding="utf-8"))
            observed = source_file_provenance(destination, resolved_url=info.get("resolved_video_url", ""))
            if info.get("resolved_video_url") and observed.get("video_sha256") == info.get("video_sha256"):
                VIDEO_DOWNLOAD_INFO[video_id] = observed
                return destination
        except Exception:
            pass
    if REQUIRE_CACHED_VIDEO:
        state = "exists but failed provenance verification" if destination.exists() else "is missing"
        raise FileNotFoundError(
            f"Video {video_id} cache-only mode: cached MP4 {state} at {destination}; "
            "network download is disabled."
        )
    last_error = None
    for attempt in range(1, max_attempts + 1):
        session = new_http_session()
        try:
            page_url = str(row["video_link"])
            page = session.get(page_url, timeout=(10, 45), allow_redirects=True)
            page.raise_for_status()
            content_type = page.headers.get("content-type", "").lower()
            mp4_url = page.url if "video/" in content_type else extract_mp4_url(page.text, page.url)
            with session.get(mp4_url, headers={"Referer": page_url, "Accept": "video/mp4,video/*;q=0.9,*/*;q=0.8"}, stream=True, timeout=(10, 60), allow_redirects=True) as response:
                response.raise_for_status()
                media_type = response.headers.get("content-type", "").lower()
                if "text/html" in media_type or "xhtml" in media_type:
                    raise ValueError(f"MP4 expected, received {media_type}")
                total = 0
                with open(partial, "wb") as handle:
                    for chunk in response.iter_content(256 * 1024):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > MAX_VIDEO_BYTES:
                            raise ValueError(f"Video exceeds {MAX_VIDEO_BYTES // (1024 * 1024)} MB cap")
                        handle.write(chunk)
                resolved_mp4_url = str(getattr(response, "url", "") or mp4_url)
                if total <= 1024:
                    raise ValueError(f"Video response too small: {total} bytes")
            partial.replace(destination)
            info = source_file_provenance(destination, resolved_url=resolved_mp4_url)
            info["original_video_link"] = page_url
            VIDEO_DOWNLOAD_INFO[video_id] = info
            atomic_write_text(provenance_path, json.dumps(info, indent=2, ensure_ascii=False) + "\n")
            return destination
        except Exception as exc:
            last_error = exc
            partial.unlink(missing_ok=True)
            if attempt < max_attempts:
                time.sleep(min(2 ** (attempt - 1), 8))
        finally:
            session.close()
    raise RuntimeError(f"Video download failed after {max_attempts} attempts: {last_error}") from last_error

# %% [cell 12]
def preflight_sample_rows(candidates, enabled=True, per_pitch=2):
    """Choose an advisory sample; disabled/empty checks never block extraction."""
    if not enabled or candidates is None:
        return []
    frame = pd.DataFrame(candidates)
    if frame.empty:
        return []
    if "pitch" not in frame.columns:
        return frame.head(max(int(per_pitch), 0)).to_dict(orient="records")
    return frame.groupby("pitch", group_keys=False).head(max(int(per_pitch), 0)).to_dict(orient="records")


video_preflight = pd.DataFrame()
probe_rows = preflight_sample_rows(
    globals().get("extraction_candidates"),
    RUN_VIDEO_LINK_PREFLIGHT and not REQUIRE_CACHED_VIDEO,
)
if RUN_VIDEO_LINK_PREFLIGHT and REQUIRE_CACHED_VIDEO:
    print("Video link preflight skipped because cache-only mode forbids network access.")
if probe_rows:
    video_preflight = pd.DataFrame([probe_video_link(row) for row in probe_rows])
    atomic_to_csv(video_preflight, PREFLIGHT_PATH, index=False)
    print("Preflight sample rows:", len(video_preflight), "| MP4 links accessible:", int(video_preflight.get("mp4_ok", pd.Series(dtype=bool)).sum()))
elif RUN_VIDEO_LINK_PREFLIGHT and "extraction_candidates" in globals():
    print("No candidates are available for URL preflight; extraction will remain empty.")
elif RUN_VIDEO_LINK_PREFLIGHT:
    print("Metadata candidates are unavailable; URL preflight is skipped.")
elif IS_SCRIPT_RUN:
    print("Video URL preflight is disabled. Syntactically valid URL counts are in candidate_manifest.")

# %% [markdown]
# ## 6. Camera View 및 RT-DETR 투수 탐지

# %% [cell 14]
def classify_camera_view(video_id, reviewed_value=None):
    """Return only a reviewed/overridden view label; otherwise preserve unknown."""
    value = reviewed_value or CAMERA_VIEW_OVERRIDE.get(str(video_id), "unknown")
    allowed = {"center_field", "side_first_base", "side_third_base", "other", "unknown"}
    return value if value in allowed else "unknown"


def camera_view_label_source(video_id):
    """Record whether a camera-view label came from a manual review override."""
    value = classify_camera_view(video_id)
    return "manual_override" if value != "unknown" and str(video_id) in CAMERA_VIEW_OVERRIDE else "unknown"


# Camera view is attached after clip IDs are constructed; no visual classifier is assumed.
if "candidate_manifest" in globals():
    if not PICKLEBOT_CATALOG_TARGETS:
        candidate_manifest["camera_view"] = candidate_manifest["video_id"].map(lambda value: classify_camera_view(value))
        candidate_manifest["camera_view_source"] = candidate_manifest["video_id"].map(camera_view_label_source)
        extraction_candidates = apply_pilot_cap(candidate_manifest)
    else:
        # v2 targets already carry the authoritative pitch sample, video assets,
        # and camera metadata. Do not apply legacy selection or relabeling.
        extraction_candidates = candidate_manifest.copy().reset_index(drop=True)

# %% [cell 15]
person_processor = person_model = pose_processor = pose_model = None
PERSON_LABEL_ID = None
DETECTOR_DEVICE = POSE_DEVICE = None
DEVICE = globals().get("DEVICE")
extraction_candidates_available = (
    "extraction_candidates" in globals()
    and not pd.DataFrame(extraction_candidates).empty
)
MEDIA_ACCESS_OK = bool(RUN_VIDEO_EXTRACTION and extraction_candidates_available)
if MEDIA_ACCESS_OK:
    require_extraction_dependencies()
    if cv2 is None:
        raise RuntimeError("OpenCV is required for source-frame preprocessing and QC.")
    if not isinstance(DEVICE, torch.device) or DEVICE.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Video candidates exist, but this extraction requires a supported CUDA device.")
    if GPU_CAPABILITY < (12, 0):
        raise RuntimeError(f"RTX 5070 Ti/Blackwell CUDA 12.8+ is required; found {GPU_NAME}, capability {GPU_CAPABILITY}.")
    DETECTOR_DEVICE = POSE_DEVICE = DEVICE
    from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation
    person_model, person_processor, detector_model_revision, detector_processor_revision = load_checkpoint_pair(
        RTDetrForObjectDetection, AutoProcessor, DETECTOR_CHECKPOINT, DETECTOR_MODEL_REVISION
    )
    pose_model, pose_processor, pose_model_revision, pose_processor_revision = load_checkpoint_pair(
        VitPoseForPoseEstimation, AutoProcessor, VITPOSE_CHECKPOINT, VITPOSE_MODEL_REVISION
    )
    detector_image_processor = getattr(person_processor, "image_processor", person_processor)
    detector_processor_backend = getattr(detector_image_processor, "backend", None)
    if DETECTOR_CUDA_TORCHVISION_PREPROCESS and detector_processor_backend == "torchvision":
        try:
            probe = person_processor(
                images=[np.zeros((256, 256, 3), dtype=np.uint8)],
                return_tensors="pt", device=DETECTOR_DEVICE,
            )
            probe_values = probe["pixel_values"]
            if torch.device(probe_values.device).type != "cuda":
                raise RuntimeError("preprocessing probe returned CPU pixel_values")
            set_detector_preprocessing_status("transformers_torchvision_cuda")
        except Exception as exc:
            set_detector_preprocessing_status(
                "transformers_torchvision_cuda_fallback_cpu",
                f"startup probe: {type(exc).__name__}: {exc}",
            )
    elif DETECTOR_CUDA_TORCHVISION_PREPROCESS:
        set_detector_preprocessing_status(
            "transformers_processor_cpu_fallback",
            f"CUDA torchvision preprocessing requested but processor backend is {detector_processor_backend!r}.",
        )
    elif detector_processor_backend == "torchvision":
        set_detector_preprocessing_status("transformers_torchvision_cpu")
    else:
        set_detector_preprocessing_status("transformers_processor_cpu")
    person_model = person_model.to(DETECTOR_DEVICE).eval()
    pose_model = pose_model.to(POSE_DEVICE).eval()
    MODEL_REVISIONS = {
        "detector_model": detector_model_revision,
        "detector_processor": detector_processor_revision,
        "pose_model": pose_model_revision,
        "pose_processor": pose_processor_revision,
    }
    id2label = {int(k): str(v) for k, v in person_model.config.id2label.items()}
    PERSON_LABEL_ID = next((k for k, v in id2label.items() if v.strip().lower() == "person"), 0)
    if COMPILE_MODELS and hasattr(torch, "compile"):
        for label in ("detector", "pose"):
            try:
                if label == "detector":
                    person_model = torch.compile(person_model)
                else:
                    pose_model = torch.compile(pose_model)
                MODEL_COMPILE_STATUS[label] = "enabled"
            except Exception as exc:
                MODEL_COMPILE_STATUS[label] = f"fallback: {type(exc).__name__}: {exc}"
    elif COMPILE_MODELS:
        MODEL_COMPILE_STATUS = {"detector": "unavailable; eager fallback", "pose": "unavailable; eager fallback"}
    PIPELINE_PROFILER = make_pipeline_profiler(PipelineProfiler, DEVICE)
    persist_run_config("pre_extraction_models_resolved")
    run_payload = plain_json_value(current_run_config())
    run_payload.update({
        "stage": "pre_extraction_models_resolved",
        "pose_preprocessing_version": VITPOSE_PREPROCESSING_VERSION,
        "detector_preprocessing_backend": DETECTOR_PREPROCESSING_BACKEND,
        "model_compile_status": MODEL_COMPILE_STATUS,
        "precision": {"detector": "fp16" if USE_CUDA_FP16 else "fp32", "pose_forward": "fp16" if USE_CUDA_FP16 else "fp32", "pose_postprocess": "fp32"},
    })
    atomic_write_text(RUN_CONFIG_DIR / f"{RUN_ID}.json", json.dumps(run_payload, indent=2, ensure_ascii=False) + "\n")
    atomic_write_text(OUTPUT_ROOT / "configs" / "active_run.json", json.dumps(run_payload, indent=2, ensure_ascii=False) + "\n")
elif RUN_VIDEO_EXTRACTION:
    print("No extraction candidates; model downloads and CUDA inference are skipped.")
if IS_SCRIPT_RUN:
    print("Video model backend:", getattr(DEVICE, "type", str(DEVICE)), "| media access:", MEDIA_ACCESS_OK)

# %% [cell 16]
COCO_SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]
KEYPOINT_LABELS = {
    5: "LS", 6: "RS", 7: "LE", 8: "RE", 9: "LW", 10: "RW",
    11: "LH", 12: "RH", 13: "LK", 14: "RK", 15: "LA", 16: "RA",
}


def _cuda_autocast():
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_CUDA_FP16)


def _compiled_model_forward(model_name, inputs):
    """Retry eager inference if an opt-in torch.compile graph fails."""
    global person_model, pose_model
    model = person_model if model_name == "detector" else pose_model
    try:
        return model(**inputs)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        if MODEL_COMPILE_STATUS.get(model_name) != "enabled":
            raise
        eager_model = getattr(model, "_orig_mod", None)
        if eager_model is None:
            raise
        if model_name == "detector":
            person_model = eager_model
        else:
            pose_model = eager_model
        MODEL_COMPILE_STATUS[model_name] = f"fallback_to_eager: {type(exc).__name__}: {exc}"
        try:
            dynamo = getattr(torch, "_dynamo", None)
            if dynamo is not None:
                dynamo.reset()
        except Exception:
            pass
        payload = plain_json_value(current_run_config())
        payload.update({
            "stage": "compile_fallback_to_eager",
            "pose_preprocessing_version": VITPOSE_PREPROCESSING_VERSION,
            "detector_preprocessing_backend": DETECTOR_PREPROCESSING_BACKEND,
            "model_compile_status": MODEL_COMPILE_STATUS,
        })
        atomic_write_text(RUN_CONFIG_DIR / f"{RUN_ID}.json", json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        atomic_write_text(OUTPUT_ROOT / "configs" / "active_run.json", json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        return eager_model(**inputs)


def _infer_with_oom_backoff(items, infer_batch, requested_batch_size, stage):
    """Retry the same ordered items at half batch size after CUDA OOM."""
    outputs = []
    cursor = 0
    batch_size = max(1, int(ACTIVE_BATCH_SIZES.get(stage, requested_batch_size)))
    while cursor < len(items):
        current = items[cursor:cursor + batch_size]
        try:
            current_outputs = infer_batch(current)
        except torch.cuda.OutOfMemoryError:
            if batch_size <= 1:
                raise
            old_size = batch_size
            batch_size = max(1, batch_size // 2)
            ACTIVE_BATCH_SIZES[stage] = batch_size
            torch.cuda.empty_cache()
            print(f"{stage}: CUDA OOM at batch {old_size}; retrying this batch at {batch_size}.")
            continue
        if len(current_outputs) != len(current):
            raise RuntimeError(f"{stage} returned {len(current_outputs)} results for {len(current)} frames")
        outputs.extend(current_outputs)
        cursor += len(current)
    return outputs


def prepare_detector_inputs(frames_rgb):
    """Use the optional CUDA torchvision path, then safely fall back to CPU preprocessing."""
    if DETECTOR_PREPROCESSING_BACKEND == "transformers_torchvision_cuda":
        try:
            inputs = person_processor(
                images=frames_rgb, return_tensors="pt", device=DETECTOR_DEVICE
            )
            pixel_values = inputs["pixel_values"]
            if getattr(pixel_values, "device", None) is not None:
                if torch.device(pixel_values.device).type != "cuda":
                    raise RuntimeError("Torchvision processor returned CPU pixel_values for the CUDA path.")
            return inputs
        except Exception as exc:
            set_detector_preprocessing_status(
                "transformers_torchvision_cuda_fallback_cpu",
                f"{type(exc).__name__}: {exc}",
            )
            if globals().get("DETECTOR_PREPROCESSING_BATCHES_IN_CLIP", 0) > 0:
                raise RuntimeError(
                    "CUDA preprocessing failed after this clip had completed CUDA batches; "
                    "discarding the partial clip to avoid mixed-backend detections."
                ) from exc
            return person_processor(images=frames_rgb, return_tensors="pt").to(
                DETECTOR_DEVICE, non_blocking=True
            )

    return person_processor(images=frames_rgb, return_tensors="pt").to(
        DETECTOR_DEVICE, non_blocking=True
    )


def _infer_people_batch(frames_rgb):
    with PIPELINE_PROFILER.stage("detector_preprocess", items=len(frames_rgb)):
        inputs = prepare_detector_inputs(frames_rgb)
    with PIPELINE_PROFILER.stage("detector_forward", items=len(frames_rgb), cuda=CUDA_EVENT_PROFILING):
        with torch.inference_mode(), _cuda_autocast():
            outputs = _compiled_model_forward("detector", inputs)
    target_sizes = torch.tensor([frame.shape[:2] for frame in frames_rgb], device=DETECTOR_DEVICE)
    with PIPELINE_PROFILER.stage("detector_postprocess", items=len(frames_rgb), cuda=CUDA_EVENT_PROFILING):
        results = person_processor.post_process_object_detection(
            outputs,
            target_sizes=target_sizes,
            threshold=PERSON_DETECTION_THRESHOLD,
        )
    batch_found = []
    for result in results:
        person_mask = result["labels"] == PERSON_LABEL_ID
        boxes = result["boxes"][person_mask].detach().float().cpu().numpy()
        scores = result["scores"][person_mask].detach().float().cpu().numpy()
        found = [
            {"box": box.astype(np.float32), "confidence": float(score)}
            for box, score in zip(boxes, scores)
        ]
        found.sort(key=lambda item: item["confidence"], reverse=True)
        for person_id, item in enumerate(found):
            item["person_id"] = person_id
        batch_found.append(found)
    global DETECTOR_PREPROCESSING_BATCHES_IN_CLIP
    DETECTOR_PREPROCESSING_BATCHES_IN_CLIP += 1
    return batch_found


def detect_people_batch(frames_rgb):
    if person_model is None:
        raise RuntimeError("Detector가 준비되지 않았습니다. MP4 사전 검사를 확인하세요.")
    return _infer_with_oom_backoff(
        list(frames_rgb), _infer_people_batch, DETECTOR_BATCH_SIZE, "RT-DETR"
    )


def detect_people(frame_rgb):
    """Single-frame compatibility wrapper for preview/diagnostic code."""
    return detect_people_batch([frame_rgb])[0]

def person_foot_point_normalized(item, width, height):
    x1, _, x2, y2 = item["box"]
    return np.array(
        [((x1 + x2) / 2) / max(width, 1), y2 / max(height, 1)],
        dtype=float,
    )


def foot_point_in_mound_roi(item, width, height):
    x, y = person_foot_point_normalized(item, width, height)
    x1, y1, x2, y2 = PITCHER_MOUND_ROI_NORMALIZED
    return x1 <= x <= x2 and y1 <= y <= y2


def pitcher_anchor(detections, width, height, override_index=None):
    if not detections:
        return None
    if override_index is not None:
        for item in detections:
            if item["person_id"] == int(override_index):
                return item
        raise IndexError(
            f"middle-frame person override {override_index} 없음. "
            f"유효 ID: {[item['person_id'] for item in detections]}"
        )

    candidates = [
        item for item in detections
        if foot_point_in_mound_roi(item, width, height)
    ]
    if not candidates:
        return None

    x1, y1, x2, y2 = PITCHER_MOUND_ROI_NORMALIZED
    roi_center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    roi_half_size = np.maximum(np.array([(x2 - x1) / 2, (y2 - y1) / 2]), 1e-6)

    def score(item):
        foot_point = person_foot_point_normalized(item, width, height)
        normalized_distance = np.linalg.norm((foot_point - roi_center) / roi_half_size)
        roi_proximity = max(0.0, 1.0 - normalized_distance / np.sqrt(2))
        return 0.55 * float(item["confidence"]) + 0.45 * roi_proximity

    return max(candidates, key=score)


def draw_detection_preview(frame_bgr, detections, width, height, selected=None):
    canvas = frame_bgr.copy()
    roi_x1, roi_y1, roi_x2, roi_y2 = PITCHER_MOUND_ROI_NORMALIZED
    top_left = (int(roi_x1 * width), int(roi_y1 * height))
    bottom_right = (int(roi_x2 * width), int(roi_y2 * height))
    cv2.rectangle(canvas, top_left, bottom_right, (255, 150, 0), 2)
    cv2.putText(
        canvas, "PITCHER MOUND ROI", (top_left[0] + 4, top_left[1] + 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 150, 0), 2,
    )

    selected_id = selected["person_id"] if selected is not None else None
    for item in detections:
        x1, y1, x2, y2 = np.round(item["box"]).astype(int)
        person_id = int(item["person_id"])
        in_roi = foot_point_in_mound_roi(item, width, height)
        is_selected = person_id == selected_id
        color = (0, 220, 80) if is_selected else ((0, 220, 255) if in_roi else (0, 80, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        foot_x = int((x1 + x2) / 2)
        cv2.circle(canvas, (foot_x, y2), 5, color, -1)
        tag = " SELECTED" if is_selected else (" MOUND CANDIDATE" if in_roi else "")
        label = f"ID {person_id} {item['confidence']:.2f}{tag}"
        cv2.putText(
            canvas, label, (x1, max(y1 - 7, 18)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2,
        )
    return canvas


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(ix2 - ix1, 0) * max(iy2 - iy1, 0)
    area_a = max((ax2 - ax1) * (ay2 - ay1), 0)
    area_b = max((bx2 - bx1) * (by2 - by1), 0)
    return intersection / max(area_a + area_b - intersection, 1e-6)


def track_person(detections, reference_box, width, height):
    if not detections:
        return None
    ref = np.asarray(reference_box, dtype=float)
    ref_center = np.array([(ref[0] + ref[2]) / 2, (ref[1] + ref[3]) / 2])
    ref_area = max((ref[2] - ref[0]) * (ref[3] - ref[1]), 1.0)
    diagonal = max(float(np.hypot(width, height)), 1.0)
    candidates = []
    for item in detections:
        box = np.asarray(item["box"], dtype=float)
        center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        distance = float(np.linalg.norm(center - ref_center) / diagonal)
        area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
        ratio = area / ref_area
        if distance > 0.18 or not (0.35 <= ratio <= 2.8):
            continue
        cost = 0.60 * distance + 0.30 * (1 - box_iou(box, ref)) + 0.10 * abs(np.log(ratio))
        candidates.append((cost, item))
    return min(candidates, key=lambda pair: pair[0])[1] if candidates else None


def candidate_is_valid(candidate):
    return (
        candidate is not None
        and float(candidate["confidence"]) >= SEGMENT_MIN_DETECTOR_CONFIDENCE
    )


def propagate_person_override(detection_records, anchor_index, width, height, fps,
                             *, allow_legacy_fps_fallback=False):
    if not (0 <= anchor_index < len(detection_records)):
        raise IndexError("person override anchor frame가 실제 읽은 범위를 벗어났습니다.")
    anchor = detection_records[anchor_index]["candidate"]
    if anchor is None:
        raise RuntimeError("middle-frame person override에서 투수를 찾지 못했습니다.")

    for direction in (-1, 1):
        reference_box = np.asarray(anchor["box"], dtype=np.float32)
        last_valid_frame = anchor_index
        frame_range = (
            range(anchor_index - 1, -1, -1)
            if direction < 0
            else range(anchor_index + 1, len(detection_records))
        )
        for frame_index in frame_range:
            record = detection_records[frame_index]
            if record["scene_cut"]:
                break
            tracked = track_person(
                record["detections"], reference_box, width, height
            )
            if tracked is None:
                record["candidate"] = None
                record["candidate_valid"] = False
                if elapsed_seconds(detection_records, min(frame_index, last_valid_frame), max(frame_index, last_valid_frame), fps, allow_legacy_fps_fallback=allow_legacy_fps_fallback) > SEGMENT_DROP_PERSIST_SECONDS:
                    break
                continue
            if elapsed_seconds(detection_records, min(frame_index, last_valid_frame), max(frame_index, last_valid_frame), fps, allow_legacy_fps_fallback=allow_legacy_fps_fallback) > SEGMENT_DROP_PERSIST_SECONDS:
                break
            record["candidate"] = tracked
            record["candidate_valid"] = candidate_is_valid(tracked)
            reference_box = np.asarray(tracked["box"], dtype=np.float32)
            last_valid_frame = frame_index


def make_frame_histogram(frame_rgb):
    small = cv2.resize(frame_rgb, (64, 36), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    histogram = cv2.calcHist([gray], [0], None, [32], [0, 256])
    return cv2.normalize(histogram, histogram, alpha=1, beta=0, norm_type=cv2.NORM_L1)


def scene_change_score(previous_histogram, current_histogram):
    if previous_histogram is None:
        return np.nan
    return float(cv2.compareHist(
        previous_histogram, current_histogram, cv2.HISTCMP_BHATTACHARYYA
    ))


def box_continuity_score(previous_box, current_box, width, height):
    previous = np.asarray(previous_box, dtype=float)
    current = np.asarray(current_box, dtype=float)
    previous_center = np.array([(previous[0] + previous[2]) / 2, (previous[1] + previous[3]) / 2])
    current_center = np.array([(current[0] + current[2]) / 2, (current[1] + current[3]) / 2])
    distance = np.linalg.norm(current_center - previous_center) / max(float(np.hypot(width, height)), 1.0)
    motion_score = max(0.0, 1.0 - distance / 0.18)
    return float(0.5 * box_iou(previous, current) + 0.5 * motion_score)


def record_timestamp_sec(record, frame_index=None, fps=None, *, allow_legacy_fps_fallback=False):
    """Prefer packet PTS seconds; use frame/FPS only for legacy synthetic calls."""
    try:
        value = float(record.get("timestamp_sec", np.nan))
    except (TypeError, ValueError):
        value = np.nan
    if np.isfinite(value):
        return value
    if allow_legacy_fps_fallback and frame_index is not None and fps is not None and np.isfinite(fps) and fps > 0:
        return float(frame_index) / float(fps)
    return np.nan


def fps_status_for(fps):
    return "reported" if fps is not None and np.isfinite(fps) and float(fps) > 0 else "unavailable"


def elapsed_seconds(records, start_index, end_index, fps=None, *, allow_legacy_fps_fallback=False):
    start = record_timestamp_sec(records[start_index], start_index, fps, allow_legacy_fps_fallback=allow_legacy_fps_fallback)
    end = record_timestamp_sec(records[end_index], end_index, fps, allow_legacy_fps_fallback=allow_legacy_fps_fallback)
    if np.isfinite(start) and np.isfinite(end):
        return max(0.0, float(end - start))
    if allow_legacy_fps_fallback and fps is not None and np.isfinite(fps) and fps > 0:
        return max(0.0, float(end_index - start_index) / float(fps))
    return 0.0


def observed_frame_duration(records, fps=None, *, allow_legacy_fps_fallback=False):
    times = np.asarray([
        record_timestamp_sec(record, index, fps, allow_legacy_fps_fallback=allow_legacy_fps_fallback)
        for index, record in enumerate(records)
    ], dtype=float)
    differences = np.diff(times)
    positive = differences[np.isfinite(differences) & (differences > 0)]
    if len(positive):
        return float(np.median(positive)), "median_source_pts_delta"
    if allow_legacy_fps_fallback and fps is not None and np.isfinite(fps) and fps > 0:
        return 1.0 / float(fps), "fps_fallback_legacy"
    return 0.0, "unavailable"


def segment_duration_seconds(records, start_frame, end_frame, fps=None, *, allow_legacy_fps_fallback=False):
    tail_duration, duration_source = observed_frame_duration(
        records, fps, allow_legacy_fps_fallback=allow_legacy_fps_fallback
    )
    return elapsed_seconds(
        records, start_frame, end_frame, fps,
        allow_legacy_fps_fallback=allow_legacy_fps_fallback,
    ) + tail_duration, duration_source


def build_pitcher_segments(detection_records, fps, width, height,
                           *, allow_legacy_fps_fallback=False):
    segments = []
    active = None
    last_valid_frame = None
    last_box = None

    def finish_active():
        nonlocal active
        if active is not None:
            segments.append(active)
            active = None

    for frame_index, record in enumerate(detection_records):
        if record["scene_cut"]:
            finish_active()
            last_valid_frame = None
            last_box = None

        candidate = record["candidate"]
        if not record["candidate_valid"]:
            if active is not None and last_valid_frame is not None:
                if elapsed_seconds(detection_records, last_valid_frame, frame_index, fps, allow_legacy_fps_fallback=allow_legacy_fps_fallback) > SEGMENT_DROP_PERSIST_SECONDS:
                    finish_active()
                    last_valid_frame = None
                    last_box = None
            continue

        box = np.asarray(candidate["box"], dtype=np.float32)
        if active is not None and last_valid_frame is not None:
            gap_seconds = elapsed_seconds(detection_records, last_valid_frame, frame_index, fps, allow_legacy_fps_fallback=allow_legacy_fps_fallback)
            linked = track_person([candidate], last_box, width, height) is not None
            if gap_seconds > SEGMENT_DROP_PERSIST_SECONDS or not linked:
                finish_active()
                last_valid_frame = None
                last_box = None

        if active is None:
            active = {
                "start_frame": frame_index,
                "end_frame": frame_index,
                "valid_indices": [],
                "confidences": [],
                "boxes": [],
                "continuity_scores": [],
            }
        elif last_valid_frame is not None:
            active["continuity_scores"].append(
                box_continuity_score(last_box, box, width, height)
            )

        active["end_frame"] = frame_index
        active["valid_indices"].append(frame_index)
        active["confidences"].append(float(candidate["confidence"]))
        active["boxes"].append(box)
        last_valid_frame = frame_index
        last_box = box

    finish_active()

    for segment in segments:
        span = segment["end_frame"] - segment["start_frame"] + 1
        duration, duration_source = segment_duration_seconds(
            detection_records, segment["start_frame"], segment["end_frame"], fps,
            allow_legacy_fps_fallback=allow_legacy_fps_fallback,
        )
        segment["duration_seconds"] = duration
        segment["duration_source"] = duration_source
        segment["valid_ratio"] = len(segment["valid_indices"]) / max(span, 1)
        segment["mean_confidence"] = float(np.mean(segment["confidences"]))
        continuity = (
            float(np.mean(segment["continuity_scores"]))
            if segment["continuity_scores"] else 0.5
        )
        segment["mean_continuity"] = continuity
        segment["quality_score"] = (
            segment["duration_seconds"]
            * segment["valid_ratio"]
            * segment["mean_confidence"]
            * (0.5 + 0.5 * continuity)
        )
    return segments


class SegmentReviewError(RuntimeError):
    """No reliable automatic segment was found; save diagnostics for manual review."""


def choose_pitcher_segment(video_id, detection_records, fps, frame_count, width, height,
                           *, allow_legacy_fps_fallback=False):
    if video_id in VIDEO_SEGMENT_OVERRIDE:
        start_frame, end_frame = map(int, VIDEO_SEGMENT_OVERRIDE[video_id])
        if not (0 <= start_frame <= end_frame < frame_count):
            raise ValueError(
                f"VIDEO_SEGMENT_OVERRIDE 범위 오류: {(start_frame, end_frame)}, "
                f"유효 범위 0..{frame_count - 1}"
            )
        valid_indices = [
            i for i in range(start_frame, end_frame + 1)
            if detection_records[i]["candidate_valid"]
        ]
        if not valid_indices:
            raise RuntimeError("수동 지정 구간에서 투수 후보 bbox를 찾지 못했습니다.")
        duration, duration_source = segment_duration_seconds(
            detection_records, start_frame, end_frame, fps,
            allow_legacy_fps_fallback=allow_legacy_fps_fallback,
        )
        identity_ambiguous = any(
            int(detection_records[i].get("mound_candidate_count", 0)) > 1
            for i in range(start_frame, end_frame + 1)
        ) and video_id not in PITCHER_PERSON_INDEX_OVERRIDE
        segment = {
            "start_frame": start_frame,
            "end_frame": end_frame,
            "valid_indices": valid_indices,
            "duration_seconds": duration,
            "duration_source": duration_source,
            "valid_ratio": len(valid_indices) / (end_frame - start_frame + 1),
            "mean_confidence": float(np.mean([
                detection_records[i]["candidate"]["confidence"] for i in valid_indices
            ])),
            "mean_continuity": np.nan,
            "quality_score": np.nan,
            "override": True,
        }
        review_required = segment["valid_ratio"] < SEGMENT_MIN_VALID_RATIO or identity_ambiguous
        return segment, "override", review_required, np.nan

    segments = build_pitcher_segments(
        detection_records, fps, width, height,
        allow_legacy_fps_fallback=allow_legacy_fps_fallback,
    )
    eligible = [
        segment for segment in segments
        if segment["duration_seconds"] >= SEGMENT_MIN_STABLE_SECONDS
        and segment["valid_ratio"] >= SEGMENT_MIN_VALID_RATIO
    ]
    if not eligible:
        preview = [
            (round(s["duration_seconds"], 2), round(s["valid_ratio"], 2))
            for s in sorted(segments, key=lambda s: s["quality_score"], reverse=True)[:5]
        ]
        raise SegmentReviewError(
            "기준을 만족하는 안정적인 투수 구간을 찾지 못했습니다. "
            f"감지된 후보 (duration sec, valid ratio): {preview}"
        )

    eligible.sort(key=lambda segment: segment["quality_score"], reverse=True)
    selected = eligible[0]
    competitor_score = eligible[1]["quality_score"] if len(eligible) > 1 else np.nan
    ambiguous = bool(
        len(eligible) > 1
        or any(
            int(detection_records[i].get("mound_candidate_count", 0)) > 1
            for i in range(selected["start_frame"], selected["end_frame"] + 1)
        )
    )
    selected["override"] = False
    return selected, "auto", ambiguous, competitor_score


def save_detection_timeline(video_id, records, segment, fps):
    timeline = np.asarray([
        record_timestamp_sec(record, index, fps)
        for index, record in enumerate(records)
    ], dtype=float)
    confidence = np.asarray([
        record["candidate"]["confidence"] if record["candidate"] is not None else np.nan
        for record in records
    ], dtype=float)
    fig, axis = plt.subplots(figsize=(12, 3.5))
    axis.plot(timeline, confidence, linewidth=1, label="selected candidate (source PTS)")
    axis.axhline(PERSON_DETECTION_THRESHOLD, color="gray", linestyle=":", linewidth=1,
                 label="detector inclusion threshold")
    axis.axhline(SEGMENT_MIN_DETECTOR_CONFIDENCE, color="orange", linestyle="--", linewidth=1,
                 label="segment minimum confidence")
    if segment is not None:
        axis.axvspan(timeline[segment["start_frame"]], timeline[segment["end_frame"]],
                     color="green", alpha=0.18, label="selected segment")
    cut_frames = [i for i, record in enumerate(records) if record["scene_cut"]]
    for cut_frame in cut_frames:
        axis.axvline(timeline[cut_frame], color="red", alpha=0.35, linewidth=0.8)
    title = (
        f"{video_id}: detector pass and selected interval"
        if segment is not None else f"{video_id}: no stable segment selected"
    )
    axis.set(title=title, xlabel="source PTS time (sec; original offset retained)", ylabel="detector confidence", ylim=(0, 1.02))
    axis.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    path = VISUALIZATION_DIR / "detection" / f"{video_id}_detection_timeline.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_save_figure(fig, path, dpi=120)
    plt.close(fig)
    return path


def pose_qc_images_required(pose_quality_status, pose_qc_fields):
    """Keep actionable diagnostics without rendering every provisional review.

    These broad flags remain in raw/manifest QC; a diagnostic image sample is
    enough for them alone. Unknown future reasons conservatively keep images.
    """
    sampled_reasons = {
        "camera_view_unknown", "tracking_id_switch_risk_unknown",
        "joint_motion_outlier_requires_review", "joint_geometry_instability_requires_review",
    }
    reasons = set(filter(None, pose_qc_fields.get("qc_reasons", "").split(" | ")))
    return bool(pose_quality_status != "valid" or pose_qc_fields.get("qc_decision") == "reject"
                or reasons - sampled_reasons)


def save_pose_qc_frame(video_id, frame_index, frame_bgr, points, scores, box):
    annotated = draw_qc_frame(frame_bgr, points, scores, box)
    if box is None:
        cv2.putText(annotated, "No reliable pitcher detection", (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    atomic_cv2_imwrite(SOURCE_FRAME_DIR / f"{video_id}_frame_{frame_index:05d}.jpg", frame_bgr)
    return atomic_cv2_imwrite(POSE_OVERLAY_DIR / f"{video_id}_frame_{frame_index:05d}.jpg", annotated)


def save_detection_contact_sheet(video_id, video_path, records, segment, width, height):
    if not SAVE_SEGMENT_DETECTION_PREVIEWS:
        return None
    if segment is None:
        start = end = None
        frame_ids = list(dict.fromkeys([0, len(records) // 2, len(records) - 1]))
    else:
        start = segment["start_frame"]
        end = segment["end_frame"]
        frame_ids = list(dict.fromkeys([
            start,
            start + (end - start) // 3,
            start + 2 * (end - start) // 3,
            end,
        ]))
    cap = cv2.VideoCapture(str(video_path))
    previews = []
    try:
        for frame_index in frame_ids:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame_bgr = cap.read()
            if not ok:
                continue
            record = records[frame_index]
            selected = (
                record["candidate"]
                if start is not None
                and start <= frame_index <= end
                and record["candidate_valid"]
                else None
            )
            preview = draw_detection_preview(
                frame_bgr, record["detections"], width, height, selected=selected
            )
            cv2.putText(
                preview, (
                    f"frame {frame_index} | segment {start}-{end}"
                    if start is not None else f"frame {frame_index} | no segment selected"
                ),
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3,
            )
            cv2.putText(
                preview, (
                    f"frame {frame_index} | segment {start}-{end}"
                    if start is not None else f"frame {frame_index} | no segment selected"
                ),
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 1,
            )
            previews.append((frame_index, cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()

    if not previews:
        return None
    ncols = min(2, len(previews))
    nrows = int(math.ceil(len(previews) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 4.2 * nrows), squeeze=False)
    axes = axes.ravel()
    for axis, (frame_index, image) in zip(axes, previews):
        axis.imshow(image)
        axis.set_title(f"frame {frame_index}")
        axis.axis("off")
    for axis in axes[len(previews):]:
        axis.axis("off")
    sheet_title = (
        f"{video_id}: selected segment and boundary detections"
        if start is not None else f"{video_id}: detections, no segment selected"
    )
    fig.suptitle(sheet_title)
    fig.tight_layout()
    path = VISUALIZATION_DIR / "detection" / f"{video_id}_segment_detection.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_save_figure(fig, path, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return path


def _segment_semantics(shot_first_evidence):
    if shot_first_evidence is not None and shot_first_evidence.get("clip_scene_filter_enabled"):
        return "clip_scene_filtered_person_visible_segment; pitcher identity and pitch action remain unverified"
    return "pitcher_visible_segment; pitching motion is not inferred"


def save_detection_trace(video_id, records, width, height, fps, row, segment=None,
                         selection_method="unknown", review_required=False,
                         competitor_score=np.nan, expected_fingerprint="",
                         provenance=None, reader_metadata=None, shot_first_evidence=None):
    """Persist the complete decoded detection timeline and segment evidence."""
    reader_metadata = reader_metadata or {}
    provenance = provenance or {}
    source_frame_count = len(records)
    trace_records = records
    frame_count = source_frame_count
    counts = np.asarray([len(record["detections"]) for record in trace_records], dtype=np.int32)
    offsets = np.r_[np.int64(0), np.cumsum(counts, dtype=np.int64)].astype(np.int64)
    all_detections = [item for record in trace_records for item in record["detections"]]
    boxes = np.asarray([item["box"] for item in all_detections], dtype=np.float32).reshape(-1, 4)
    footpoints = np.asarray([
        person_foot_point_normalized(item, width, height) for item in all_detections
    ], dtype=np.float32).reshape(-1, 2)
    confidences = np.asarray([item["confidence"] for item in all_detections], dtype=np.float32)
    person_ids = np.asarray([item["person_id"] for item in all_detections], dtype=np.int16)
    box_scale = np.asarray([width, height, width, height], dtype=np.float32)

    selected_boxes = np.full((frame_count, 4), np.nan, dtype=np.float32)
    selected_confidences = np.full(frame_count, np.nan, dtype=np.float32)
    selected_person_ids = np.full(frame_count, -1, dtype=np.int16)
    selected_valid = np.zeros(frame_count, dtype=bool)
    selected_footpoints = np.full((frame_count, 2), np.nan, dtype=np.float32)
    mound_candidate_counts = np.zeros(frame_count, dtype=np.int16)
    for frame_index, record in enumerate(trace_records):
        mound_candidate_counts[frame_index] = int(record.get("mound_candidate_count", 0))
        candidate = record["candidate"]
        if candidate is None:
            continue
        selected_boxes[frame_index] = np.asarray(candidate["box"], dtype=np.float32)
        selected_confidences[frame_index] = float(candidate["confidence"])
        selected_person_ids[frame_index] = int(candidate["person_id"])
        selected_valid[frame_index] = bool(record["candidate_valid"])
        selected_footpoints[frame_index] = person_foot_point_normalized(candidate, width, height)

    segments = build_pitcher_segments(records, fps, width, height) if records else []
    segment_summary = np.asarray([
        [item["start_frame"], item["end_frame"], item["duration_seconds"],
         item["valid_ratio"], item["mean_confidence"], item["mean_continuity"],
         item["quality_score"]]
        for item in segments
    ], dtype=np.float32).reshape(-1, 7)
    selected_segment = np.asarray(
        [segment["start_frame"], segment["end_frame"]] if segment is not None else [-1, -1],
        dtype=np.int32,
    )
    selected_mask = np.zeros(frame_count, dtype=bool)
    if segment is not None:
        selected_mask[selected_segment[0]:selected_segment[1] + 1] = True
    trace_scope = "shot_selected_shots" if shot_first_evidence is not None else "full_video"
    if shot_first_evidence is None:
        detector_coverage = np.ones(frame_count, dtype=bool)
        sampled_frame_mask = np.zeros(frame_count, dtype=bool)
        candidate_shot_mask = np.zeros(frame_count, dtype=bool)
        shot_ids = np.full(frame_count, -1, dtype=np.int32)
        camera_views = np.full(frame_count, "unknown", dtype="U32")
        shot_manifest_json = "[]"
    else:
        detector_coverage = np.asarray(shot_first_evidence.get("detector_coverage_mask"), dtype=bool)
        sampled_frame_mask = np.asarray(shot_first_evidence.get("sampled_frame_mask"), dtype=bool)
        if detector_coverage.shape != (frame_count,) or sampled_frame_mask.shape != (frame_count,):
            raise ValueError("shot_first detector coverage and sample masks must align with the full source timeline")
        candidate_shot_mask = np.zeros(frame_count, dtype=bool)
        shot_ids = np.asarray([int(record.get("shot_id", -1)) for record in records], dtype=np.int32)
        camera_views = np.full(frame_count, "unknown", dtype="U32")
        for shot in shot_first_evidence.get("shots", []):
            start, end = int(shot["start_frame"]), int(shot["end_frame"])
            if shot.get("candidate"):
                candidate_shot_mask[start:end + 1] = True
            camera_views[start:end + 1] = str(shot.get("camera_view", "unknown"))
        shot_manifest = []
        for shot in shot_first_evidence.get("shots", []):
            shot_manifest.append({
                key: value for key, value in shot.items()
                if not key.startswith("_")
            })
        shot_manifest_json = json.dumps(plain_json_value(shot_manifest), ensure_ascii=False, sort_keys=True)

    provisional_track_ids = np.asarray([
        int(record.get("provisional_track_id", -1)) for record in trace_records
    ], dtype=np.int32)
    tracking_statuses = np.asarray([
        str(record.get("tracking_status", "not_available")) for record in trace_records
    ], dtype="U40")

    frame_indices = np.arange(frame_count, dtype=np.int32)
    timestamps = np.asarray([
        record_timestamp_sec(record, index, fps)
        for index, record in enumerate(records)
    ], dtype=np.float64)
    pts_values = np.asarray([
        -1 if record.get("pts") is None else int(record["pts"])
        for record in records
    ], dtype=np.int64)
    pts_valid = np.asarray([record.get("pts") is not None for record in records], dtype=bool)
    time_base_num = int(reader_metadata.get("time_base_num", records[0].get("time_base_num", 0) if records else 0))
    time_base_den = int(reader_metadata.get("time_base_den", records[0].get("time_base_den", 0) if records else 0))
    output_path = DETECTION_DIR / f"{video_id}.npz"
    return atomic_save_npz(
        output_path,
        schema_version=np.asarray("detection_trace_v2"),
        trace_scope=np.asarray(trace_scope),
        video_id=np.asarray(str(video_id)),
        run_id=np.asarray(RUN_ID),
        play_id=np.asarray(str(row.get("play_id", video_id))),
        pitch_type=np.asarray(str(row.get("pitch", ""))),
        season=np.asarray(str(row.get("season", "unknown"))),
        camera_view=np.asarray(str(row.get("camera_view", "unknown"))),
        camera_view_source=np.asarray(str(row.get("camera_view_source", "unknown"))),
        inference_version=np.asarray(INFERENCE_VERSION),
        extraction_fingerprint=np.asarray(expected_fingerprint),
        detector_checkpoint=np.asarray(DETECTOR_CHECKPOINT),
        detector_preprocessing_requested=np.asarray(DETECTOR_PREPROCESSING_REQUESTED),
        detector_preprocessing_mode=np.asarray(DETECTOR_PREPROCESSING_FINGERPRINT_BACKEND),
        detector_preprocessing_backend=np.asarray(DETECTOR_PREPROCESSING_BACKEND),
        detector_preprocessing_fallback_reason=np.asarray(DETECTOR_PREPROCESSING_FALLBACK_REASON),
        detector_model_revision=np.asarray(MODEL_REVISIONS.get("detector_model", "unresolved")),
        detector_processor_revision=np.asarray(MODEL_REVISIONS.get("detector_processor", "unresolved")),
        pose_model_revision=np.asarray(MODEL_REVISIONS.get("pose_model", "unresolved")),
        pose_processor_revision=np.asarray(MODEL_REVISIONS.get("pose_processor", "unresolved")),
        original_fps=np.asarray(fps, dtype=np.float64),
        fps_status=np.asarray(fps_status_for(fps)),
        resolution=np.asarray([width, height], dtype=np.int32),
        aspect_ratio=np.asarray(width / max(float(height), 1.0), dtype=np.float32),
        source_video_frame_count=np.asarray(source_frame_count, dtype=np.int32),
        declared_frame_count=np.asarray(reader_metadata.get("declared_frame_count", 0), dtype=np.int32),
        trace_frame_start=np.asarray(0, dtype=np.int32),
        trace_frame_end=np.asarray(max(source_frame_count - 1, -1), dtype=np.int32),
        full_video_detection_total=np.asarray(int(counts.sum()) if trace_scope == "full_video" else -1, dtype=np.int32),
        selected_shot_detection_total=np.asarray(int(counts.sum()), dtype=np.int32),
        full_video_scene_cut_count=np.asarray(sum(bool(record["scene_cut"]) for record in records), dtype=np.int32),
        timestamp_source=np.asarray("source packet PTS * exact stream time_base; original offset retained"),
        decoder_backend=np.asarray(str(reader_metadata.get("decoder_backend", "unknown"))),
        codec_name=np.asarray(str(reader_metadata.get("codec_name", "unknown"))),
        timestamp_uncertainty_sec=np.asarray(np.nan, dtype=np.float64),
        time_base_num=np.asarray(time_base_num, dtype=np.int64),
        time_base_den=np.asarray(time_base_den, dtype=np.int64),
        pts=pts_values,
        pts_valid=pts_valid,
        coordinate_convention=np.asarray("pixel XYXY; normalized values divide x by width and y by height"),
        segment_semantics=np.asarray(_segment_semantics(shot_first_evidence)),
        detection_threshold=np.asarray(PERSON_DETECTION_THRESHOLD, dtype=np.float32),
        segment_min_confidence=np.asarray(SEGMENT_MIN_DETECTOR_CONFIDENCE, dtype=np.float32),
        segment_min_stable_seconds=np.asarray(SEGMENT_MIN_STABLE_SECONDS, dtype=np.float32),
        segment_min_valid_ratio=np.asarray(SEGMENT_MIN_VALID_RATIO, dtype=np.float32),
        segment_drop_persistence_seconds=np.asarray(SEGMENT_DROP_PERSIST_SECONDS, dtype=np.float32),
        scene_cut_histogram_threshold=np.asarray(
            float(shot_first_evidence.get("scene_cut_threshold", SCENE_CUT_HISTOGRAM_THRESHOLD))
            if shot_first_evidence is not None else SCENE_CUT_HISTOGRAM_THRESHOLD,
            dtype=np.float32,
        ),
        clip_scene_filter_enabled=np.asarray(
            bool(shot_first_evidence and shot_first_evidence.get("clip_scene_filter_enabled")),
            dtype=bool,
        ),
        clip_scene_filter_version=np.asarray(
            str(shot_first_evidence.get("clip_scene_filter_version", "disabled"))
            if shot_first_evidence is not None else "disabled"
        ),
    multiple_eligible_segments_require_review=np.asarray(True, dtype=bool),
        frame_indices=frame_indices,
        timestamps_sec=timestamps,
        detector_coverage_mask=detector_coverage,
        sampled_frame_mask=sampled_frame_mask,
        candidate_shot_mask=candidate_shot_mask,
        shot_id_by_frame=shot_ids,
        camera_view_by_frame=camera_views,
        shot_manifest_json=np.asarray(shot_manifest_json),
        scene_cut_scores=np.asarray([record["scene_cut_score"] for record in trace_records], dtype=np.float32),
        scene_cut_flags=np.asarray([record["scene_cut"] for record in trace_records], dtype=bool),
        frame_detection_offsets=offsets,
        person_boxes_xyxy_px=boxes,
        person_boxes_xyxy_normalized=boxes / box_scale,
        person_footpoints_normalized=footpoints,
        person_confidences=confidences,
        person_ids_frame_local=person_ids,
        person_detection_counts=counts,
        mound_roi_candidate_counts=mound_candidate_counts,
        selected_person_boxes_xyxy_px=selected_boxes,
        selected_person_boxes_xyxy_normalized=selected_boxes / box_scale,
        selected_person_confidences=selected_confidences,
        selected_person_ids_frame_local=selected_person_ids,
        provisional_track_id_by_frame=provisional_track_ids,
        tracking_status_by_frame=tracking_statuses,
        selected_person_footpoints_normalized=selected_footpoints,
        selected_person_valid=selected_valid,
        segment_candidates=segment_summary,
        candidate_segment_count=np.asarray(len(segment_summary), dtype=np.int32),
        segment_candidate_columns=np.asarray([
            "start_frame", "end_frame", "duration_sec", "valid_ratio",
            "mean_confidence", "mean_continuity", "quality_score",
        ]),
        selected_segment_frames=selected_segment,
        selected_segment_mask=selected_mask,
        segment_selection_method=np.asarray(str(selection_method)),
        selection_review_required=np.asarray(bool(review_required), dtype=bool),
        segment_review_required=np.asarray(bool(review_required)),
        review_reasons=np.asarray(
            (["selection_or_source_review"] if review_required else [])
            + (["shot_first_candidate_review"] if shot_first_evidence is not None and any(
                shot.get("candidate_review_required") or shot.get("pitcher_identity_ambiguous")
                for shot in shot_first_evidence.get("shots", []) if shot.get("candidate")
            ) else []), dtype=np.str_,
        ),
        source_seek_retry=np.asarray(False, dtype=bool),
        competitor_segment_quality_score=np.asarray(competitor_score, dtype=np.float32),
        mound_roi_normalized=np.asarray(PITCHER_MOUND_ROI_NORMALIZED, dtype=np.float32),
        resolved_video_url=np.asarray(str(provenance.get("resolved_video_url", ""))),
        video_sha256=np.asarray(str(provenance.get("video_sha256", ""))),
        video_bytes=np.asarray(int(provenance.get("video_bytes", 0)), dtype=np.int64),
    )


def save_detection_trace_from_raw(raw_path):
    """Refuse to fabricate a full-video trace from selected-segment raw poses."""
    raise RuntimeError(
        "Detection trace backfill is disabled: selected-segment raw poses cannot "
        "reconstruct full-video detections, scene evidence, or source PTS coverage."
    )


def box_xyxy_to_xywh(box, width, height):
    x1, y1, x2, y2 = map(float, box)
    pad_x = max((x2 - x1) * 0.08, 2)
    pad_y = max((y2 - y1) * 0.08, 2)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width - 1, x2 + pad_x)
    y2 = min(height - 1, y2 + pad_y)
    return np.asarray([x1, y1, max(x2 - x1, 1), max(y2 - y1, 1)], dtype=np.float32)


def _infer_vitpose_batch(frame_and_boxes):
    boxes_by_image = [
        [np.asarray(item[1], dtype=np.float32).reshape(4).tolist()]
        for item in frame_and_boxes
    ]
    with PIPELINE_PROFILER.stage("pose_preprocess", items=len(frame_and_boxes)):
        pixels = vitpose_pixels_from_rgb(
            frame_and_boxes, pose_processor, backend="opencv"
        )
        inputs = {"pixel_values": torch.from_numpy(pixels).to(
            POSE_DEVICE, non_blocking=True
        )}
    with PIPELINE_PROFILER.stage("pose_forward", items=len(frame_and_boxes), cuda=CUDA_EVENT_PROFILING):
        with torch.inference_mode(), _cuda_autocast():
            outputs = _compiled_model_forward("pose", inputs)
    # Transformers' CPU DARK/SciPy implementation does not accept fp16 arrays.
    outputs.heatmaps = outputs.heatmaps.float()
    with PIPELINE_PROFILER.stage("pose_postprocess", items=len(frame_and_boxes)):
        results = pose_processor.post_process_pose_estimation(outputs, boxes=boxes_by_image)
    batch_poses = []
    for image_results in results:
        if not image_results:
            batch_poses.append(None)
            continue
        pose = image_results[0]
        points = pose["keypoints"].detach().float().cpu().numpy()
        scores = pose["scores"].detach().float().cpu().numpy().reshape(-1)
        if points.shape[0] != 17:
            raise ValueError(f"COCO-17 keypoint 수가 아닙니다: {points.shape}")
        batch_poses.append((points, scores))
    return batch_poses


def run_vitpose_batch(frame_and_boxes):
    if pose_model is None:
        raise RuntimeError("ViTPose 모델이 준비되지 않았습니다.")
    return _infer_with_oom_backoff(
        list(frame_and_boxes), _infer_vitpose_batch, POSE_BATCH_SIZE, "ViTPose"
    )


def run_vitpose(frame_rgb, box_xywh):
    """Single-frame compatibility wrapper for saved-frame plotting/QC helpers."""
    return run_vitpose_batch([(frame_rgb, box_xywh)])[0]

# %% [markdown]
# ## 7. ViTPose COCO-17 Extraction

# %% [cell 18]
def finite_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else np.nan


def assess_pose_quality(points, scores, confidence_threshold=KEYPOINT_CONFIDENCE_THRESHOLD,
                        minimum_valid_frame_ratio=MIN_POSE_VALID_RATIO,
                        minimum_confident_frame_ratio=MIN_CONFIDENT_POSE_FRAME_RATIO,
                        minimum_throwing_arm_ratio=MIN_THROWING_ARM_CONFIDENT_RATIO):
    """Summarize missing and confidence-limited COCO-17 poses without changing raw values."""
    points = np.asarray(points)
    scores = np.asarray(scores)
    if points.ndim != 3 or points.shape[1:] != (17, 2):
        raise ValueError(f"Pose coordinates must have shape (frames, 17, 2), got {points.shape}.")
    if scores.shape != points.shape[:2]:
        raise ValueError(f"Pose scores must have shape {points.shape[:2]}, got {scores.shape}.")
    if len(points) == 0:
        raise ValueError("At least one selected source frame is required for pose quality assessment.")
    valid_mask = np.isfinite(points).all(axis=2) & np.isfinite(scores)
    valid_ratio = float(np.any(valid_mask, axis=1).mean())
    confident_mask = valid_mask & (scores >= float(confidence_threshold))
    confident_frame_ratio = float(np.any(confident_mask, axis=1).mean())
    confident_joint_ratio = float(confident_mask.mean())
    throwing_arm_ratio = float(np.mean(
        np.isfinite(scores[:, 10]) & (scores[:, 10] >= float(confidence_threshold))
    ))
    if valid_ratio == 0:
        status = "no_valid_pose"
    elif valid_ratio < float(minimum_valid_frame_ratio):
        status = "low_pose_valid_ratio"
    elif confident_frame_ratio == 0:
        status = "no_confident_pose"
    elif confident_frame_ratio < float(minimum_confident_frame_ratio):
        status = "low_confident_pose"
    elif throwing_arm_ratio < float(minimum_throwing_arm_ratio):
        status = "low_throwing_arm_confidence"
    else:
        status = "valid"
    return {
        "pose_valid_mask": valid_mask,
        "pose_valid_ratio": valid_ratio,
        "pose_confident_frame_ratio": confident_frame_ratio,
        "pose_confident_joint_ratio": confident_joint_ratio,
        "throwing_arm_confident_ratio": throwing_arm_ratio,
        "pose_quality_status": status,
    }


def pose_qc_manifest_fields(points, scores, row, *, scene_cut_flags=None, image_width=None, image_height=None,
                            tracking_id_switch_risk="unknown", camera_view_override=None,
                            timestamps_sec=None):
    """Return additive, hand-aware pose QC fields without modifying raw arrays."""
    camera_view = str(camera_view_override or row.get("camera_view", "unknown") or "unknown")
    summary = compute_pose_qc(
        points,
        scores,
        throwing_hand=metadata_throwing_hand(row),
        confidence_threshold=KEYPOINT_CONFIDENCE_THRESHOLD,
        scene_cut_flags=scene_cut_flags,
        timestamps_sec=timestamps_sec,
        tracking_id_switch_risk=tracking_id_switch_risk,
        camera_view=camera_view,
        image_width=image_width,
        image_height=image_height,
    )
    camera_review = bool(summary["camera_view_review_required"])
    return {
        "pose_qc_status": summary["pose_quality_status"],
        "pose_measurement_status": summary["measurement_status"],
        "qc_config_version": summary["qc_config_version"],
        "qc_thresholds_json": json.dumps(summary["qc_thresholds"], sort_keys=True, separators=(",", ":")),
        "qc_decision": summary["qc_decision"],
        "qc_reasons": " | ".join(summary["qc_reasons"]),
        "throwing_arm_usable_valid_ratio": summary.get("throwing_arm_usable_valid_ratio"),
        "throwing_arm_contiguous_valid_ratio": summary.get("throwing_arm_contiguous_valid_ratio"),
        "out_of_bounds_joint_ratio": summary.get("out_of_bounds_joint_ratio"),
        "out_of_bounds_joint_flag": summary.get("out_of_bounds_joint_flag"),
        "joint_motion_outlier_count": summary.get("joint_motion_outlier_count"),
        "joint_motion_outlier_frames_json": json.dumps(summary.get("joint_motion_outlier_frames", []), separators=(",", ":")),
        "joint_motion_max_body_lengths_per_sec": summary.get("joint_motion_max_body_lengths_per_sec"),
        "joint_motion_outlier_threshold_body_lengths_per_sec": summary.get("joint_motion_outlier_threshold_body_lengths_per_sec"),
        "bone_length_anomaly_count": summary.get("bone_length_anomaly_count"),
        "bone_length_anomaly_frames_json": json.dumps(summary.get("bone_length_anomaly_frames", []), separators=(",", ":")),
        "pose_joint_schema": summary["joint_schema"],
        "pose_joint_order_json": json.dumps(summary["joint_order"], separators=(",", ":")),
        "throwing_hand": metadata_throwing_hand(row) or "unknown",
        "throwing_hand_status": summary["throwing_hand_status"],
        "joint_confident_ratio": summary["joint_confident_ratio"],
        "throwing_arm": summary["throwing_arm"],
        "glove_arm": summary["glove_arm"],
        "stride_leg": summary["stride_leg"],
        "pivot_leg": summary["pivot_leg"],
        "throwing_arm_joint_triplet_valid_ratio": summary["throwing_arm_joint_triplet_valid_ratio"],
        "glove_arm_joint_triplet_valid_ratio": summary["glove_arm_joint_triplet_valid_ratio"],
        "left_arm_joint_triplet_valid_ratio": summary["left_arm_joint_triplet_valid_ratio"],
        "right_arm_joint_triplet_valid_ratio": summary["right_arm_joint_triplet_valid_ratio"],
        "stride_leg_triplet_valid_ratio": summary.get("stride_leg_triplet_valid_ratio"),
        "pivot_leg_triplet_valid_ratio": summary.get("pivot_leg_triplet_valid_ratio"),
        "left_leg_joint_triplet_valid_ratio": summary["left_leg_joint_triplet_valid_ratio"],
        "right_leg_joint_triplet_valid_ratio": summary["right_leg_joint_triplet_valid_ratio"],
        "tracking_id_switch_risk": summary["tracking_id_switch_risk"],
        "camera_view_review_required": camera_review,
        "pose_qc_scene_cut_count": summary["scene_cut_count"],
    }


def manifest_pitch_identity_fields(row):
    """Carry observed external pitch keys so v2 backfill can resolve catalog IDs."""
    def first_value(*names):
        for name in names:
            value = row.get(name)
            if value is not None and str(value).strip().casefold() not in {"", "nan", "none", "<na>"}:
                return value
        return None

    return {
        "pitch_uid": first_value("catalog_pitch_uid", "pitch_uid"),
        "video_asset_id": first_value("catalog_video_asset_id", "video_asset_id"),
        "game_pk": first_value("game_pk", "gamePk", "game_id"),
        "pitcher_mlbam_id": first_value("pitcher_mlbam_id", "pitcher_id_value", "pitcher_id", "pitcherId"),
        "at_bat_number": first_value("at_bat_number", "atBatNumber"),
        "pitch_number": first_value("pitch_number", "pitchNumber"),
        "p_throws": metadata_throwing_hand(row),
    }


def person_override_anchor_index(video_id, actual_frame_count):
    """Place a manual person anchor inside a paired manual segment when possible."""
    bounds = VIDEO_SEGMENT_OVERRIDE.get(str(video_id))
    if bounds is not None and len(bounds) == 2:
        start, end = map(int, bounds)
        if 0 <= start <= end < int(actual_frame_count):
            return (start + end) // 2
    return int(actual_frame_count) // 2


def attempt_optional_qc(action, error_sink, label):
    """Record QC failures while allowing extraction and raw persistence to continue."""
    try:
        return action()
    except Exception as exc:
        error_sink.append(f"{label}: {type(exc).__name__}: {exc}")
        return None


def save_validated_raw_sequence(path, raw_fields, trace_payload, video_id, fingerprint):
    """Publish raw NPZ only after both source-timed payloads validate together."""
    validate_raw_payload(
        raw_fields, expected_video_id=video_id, expected_fingerprint=fingerprint,
    )
    validate_detection_payload(
        trace_payload, raw=raw_fields, expected_video_id=video_id,
        expected_fingerprint=fingerprint,
    )
    return save_raw_sequence(path, **raw_fields)


def measure_source_decode(packets):
    """Measure time spent advancing the decoder without measuring consumer wait."""
    iterator = iter(packets)
    try:
        while True:
            profiler = PIPELINE_PROFILER
            started = time.perf_counter()
            try:
                packet = next(iterator)
            except StopIteration:
                if profiler is not None:
                    profiler.record_elapsed("source_video_decode", time.perf_counter() - started)
                break
            except BaseException:
                if profiler is not None:
                    profiler.record_elapsed("source_video_decode", time.perf_counter() - started)
                raise
            if profiler is not None:
                profiler.record_elapsed("source_video_decode", time.perf_counter() - started, items=1)
                profiler.add_count("source_frames_decoded")
            yield packet
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            close()


def prepare_detection_packets(packets):
    """Prepare source frames on the bounded decode producer thread."""
    for packet in packets:
        profiler = PIPELINE_PROFILER
        if profiler is None:
            frame_rgb = cv2.cvtColor(packet["frame_bgr"], cv2.COLOR_BGR2RGB)
            histogram = make_frame_histogram(frame_rgb)
        else:
            with profiler.stage("detector_cpu_prepare", items=1, cuda=False):
                frame_rgb = cv2.cvtColor(packet["frame_bgr"], cv2.COLOR_BGR2RGB)
                histogram = make_frame_histogram(frame_rgb)
            profiler.add_count("source_frames_prepared")
        yield {**packet, "frame_rgb": frame_rgb, "histogram": histogram}


def _resize_shot_probe(rgb):
    rgb = np.asarray(rgb)
    scale = min(1.0, 640.0 / max(rgb.shape[1], 1))
    if scale < 1.0:
        probe_width = max(1, int(round(rgb.shape[1] * scale)))
        probe_height = max(1, int(round(rgb.shape[0] * scale)))
        return cv2.resize(rgb, (probe_width, probe_height), interpolation=cv2.INTER_AREA)
    return rgb.copy()


def _nearest_shot_probe_indices(shot, available_indices, *, expanded=False):
    start, end = int(shot["start_frame"]), int(shot["end_frame"])
    fractions = (0.0, 0.2, 0.5, 0.8, 1.0) if expanded else (0.0, 0.5, 1.0)
    available = [int(index) for index in available_indices if start <= int(index) <= end]
    if not available:
        return []
    return sorted({
        min(available, key=lambda index: (abs(index - (start + (end - start) * fraction)), index))
        for fraction in fractions
    })


def _shot_first_probe_frames(video_path, source_records, shots, width, height, probe_cache=None):
    """Return low-resolution proposal frames retained during the CPU scan."""
    if probe_cache is not None:
        return {int(index): np.asarray(frame) for index, frame in probe_cache.items()}
    probe_indices = {
        index for shot in shots for index in representative_frame_indices(shot, expanded=True)
    }
    probes = {}
    reader = SourceVideoReader(video_path)
    try:
        reader.__enter__()
        for packet in reader.iter_frames():
            frame_index = int(packet["frame_index"])
            if frame_index >= len(source_records):
                raise RuntimeError("Representative-frame decode exceeded the first-pass source frame count.")
            if int(packet["pts"]) != int(source_records[frame_index]["pts"]):
                raise RuntimeError(f"Representative-frame PTS mismatch at source frame {frame_index}.")
            if frame_index not in probe_indices:
                continue
            rgb = cv2.cvtColor(packet["frame_bgr"], cv2.COLOR_BGR2RGB)
            probes[frame_index] = _resize_shot_probe(rgb)
    finally:
        reader.close()
    missing_shots = [shot["shot_id"] for shot in shots if not _nearest_shot_probe_indices(
        shot, probes, expanded=True
    )]
    if missing_shots:
        raise RuntimeError(f"Representative-frame decode omitted every probe for shots {missing_shots[:8]}.")
    return probes


def _shot_first_sample_detections(probes, indices):
    """Run RT-DETR on deterministic, low-resolution proposal frames."""
    output = {}
    values = sorted(set(int(index) for index in indices))
    for offset in range(0, len(values), DETECTOR_BATCH_SIZE):
        batch_indices = values[offset:offset + DETECTOR_BATCH_SIZE]
        batch = detect_people_batch([probes[index] for index in batch_indices])
        if len(batch) != len(batch_indices):
            raise RuntimeError(
                f"RT-DETR proposal batch returned {len(batch)} results for {len(batch_indices)} frames."
            )
        for index, detections in zip(batch_indices, batch):
            output[index] = detections
    if PIPELINE_PROFILER is not None:
        PIPELINE_PROFILER.add_count("shot_first_sampled_detection_frames", len(values))
        PIPELINE_PROFILER.add_count("detector_source_frames", len(values))
    return output


def _track_match_costs(detections, reference_box, width, height):
    reference = np.asarray(reference_box, dtype=float)
    reference_center = np.array([(reference[0] + reference[2]) / 2, (reference[1] + reference[3]) / 2])
    reference_area = max((reference[2] - reference[0]) * (reference[3] - reference[1]), 1.0)
    diagonal = max(float(np.hypot(width, height)), 1.0)
    ranked = []
    for item in detections:
        box = np.asarray(item["box"], dtype=float)
        center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        distance = float(np.linalg.norm(center - reference_center) / diagonal)
        area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
        ratio = area / reference_area
        if distance > 0.18 or not (0.35 <= ratio <= 2.8):
            continue
        cost = 0.60 * distance + 0.30 * (1 - box_iou(box, reference)) + 0.10 * abs(np.log(ratio))
        ranked.append((float(cost), item))
    return sorted(ranked, key=lambda value: (value[0], int(value[1].get("person_id", -1))))


def _shot_first_assign_tracks(records, shot_evidence, width, height, video_id, row):
    """Track a conservative person anchor within each selected shot interval."""
    global_anchor = person_override_anchor_index(video_id, len(records))
    switch_frames = []
    pitcher_identity_review = False
    for record in records:
        record["candidate"] = None
        record["candidate_valid"] = False
        record["provisional_track_id"] = -1
        record["tracking_status"] = "shot_not_selected"
        record["tracking_id_switch_risk"] = "unknown"
    selected_camera = {"camera_view": "unknown", "source": "unknown", "confidence": 0.0,
                       "reason": "no_selected_candidate_shot"}
    for shot in shot_evidence["shots"]:
        for index in range(int(shot["start_frame"]), int(shot["end_frame"]) + 1):
            records[index]["shot_id"] = int(shot["shot_id"])
        if not shot["candidate"]:
            continue
        start, end = int(shot["start_frame"]), int(shot["end_frame"])
        shot["provisional_track_id"] = int(shot["shot_id"])
        shot["tracking_status"] = "awaiting_bbox_association"
        shot["tracking_switch_frames"] = []
        for index in range(start, end + 1):
            records[index]["tracking_status"] = "awaiting_bbox_association"
        available = [index for index in range(start, end + 1) if records[index]["detector_coverage"] and records[index]["detections"]]
        if not available:
            shot["candidate_reason"] = "proposal_person_not_confirmed_in_dense_pass"
            shot["candidate"] = False
            shot["tracking_status"] = "candidate_missing_in_dense_pass"
            for index in range(start, end + 1):
                records[index]["tracking_status"] = "candidate_missing_in_dense_pass"
            continue

        representative_boxes = []
        for index in representative_frame_indices(shot):
            if index in available:
                representative_boxes.extend(item["box"] for item in records[index]["detections"])
        camera = infer_camera_view(
            representative_boxes,
            width=width,
            height=height,
            manual_view=reviewed_manual_camera_view(row),
        )
        shot["camera_view"] = camera["camera_view"]
        shot["camera_view_source"] = camera["source"]
        shot["camera_view_confidence"] = float(camera["confidence"])
        shot["camera_view_reason"] = camera["reason"]

        anchor_index = global_anchor if global_anchor in available else min(available, key=lambda index: abs(index - (start + end) / 2))
        anchor_detections = records[anchor_index]["detections"]
        person_override = PITCHER_PERSON_INDEX_OVERRIDE.get(str(video_id)) if anchor_index == global_anchor else None
        if person_override is not None:
            matches = [item for item in anchor_detections if int(item["person_id"]) == int(person_override)]
            if not matches:
                shot["candidate_reason"] = "manual_person_override_missing_at_anchor"
                shot["candidate_review_required"] = True
                pitcher_identity_review = True
                continue
            anchor = matches[0]
            identity_ambiguous = False
            identity_reason = "reviewed_person_index_override"
        else:
            ranked = person_candidate_scores(
                anchor_detections,
                width=width,
                height=height,
                mound_roi=PITCHER_MOUND_ROI_NORMALIZED,
            )
            if not ranked:
                shot["tracking_status"] = "anchor_person_not_found"
                continue
            anchor = ranked[0][1]
            # RT-DETR person class and generic box geometry do not prove
            # pitcher identity, even when only one person is visible.
            identity_ambiguous = True
            identity_reason = (
                "multiple_person_candidates_require_visual_identity_review"
                if len(ranked) > 1 else "person_class_alone_does_not_prove_pitcher_identity"
            )
        shot["pitcher_anchor_frame"] = int(anchor_index)
        shot["pitcher_anchor_person_id"] = int(anchor["person_id"])
        shot["pitcher_identity_ambiguous"] = bool(identity_ambiguous)
        shot["pitcher_identity_reason"] = identity_reason
        if identity_ambiguous:
            shot["candidate_review_required"] = True
            pitcher_identity_review = True

        records[anchor_index]["candidate"] = anchor
        records[anchor_index]["candidate_valid"] = candidate_is_valid(anchor)
        records[anchor_index]["provisional_track_id"] = int(shot["shot_id"])
        records[anchor_index]["tracking_status"] = (
            "manual_anchor_provisional_track" if not identity_ambiguous
            else "identity_unverified_provisional_anchor"
        )
        for direction in (-1, 1):
            indices = range(anchor_index - 1, start - 1, -1) if direction < 0 else range(anchor_index + 1, end + 1)
            reference = np.asarray(anchor["box"], dtype=np.float32)
            last_valid = anchor_index
            for index in indices:
                record = records[index]
                if not record["detector_coverage"] or not record["detections"]:
                    record["candidate"] = None
                    record["candidate_valid"] = False
                    record["tracking_status"] = "detection_missing"
                    if elapsed_seconds(records, min(index, last_valid), max(index, last_valid)) > SEGMENT_DROP_PERSIST_SECONDS:
                        break
                    continue
                matches = _track_match_costs(record["detections"], reference, width, height)
                if not matches:
                    record["candidate"] = None
                    record["candidate_valid"] = False
                    record["tracking_status"] = "bbox_match_missing"
                    if elapsed_seconds(records, min(index, last_valid), max(index, last_valid)) > SEGMENT_DROP_PERSIST_SECONDS:
                        break
                    continue
                if len(matches) > 1 and matches[1][0] - matches[0][0] < 0.05:
                    record["tracking_id_switch_risk"] = "high"
                    record["tracking_status"] = "ambiguous_person_match"
                    record["candidate"] = None
                    record["candidate_valid"] = False
                    switch_frames.append(index)
                    shot["tracking_switch_frames"].append(index)
                    continue
                tracked = matches[0][1]
                record["candidate"] = tracked
                record["candidate_valid"] = candidate_is_valid(tracked)
                record["provisional_track_id"] = int(shot["shot_id"])
                record["tracking_status"] = (
                    "provisional_bbox_match" if identity_ambiguous
                    else "manual_anchor_bbox_match"
                )
                reference = np.asarray(tracked["box"], dtype=np.float32)
                last_valid = index
        shot["tracking_status"] = (
            "provisional_bbox_track_review_required" if identity_ambiguous
            else "manual_anchor_bbox_track"
        )
    shot_evidence["tracking_switch_frames"] = sorted(set(switch_frames))
    shot_evidence["pitcher_identity_review_required"] = bool(pitcher_identity_review)
    shot_evidence["tracking_id_switch_risk"] = "high" if switch_frames else "unknown"
    candidates = [shot for shot in shot_evidence["shots"] if shot.get("candidate")]
    shot_evidence["candidate_shot_count"] = len(candidates)
    if candidates:
        selected_shot_id = int(candidates[0]["shot_id"])
        selected_camera = {
            "camera_view": candidates[0].get("camera_view", "unknown"),
            "source": candidates[0].get("camera_view_source", "unknown"),
            "confidence": candidates[0].get("camera_view_confidence", 0.0),
            "reason": candidates[0].get("camera_view_reason", "unknown"),
        }
    shot_evidence["selected_camera_view"] = selected_camera
    return switch_frames


def get_clip_scene_scorer():
    """Load CLIP only during explicitly enabled shot-first video extraction."""
    global CLIP_SCENE_SCORER
    if CLIP_SCENE_SCORER is None:
        CLIP_SCENE_SCORER = OpenAIClipSceneScorer(CLIP_SCENE_CHECKPOINT)
    return CLIP_SCENE_SCORER


def run_shot_first_detection(
    video_path, records, width, height, row, *, probe_cache=None, scene_classifier=None,
):
    """Segment on CPU, probe shots, then run dense RT-DETR only in proposals."""
    if scene_classifier is None and CLIP_SCENE_FILTER_ENABLED:
        scene_classifier = get_clip_scene_scorer()
    clip_filter_enabled = scene_classifier is not None
    cut_threshold = CLIP_SCENE_CUT_THRESHOLD if clip_filter_enabled else SCENE_CUT_HISTOGRAM_THRESHOLD
    shots = segment_shots(
        records,
        cut_threshold=cut_threshold,
        short_shot_frames=SHOT_FIRST_SHORT_SHOT_MIN_FRAMES,
        uncertainty_margin=SHOT_FIRST_SCENE_CUT_UNCERTAINTY_MARGIN,
        cut_merge_window_frames=(CLIP_SCENE_CUT_MERGE_WINDOW_FRAMES if clip_filter_enabled else 0),
    )
    cut_boundaries = {int(shot["start_frame"]) for shot in shots[1:]}
    for shot in shots:
        for frame_index in range(int(shot["start_frame"]), int(shot["end_frame"]) + 1):
            records[frame_index]["shot_id"] = int(shot["shot_id"])
    if clip_filter_enabled:
        for frame_index in cut_boundaries:
            records[frame_index]["scene_cut"] = True
    probes = _shot_first_probe_frames(video_path, records, shots, width, height, probe_cache)
    available_probe_indices = sorted(probes)
    initial_by_shot = {
        int(shot["shot_id"]): _nearest_shot_probe_indices(shot, available_probe_indices)
        for shot in shots
    }
    expanded_by_shot = {
        int(shot["shot_id"]): _nearest_shot_probe_indices(
            shot, available_probe_indices, expanded=True,
        )
        for shot in shots
    }
    initial_indices = [index for indices in initial_by_shot.values() for index in indices]
    sample_detections = _shot_first_sample_detections(probes, initial_indices)
    expand_shot_ids = []
    for shot in shots:
        if shot.get("clip_scene_class") == "studio":
            continue
        indices = initial_by_shot[int(shot["shot_id"])]
        counts = [len(sample_detections.get(index, ())) for index in indices]
        if (not any(counts) or any(count > 1 for count in counts) or len(set(counts)) > 1
                or shot["short_shot"] or shot["boundary_uncertain"]):
            expand_shot_ids.append(int(shot["shot_id"]))
    extra_indices = [
        index
        for shot_id in expand_shot_ids
        for index in expanded_by_shot[shot_id]
        if index not in initial_by_shot[shot_id]
    ]
    sample_detections.update(_shot_first_sample_detections(probes, extra_indices))
    evaluated_shots = []
    for shot in shots:
        shot_copy = dict(shot)
        shot_id = int(shot["shot_id"])
        shot_copy["_evaluated_frame_indices"] = (
            expanded_by_shot[shot_id] if shot_id in expand_shot_ids else initial_by_shot[shot_id]
        )
        evaluated_shots.append(shot_copy)

    # CLIP is intentionally the second-stage filter: only shots where the
    # inexpensive first-pass person detector found a candidate are scored.
    # It classifies broad scene context, never pitcher identity or pitch action.
    clip_scene_frame_scores = []
    if clip_filter_enabled:
        candidate_shots = [
            shot for shot in evaluated_shots
            if any(sample_detections.get(index, ())
                   for index in shot["_evaluated_frame_indices"])
        ]
        scene_probe_indices = sorted({
            index
            for shot in candidate_shots
            for index in expanded_by_shot[int(shot["shot_id"])]
        })
        if scene_probe_indices:
            scored = scene_classifier.score_rgb_batch(
                [probes[index] for index in scene_probe_indices]
            )
            if len(scored) != len(scene_probe_indices):
                raise RuntimeError(
                    f"CLIP scene scorer returned {len(scored)} results for "
                    f"{len(scene_probe_indices)} frames."
                )
            clip_scene_frame_scores = [
                {"frame_index": index, **dict(score)}
                for index, score in zip(scene_probe_indices, scored)
            ]
            candidate_shots = classify_shot_scenes(
                candidate_shots,
                clip_scene_frame_scores,
                min_margin=CLIP_SCENE_MARGIN,
                min_consensus=CLIP_SCENE_CONSENSUS,
                min_classified_fraction=CLIP_SCENE_MIN_CLASSIFIED_FRACTION,
            )
        classified_by_id = {int(shot["shot_id"]): shot for shot in candidate_shots}
        for shot in evaluated_shots:
            shot_id = int(shot["shot_id"])
            classified = classified_by_id.get(shot_id)
            if classified is None:
                shot.update({
                    "clip_scene_class": "not_scored_no_person_candidate",
                    "clip_scene_reason": "first_pass_detector_found_no_person_candidate",
                    "clip_scene_sample_count": 0,
                    "clip_scene_known_fraction": 0.0,
                    "clip_scene_consensus": 0.0,
                    "clip_scene_studio_count": 0,
                    "clip_scene_field_count": 0,
                    "clip_scene_mean_margin": None,
                    "clip_scene_sample_frames": [],
                })
            else:
                shot.update(classified)
                for index in range(int(shot["start_frame"]), int(shot["end_frame"]) + 1):
                    records[index]["clip_scene_class"] = shot["clip_scene_class"]
        if PIPELINE_PROFILER is not None:
            PIPELINE_PROFILER.add_count("clip_scene_scored_probe_frames", len(scene_probe_indices))

    evaluated = evaluate_shot_candidates(evaluated_shots, sample_detections)
    for shot in evaluated:
        if shot.get("clip_scene_class") == "studio":
            shot["candidate"] = False
            shot["candidate_reason"] = "clip_confident_studio_scene"
            shot["candidate_review_required"] = False
            shot["dense_fallback_required"] = False
        elif shot.get("clip_scene_class") == "review":
            shot["candidate_review_required"] = True
            shot["dense_fallback_required"] = True
    shot_evidence = {
        "shots": evaluated,
        "clip_scene_filter_enabled": clip_filter_enabled,
        "clip_scene_filter_version": CLIP_SCENE_FILTER_VERSION if clip_filter_enabled else "disabled",
        "clip_scene_checkpoint": str(CLIP_SCENE_CHECKPOINT) if clip_filter_enabled else "",
        "scene_cut_threshold": float(cut_threshold),
        "clip_scene_frame_scores": clip_scene_frame_scores,
    }
    manual_segment = VIDEO_SEGMENT_OVERRIDE.get(str(row["video_id"]))
    manual_person_frame = (
        person_override_anchor_index(str(row["video_id"]), len(records))
        if str(row["video_id"]) in PITCHER_PERSON_INDEX_OVERRIDE else None
    )
    for shot in shot_evidence["shots"]:
        overlaps_manual_segment = bool(
            manual_segment is not None
            and int(shot["start_frame"]) <= int(manual_segment[1])
            and int(shot["end_frame"]) >= int(manual_segment[0])
        )
        contains_manual_person_anchor = (
            manual_person_frame is not None
            and int(shot["start_frame"]) <= manual_person_frame <= int(shot["end_frame"])
        )
        if overlaps_manual_segment or contains_manual_person_anchor:
            shot["candidate"] = True
            shot["candidate_reason"] = "reviewed_manual_segment_or_person_override"
            shot["candidate_review_required"] = False
            shot["dense_fallback_required"] = True
    candidate_shot_ids = {int(shot["shot_id"]) for shot in shot_evidence["shots"] if shot["candidate"]}
    for shot in shot_evidence["shots"]:
        shot["dense_detector_fallback"] = bool(shot["candidate"] and shot["dense_fallback_required"])
    if not candidate_shot_ids:
        shot_evidence.update({
            "candidate_shot_count": 0,
            "detector_coverage_mask": np.zeros(len(records), dtype=bool),
            "sampled_frame_mask": np.isin(np.arange(len(records)), initial_indices + extra_indices),
        })
        return records, shot_evidence

    intervals = [shot for shot in shot_evidence["shots"] if int(shot["shot_id"]) in candidate_shot_ids]
    for shot in intervals:
        for index in range(int(shot["start_frame"]), int(shot["end_frame"]) + 1):
            records[index]["shot_id"] = int(shot["shot_id"])
    coverage = np.zeros(len(records), dtype=bool)
    for shot in intervals:
        coverage[int(shot["start_frame"]):int(shot["end_frame"]) + 1] = True
    dense_reader = SourceVideoReader(video_path)
    dense_frames, dense_indices = [], []
    dense_decoded_count = 0

    def flush_dense_batch():
        if not dense_frames:
            return
        detections_batch = detect_people_batch(dense_frames)
        if len(detections_batch) != len(dense_frames):
            raise RuntimeError(
                f"RT-DETR dense batch returned {len(detections_batch)} results for {len(dense_frames)} frames."
            )
        for frame_index, detections in zip(dense_indices, detections_batch):
            record = records[frame_index]
            record["detections"] = detections
            record["mound_candidate_count"] = sum(
                foot_point_in_mound_roi(item, width, height) for item in detections
            )
            record["detector_coverage"] = True
        dense_frames.clear()
        dense_indices.clear()

    try:
        dense_reader.__enter__()
        for packet in dense_reader.iter_frames():
            frame_index = int(packet["frame_index"])
            if frame_index >= len(records) or int(packet["pts"]) != int(records[frame_index]["pts"]):
                raise RuntimeError(f"Dense shot-first decode diverged from source PTS at frame {frame_index}.")
            if frame_index != dense_decoded_count:
                raise RuntimeError(
                    f"Dense shot-first decode yielded frame {frame_index} after {dense_decoded_count} frames."
                )
            dense_decoded_count += 1
            if not coverage[frame_index]:
                continue
            dense_frames.append(cv2.cvtColor(packet["frame_bgr"], cv2.COLOR_BGR2RGB))
            dense_indices.append(frame_index)
            if len(dense_frames) >= DETECTOR_BATCH_SIZE:
                flush_dense_batch()
        flush_dense_batch()
    finally:
        dense_reader.close()
    if dense_decoded_count != len(records):
        raise RuntimeError(
            f"Dense shot-first decode ended after {dense_decoded_count} frames; "
            f"the first pass decoded {len(records)} frames."
        )
    if PIPELINE_PROFILER is not None:
        PIPELINE_PROFILER.add_count("shot_first_dense_detection_frames", int(coverage.sum()))
        PIPELINE_PROFILER.add_count("detector_source_frames", int(coverage.sum()))
    sample_mask = np.isin(np.arange(len(records)), initial_indices + extra_indices)
    shot_evidence.update({
        "candidate_shot_count": len(candidate_shot_ids),
        "detector_coverage_mask": coverage,
        "sampled_frame_mask": sample_mask,
        "sampled_detection_frame_count": len(initial_indices) + len(extra_indices),
        "dense_detection_frame_count": int(coverage.sum()),
        "proposal_recall_priority": True,
    })
    _shot_first_assign_tracks(records, shot_evidence, width, height, str(row["video_id"]), row)
    return records, shot_evidence


class PreparedClipSource:
    """Own one decoder and its bounded first-pass frame producer."""

    def __init__(self, video_path):
        self.video_path = Path(video_path)
        self.reader = SourceVideoReader(self.video_path)
        self.packets = None
        try:
            self.reader.__enter__()
            self.packets = prefetch_batches(
                prepare_detection_packets(measure_source_decode(self.reader.iter_frames())),
                max_prefetch=DECODE_PREFETCH_FRAMES,
            )
            self.first = next(self.packets)
        except BaseException:
            self.close()
            raise
        self._consumed = False

    def iter_packets(self):
        if self._consumed:
            raise RuntimeError("Prepared clip source can only be consumed once.")
        self._consumed = True
        return chain((self.first,), self.packets)

    def close(self):
        if self.packets is not None:
            self.packets.close()
        self.reader.close()


def prepare_clip_source(video_path):
    return PreparedClipSource(video_path)


def process_one_clip(row, save_qc=False, video_path=None, prepared_source=None):
    """Extract one full detection trace and an exact-PTS selected pose segment."""
    global DETECTOR_PREPROCESSING_BATCHES_IN_CLIP
    DETECTOR_PREPROCESSING_BATCHES_IN_CLIP = 0
    video_id = str(row["video_id"])
    output_path = KEYPOINT_DIR / f"{video_id}.npz"
    if FRAME_STEP != 1:
        raise ValueError("FRAME_STEP must remain 1 to preserve every source frame.")
    if video_path is None:
        video_path = download_video(row)
    video_path = Path(video_path)
    download_info = VIDEO_DOWNLOAD_INFO.get(video_id, {})
    if not download_info:
        try:
            download_info = json.loads(video_path.with_suffix(".json").read_text(encoding="utf-8"))
        except Exception:
            download_info = {}
    provenance = source_file_provenance(
        video_path, resolved_url=download_info.get("resolved_video_url", "")
    )
    provenance["original_video_link"] = str(row.get("video_link", ""))
    reader = pose_reader = None
    packet_prefetch = pose_packets = None
    qc_errors = []
    detection_records = []
    segment = None
    qc_frames, saved_qc = {}, set()
    detection_qc_saved = False
    images_requested = bool(save_qc)

    def save_clip_qc():
        nonlocal detection_qc_saved
        if not images_requested:
            return
        if detection_records and not detection_qc_saved:
            def detection_qc():
                nonlocal detection_qc_saved
                with PIPELINE_PROFILER.stage("qc_detection", items=1):
                    save_detection_timeline(video_id, detection_records, segment, fps)
                    save_detection_contact_sheet(video_id, video_path, detection_records, segment, width, height)
                detection_qc_saved = True
            attempt_optional_qc(detection_qc, qc_errors, "detection QC")
        for frame_index, frame_data in qc_frames.items():
            if frame_index in saved_qc:
                continue
            def pose_qc_frame():
                with PIPELINE_PROFILER.stage("qc_pose_frame", items=1):
                    if save_pose_qc_frame(video_id, frame_index, *frame_data):
                        saved_qc.add(frame_index)
            attempt_optional_qc(pose_qc_frame, qc_errors, f"frame {frame_index} QC")

    try:
        if prepared_source is None:
            reader = SourceVideoReader(video_path)
            reader.__enter__()
        else:
            if Path(prepared_source.video_path) != video_path:
                raise ValueError("Prepared video does not match the requested source path.")
            reader = prepared_source.reader
        reader_metadata = dict(reader.metadata)
        reported_fps = reader_metadata.get("fps")
        fps_value = float(reported_fps) if reported_fps is not None else np.nan
        fps = fps_value if np.isfinite(fps_value) and fps_value > 0 else np.nan
        fps_status = "reported" if np.isfinite(fps) and fps > 0 else "unavailable"
        declared_frame_count = int(reader_metadata.get("declared_frame_count", 0) or 0)
        width = int(reader_metadata.get("width", 0) or 0)
        height = int(reader_metadata.get("height", 0) or 0)
        if width <= 0 or height <= 0:
            raise RuntimeError("SourceVideoReader did not report a valid frame resolution.")

        fingerprint_config = extraction_config_for_video(row)
        expected_fingerprint = extraction_fingerprint(fingerprint_config)
        shot_probe_cache = {}
        previous_probe_frame = None
        shot_probe_interval = max(1, int(round(
            (fps if np.isfinite(fps) else 30.0) / SHOT_FIRST_PROBE_RATE_HZ
        )))
        previous_histogram = None
        use_prepared_packets = prepared_source is not None or EXTRACTION_MODE in {"optimized", "shot_first"}
        if prepared_source is None and use_prepared_packets:
            packet_prefetch = prefetch_batches(
                prepare_detection_packets(measure_source_decode(reader.iter_frames())),
                max_prefetch=DECODE_PREFETCH_FRAMES,
            )
            packet_iter = iter(packet_prefetch)
        elif prepared_source is not None:
            packet_prefetch = prepared_source.packets
            packet_iter = prepared_source.iter_packets()
        else:
            # Reproducible baseline: keep the older consumer-side RGB/histogram
            # work and disable next-video CPU preparation.
            packet_prefetch = prefetch_batches(
                measure_source_decode(reader.iter_frames()), max_prefetch=DECODE_PREFETCH_FRAMES
            )
            packet_iter = iter(packet_prefetch)
        progress = tqdm(
            total=declared_frame_count or None,
            desc=f"Detect {video_id}",
            leave=False,
            disable=PLAIN_LOG_OUTPUT,
        )
        try:
            while True:
                if PIPELINE_PROFILER is None:
                    packet_batch = list(islice(packet_iter, DETECTOR_BATCH_SIZE))
                else:
                    with PIPELINE_PROFILER.stage("detector_packet_queue_wait", items=1, cuda=False):
                        packet_batch = list(islice(packet_iter, DETECTOR_BATCH_SIZE))
                if not packet_batch:
                    break
                if EXTRACTION_MODE == "shot_first":
                    if PIPELINE_PROFILER is not None:
                        PIPELINE_PROFILER.add_count("shot_first_cpu_segment_frames", len(packet_batch))
                    detection_batch = [(packet, None, []) for packet in packet_batch]
                else:
                    if PIPELINE_PROFILER is not None:
                        PIPELINE_PROFILER.add_count("detector_source_frames", len(packet_batch))
                    frames_rgb = [
                        packet["frame_rgb"] if "frame_rgb" in packet
                        else cv2.cvtColor(packet["frame_bgr"], cv2.COLOR_BGR2RGB)
                        for packet in packet_batch
                    ]
                    detections_batch = detect_people_batch(frames_rgb)
                    detection_batch = list(zip(packet_batch, frames_rgb, detections_batch))
                for packet, frame_rgb, detections in detection_batch:
                    frame_index = int(packet["frame_index"])
                    if frame_index != len(detection_records):
                        raise RuntimeError(
                            f"SourceVideoReader yielded non-contiguous frame index {frame_index}; "
                            f"expected {len(detection_records)}."
                        )
                    current_histogram = packet.get("histogram")
                    if current_histogram is None:
                        if frame_rgb is None:
                            frame_rgb = packet.get("frame_rgb")
                        if frame_rgb is None:
                            frame_rgb = cv2.cvtColor(packet["frame_bgr"], cv2.COLOR_BGR2RGB)
                        current_histogram = make_frame_histogram(frame_rgb)
                    cut_score = scene_change_score(previous_histogram, current_histogram)
                    is_scene_cut = bool(
                        np.isfinite(cut_score)
                        and cut_score >= SCENE_CUT_HISTOGRAM_THRESHOLD
                    )
                    if EXTRACTION_MODE == "shot_first":
                        if frame_rgb is None:
                            frame_rgb = packet.get("frame_rgb")
                        if frame_rgb is None:
                            frame_rgb = cv2.cvtColor(packet["frame_bgr"], cv2.COLOR_BGR2RGB)
                        if is_scene_cut and previous_probe_frame is not None:
                            previous_index, previous_rgb = previous_probe_frame
                            shot_probe_cache[previous_index] = _resize_shot_probe(previous_rgb)
                        if frame_index == 0 or frame_index % shot_probe_interval == 0 or is_scene_cut:
                            shot_probe_cache[frame_index] = _resize_shot_probe(frame_rgb)
                        previous_probe_frame = (frame_index, frame_rgb)
                    candidate = pitcher_anchor(detections, width, height) if EXTRACTION_MODE != "shot_first" else None
                    mound_count = (
                        sum(foot_point_in_mound_roi(item, width, height) for item in detections)
                        if EXTRACTION_MODE != "shot_first" else -1
                    )
                    detection_records.append({
                        "frame_index": frame_index,
                        "detections": detections,
                        "candidate": candidate,
                        "candidate_valid": candidate_is_valid(candidate),
                        "mound_candidate_count": int(mound_count),
                        "scene_cut_score": cut_score,
                        "scene_cut": is_scene_cut,
                        "pts": packet.get("pts"),
                        "timestamp_sec": float(packet["timestamp_sec"]),
                        "time_base_num": int(packet["time_base_num"]),
                        "time_base_den": int(packet["time_base_den"]),
                        "detector_coverage": EXTRACTION_MODE != "shot_first",
                        "shot_id": -1,
                        "tracking_id_switch_risk": "unknown",
                    })
                    previous_histogram = current_histogram
                progress.update(len(packet_batch))
        finally:
            progress.close()
            close_prefetch = getattr(packet_prefetch, "close", None)
            if callable(close_prefetch):
                close_prefetch()
            close_reader = getattr(reader, "close", None)
            if callable(close_reader):
                close_reader()

        actual_frame_count = len(detection_records)
        if actual_frame_count == 0:
            raise RuntimeError("SourceVideoReader decoded no frames.")
        if any(not np.isfinite(record["timestamp_sec"]) for record in detection_records):
            raise RuntimeError("Source video is missing genuine PTS timestamps for decoded frames.")
        pts_values = [record["pts"] for record in detection_records]
        if any(value is None for value in pts_values):
            raise RuntimeError("Source video is missing an integer PTS for one or more decoded frames.")
        shot_first_evidence = None
        if EXTRACTION_MODE == "shot_first":
            if previous_probe_frame is not None:
                last_index, last_rgb = previous_probe_frame
                shot_probe_cache[last_index] = _resize_shot_probe(last_rgb)
            if PIPELINE_PROFILER is None:
                detection_records, shot_first_evidence = run_shot_first_detection(
                    video_path, detection_records, width, height, row, probe_cache=shot_probe_cache
                )
            else:
                with PIPELINE_PROFILER.stage("shot_first_proposal_and_dense_detection", items=actual_frame_count, cuda=False):
                    detection_records, shot_first_evidence = run_shot_first_detection(
                        video_path, detection_records, width, height, row, probe_cache=shot_probe_cache
                    )
        # A CUDA preprocessing runtime fallback changes the actual input path.
        # Recompute only after detector processing has resolved that path so the
        # trace and raw artifact fingerprint describe the backend actually used.
        expected_fingerprint = extraction_fingerprint(extraction_config_for_video(row))
        person_override = PITCHER_PERSON_INDEX_OVERRIDE.get(video_id)
        if person_override is not None and EXTRACTION_MODE != "shot_first":
            # When both overrides are supplied, anchor the reviewed person
            # inside the reviewed visible interval so that pair is honored.
            anchor_index = person_override_anchor_index(video_id, actual_frame_count)
            middle_detections = detection_records[anchor_index]["detections"]
            detection_records[anchor_index]["candidate"] = pitcher_anchor(
                middle_detections, width, height, override_index=person_override
            )
            detection_records[anchor_index]["candidate_valid"] = candidate_is_valid(
                detection_records[anchor_index]["candidate"]
            )
            propagate_person_override(
                detection_records, anchor_index, width, height, fps
            )

        pitcher_selector_v2_decisions = None
        if (
            PITCHER_SELECTOR_VERSION == "v2"
            and EXTRACTION_MODE != "shot_first"
            and person_override is None
        ):
            apply_selector_to_detection_records = _load_pitcher_selector_v2()
            pitcher_selector_v2_decisions = apply_selector_to_detection_records(
                detection_records, width, height
            )

        decode_mismatch = bool(
            declared_frame_count > 0 and actual_frame_count != declared_frame_count
        )
        if decode_mismatch:
            print(
                f"Review decode-count mismatch {video_id}: declared={declared_frame_count}, "
                f"decoded-to-EOF={actual_frame_count}."
            )
        try:
            if PIPELINE_PROFILER is None:
                segment, selection_method, selection_review, competitor_score = choose_pitcher_segment(
                    video_id, detection_records, fps, actual_frame_count, width, height
                )
            else:
                with PIPELINE_PROFILER.stage(
                    "pitching_shot_selection", items=actual_frame_count, cuda=False
                ):
                    segment, selection_method, selection_review, competitor_score = choose_pitcher_segment(
                        video_id, detection_records, fps, actual_frame_count, width, height
                    )
            # Keep actual ambiguity separate from v2's blanket identity review.
            selection_image_review = bool(selection_review)
            if pitcher_selector_v2_decisions is not None:
                selection_method = f"pitcher_selector_v2_provisional_{selection_method}"
                # The detector-only pass chooses a crop for Pose inference but cannot
                # establish person identity or compare alternate-candidate Pose.
                selection_review = True
        except SegmentReviewError:
            detection_file = save_detection_trace(
                video_id, detection_records, width, height, fps, row,
                selection_method="no_eligible_segment", review_required=True,
                expected_fingerprint=expected_fingerprint,
                provenance=provenance, reader_metadata=reader_metadata,
                shot_first_evidence=shot_first_evidence,
            )
            raise

        start_frame = int(segment["start_frame"])
        end_frame = int(segment["end_frame"])
        selected_shot_id = int(detection_records[start_frame].get("shot_id", -1))
        if shot_first_evidence is not None:
            shot_first_evidence["selected_shot_id"] = selected_shot_id
            shot_first_evidence["selected_camera_view"] = next((
                {
                    "camera_view": shot.get("camera_view", "unknown"),
                    "source": shot.get("camera_view_source", "unknown"),
                    "confidence": shot.get("camera_view_confidence", 0.0),
                    "reason": shot.get("camera_view_reason", "unknown"),
                }
                for shot in shot_first_evidence.get("shots", [])
                if int(shot.get("shot_id", -2)) == selected_shot_id
            ), shot_first_evidence.get("selected_camera_view", {}))
        side_view_labels = {"side_first_base", "side_third_base"}
        if EXTRACTION_MODE == "shot_first":
            side_view_labels |= {"side", "first_base_side", "third_base_side"}
        unresolved_side_view = (
            str(row.get("camera_view", "unknown")) in side_view_labels
            and not (video_id in VIDEO_SEGMENT_OVERRIDE and video_id in PITCHER_PERSON_INDEX_OVERRIDE)
        )
        shot_proposal_review = bool(
            shot_first_evidence is not None and (
                shot_first_evidence.get("pitcher_identity_review_required")
                or any(shot.get("candidate_review_required") for shot in shot_first_evidence.get("shots", []) if shot.get("candidate"))
            )
        )
        review_required = bool(selection_review or decode_mismatch or unresolved_side_view or shot_proposal_review)
        detection_file = save_detection_trace(
            video_id, detection_records, width, height, fps, row, segment,
            selection_method=selection_method, review_required=review_required,
            competitor_score=competitor_score, expected_fingerprint=expected_fingerprint,
            provenance=provenance, reader_metadata=reader_metadata,
            shot_first_evidence=shot_first_evidence,
        )
        save_qc = bool(save_qc or selection_image_review or decode_mismatch or unresolved_side_view
                       or shot_proposal_review or person_override is not None
                       or video_id in VIDEO_SEGMENT_OVERRIDE)
        if save_qc:
            save_clip_qc()
        elif images_requested and SAVE_SEGMENT_DETECTION_PREVIEWS:
            attempt_optional_qc(
                lambda: save_detection_contact_sheet(video_id, video_path, detection_records, segment, width, height),
                qc_errors, "detection contact sheet",
            )

        expected_pts = [int(record["pts"]) for record in detection_records]
        frame_indices, timestamps, pose_pts = [], [], []
        all_points, all_scores, all_boxes = [], [], []
        detector_confidences, detector_missed, scene_cut_scores = [], [], []
        pending_pose = []

        def flush_pose_batch():
            if not pending_pose:
                return
            valid_items = [item for item in pending_pose if item["valid_detection"]]
            if PIPELINE_PROFILER is not None:
                PIPELINE_PROFILER.add_count("pose_source_frames", len(pending_pose))
                PIPELINE_PROFILER.add_count("pose_inference_frames", len(valid_items))
            pose_results = run_vitpose_batch([
                (item["frame_rgb"], item["box_xywh"]) for item in valid_items
            ]) if valid_items else []
            pose_iter = iter(pose_results)
            for item in pending_pose:
                frame_index = item["frame_index"]
                if item["valid_detection"]:
                    result = next(pose_iter)
                    if result is None:
                        points = np.full((17, 2), np.nan, dtype=np.float32)
                        scores = np.full(17, np.nan, dtype=np.float32)
                    else:
                        points, scores = result
                        points = np.asarray(points, dtype=np.float32)
                        scores = np.asarray(scores, dtype=np.float32)
                    box = item["box"]
                else:
                    box = np.full(4, np.nan, dtype=np.float32)
                    points = np.full((17, 2), np.nan, dtype=np.float32)
                    scores = np.full(17, np.nan, dtype=np.float32)
                candidate = item["candidate"]
                frame_indices.append(frame_index)
                timestamps.append(item["timestamp_sec"])
                pose_pts.append(item["pts"])
                all_points.append(points)
                all_scores.append(scores)
                all_boxes.append(box)
                detector_confidences.append(
                    float(candidate["confidence"]) if item["valid_detection"] else np.nan
                )
                detector_missed.append(not item["valid_detection"])
                scene_cut_scores.append(item["scene_cut_score"])
                if frame_index in qc_targets:
                    qc_frames[frame_index] = (
                        item["frame_bgr"], points, scores, box if item["valid_detection"] else None,
                    )
            pending_pose.clear()

        segment_span = end_frame - start_frame + 1
        qc_source_targets = {
            start_frame + int(round((segment_span - 1) * p))
            for p in (0.20, 0.50, 0.80)
        }
        # Three bounded snapshots also cover anomalies discovered after Pose QC.
        qc_targets = qc_source_targets if images_requested else set()
        force_sequential = False
        source_seek_retry = False
        for attempt in range(2):
            pose_reader = SourceVideoReader(video_path)
            pose_reader.__enter__()
            pose_packets = prefetch_batches(
                pose_reader.iter_segment(
                    start_frame, end_frame, expected_pts,
                    force_sequential=force_sequential,
                ),
                max_prefetch=2,
            )
            pose_progress = tqdm(
                total=segment_span,
                desc=f"Pose {video_id} [{start_frame}:{end_frame}]", leave=False,
                disable=PLAIN_LOG_OUTPUT,
            )
            pending_pose.clear()
            expected_frame_index = start_frame
            try:
                for packet in pose_packets:
                    frame_index = int(packet["frame_index"])
                    if frame_index != expected_frame_index:
                        raise RuntimeError(
                            f"Pose pass returned frame {frame_index}; expected {expected_frame_index}."
                        )
                    record = detection_records[frame_index]
                    expected_pts_value = int(record["pts"])
                    if int(packet["pts"]) != expected_pts_value:
                        raise RuntimeError(
                            f"Pose pass PTS mismatch at frame {frame_index}: "
                            f"{packet['pts']} != {expected_pts_value}."
                        )
                    candidate = record["candidate"]
                    valid_detection = bool(record["candidate_valid"])
                    frame_bgr = packet["frame_bgr"]
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB) if valid_detection else None
                    box = np.asarray(candidate["box"], dtype=np.float32) if valid_detection else None
                    pending_pose.append({
                        "frame_index": frame_index,
                        "frame_bgr": frame_bgr,
                        "frame_rgb": frame_rgb,
                        "timestamp_sec": float(packet["timestamp_sec"]),
                        "pts": expected_pts_value,
                        "candidate": candidate,
                        "valid_detection": valid_detection,
                        "box": box,
                        "box_xywh": box_xyxy_to_xywh(box, width, height) if valid_detection else None,
                        "scene_cut_score": record["scene_cut_score"],
                    })
                    expected_frame_index += 1
                    if len(pending_pose) >= POSE_BATCH_SIZE:
                        flush_pose_batch()
                    pose_progress.update(1)
                flush_pose_batch()
                if expected_frame_index != end_frame + 1 or len(frame_indices) != segment_span:
                    raise RuntimeError(
                        f"SourceVideoReader segment pass was incomplete: decoded {len(frame_indices)}/{segment_span}."
                    )
                break
            except PartialSegmentDecodeError:
                if attempt != 0:
                    raise
                # A seek can diverge after earlier batches were already inferred.
                # Drop every partial output, then prove the same selected PTS on a
                # fresh reader by decoding the complete source sequentially.
                source_seek_retry = True
                force_sequential = True
                frame_indices.clear(); timestamps.clear(); pose_pts.clear()
                all_points.clear(); all_scores.clear(); all_boxes.clear()
                detector_confidences.clear(); detector_missed.clear(); scene_cut_scores.clear()
                pending_pose.clear(); saved_qc.clear(); qc_frames.clear()
                continue
            finally:
                pose_progress.close()
                close_prefetch = getattr(pose_packets, "close", None)
                if callable(close_prefetch):
                    close_prefetch()
                close_reader = getattr(pose_reader, "close", None)
                if callable(close_reader):
                    close_reader()
        if source_seek_retry:
            review_required = True
            qc_errors.append("source seek diverged; sequential PTS-verified retry succeeded")
            with np.load(detection_file, allow_pickle=False) as archive:
                trace_payload = {key: archive[key].copy() for key in archive.files}
            trace_payload["segment_review_required"] = np.asarray(True, dtype=bool)
            trace_payload["source_seek_retry"] = np.asarray(True, dtype=bool)
            atomic_save_npz(detection_file, **trace_payload)

        if not frame_indices:
            raise RuntimeError("Selected pitcher-visible segment contained no pose frames.")
        points_array = np.stack(all_points).astype(np.float32, copy=False)
        scores_array = np.stack(all_scores).astype(np.float32, copy=False)
        boxes_array = np.stack(all_boxes).astype(np.float32, copy=False)
        detector_conf_array = np.asarray(detector_confidences, dtype=np.float32)
        detector_missed_array = np.asarray(detector_missed, dtype=bool)
        scene_cut_array = np.asarray(scene_cut_scores, dtype=np.float32)
        pose_quality = assess_pose_quality(points_array, scores_array)
        pose_valid_mask = pose_quality["pose_valid_mask"]
        pose_valid_ratio = pose_quality["pose_valid_ratio"]
        pose_confident_frame_ratio = pose_quality["pose_confident_frame_ratio"]
        pose_confident_joint_ratio = pose_quality["pose_confident_joint_ratio"]
        wrist_scores = scores_array[:, 10]
        throwing_arm_confident_ratio = pose_quality["throwing_arm_confident_ratio"]
        pose_quality_status = pose_quality["pose_quality_status"]
        review_reasons = []
        if selection_review:
            review_reasons.append("ambiguous_or_manual_segment_selection")
        if pitcher_selector_v2_decisions is not None:
            review_reasons.append("pitcher_selector_v2_requires_pose_and_identity_review")
        if shot_proposal_review:
            review_reasons.append("shot_first_pitcher_or_candidate_review")
        if decode_mismatch:
            review_reasons.append("declared_decoded_frame_count_mismatch")
        if unresolved_side_view:
            review_reasons.append("side_view_requires_manual_segment_and_person_review")
        if source_seek_retry:
            review_reasons.append("source_seek_retry")
        if pose_quality_status != "valid":
            review_reasons.append(f"pose_quality:{pose_quality_status}")
        pose_qc_fields = pose_qc_manifest_fields(
            points_array,
            scores_array,
            row,
            scene_cut_flags=[bool(detection_records[index]["scene_cut"]) for index in frame_indices],
            image_width=width,
            image_height=height,
            tracking_id_switch_risk=(shot_first_evidence.get("tracking_id_switch_risk", "unknown")
                                     if shot_first_evidence is not None else "unknown"),
            camera_view_override=(shot_first_evidence.get("selected_camera_view", {}).get("camera_view")
                                  if shot_first_evidence is not None else None),
            timestamps_sec=np.asarray(timestamps, dtype=np.float64),
        )
        if pose_qc_fields["qc_decision"] != "pass":
            review_reasons.extend(
                f"pose_qc:{reason}" for reason in pose_qc_fields["qc_reasons"].split(" | ") if reason
            )
        if save_qc or source_seek_retry or pose_qc_images_required(pose_quality_status, pose_qc_fields):
            save_clip_qc()
        review_required = bool(review_reasons)
        with np.load(detection_file, allow_pickle=False) as archive:
            trace_payload = {key: archive[key].copy() for key in archive.files}
        trace_payload["selection_review_required"] = np.asarray(
            bool(selection_review or unresolved_side_view), dtype=bool
        )
        trace_payload["pose_quality_review_required"] = np.asarray(
            pose_quality_status != "valid", dtype=bool
        )
        trace_payload["decode_mismatch_review_required"] = np.asarray(
            decode_mismatch, dtype=bool
        )
        trace_payload["segment_review_required"] = np.asarray(review_required, dtype=bool)
        trace_payload["review_reasons"] = np.asarray(review_reasons, dtype=np.str_)
        atomic_save_npz(detection_file, **trace_payload)
        inside_segment_valid_ratio = 1.0 - float(segment["valid_ratio"])
        scene_cut_count = int(sum(record["scene_cut"] for record in detection_records[start_frame:end_frame + 1]))
        timestamp_sec_array = np.asarray(timestamps, dtype=np.float64)
        pts_array = np.asarray(pose_pts, dtype=np.int64)
        time_base_num = int(reader_metadata.get("time_base_num", detection_records[0]["time_base_num"]))
        time_base_den = int(reader_metadata.get("time_base_den", detection_records[0]["time_base_den"]))
        raw_fields = {
            "schema_version": np.asarray("raw_pose_v2"),
            "frame_indices": np.asarray(frame_indices, dtype=np.int32),
            "timestamps_sec": timestamp_sec_array,
            "pts": pts_array,
            "time_base_num": np.asarray(time_base_num, dtype=np.int64),
            "time_base_den": np.asarray(time_base_den, dtype=np.int64),
            "keypoints_xy": points_array,
            "keypoint_scores": scores_array,
            "pose_valid_mask": pose_valid_mask,
            "pose_valid_ratio": np.asarray(pose_valid_ratio, dtype=np.float32),
            "pose_confident_frame_ratio": np.asarray(pose_confident_frame_ratio, dtype=np.float32),
            "pose_confident_joint_ratio": np.asarray(pose_confident_joint_ratio, dtype=np.float32),
            "throwing_arm_confident_ratio": np.asarray(throwing_arm_confident_ratio, dtype=np.float32),
            "keypoint_confidence_threshold": np.asarray(KEYPOINT_CONFIDENCE_THRESHOLD, dtype=np.float32),
            "minimum_pose_valid_ratio": np.asarray(MIN_POSE_VALID_RATIO, dtype=np.float32),
            "minimum_confident_pose_frame_ratio": np.asarray(MIN_CONFIDENT_POSE_FRAME_RATIO, dtype=np.float32),
            "minimum_throwing_arm_confident_ratio": np.asarray(MIN_THROWING_ARM_CONFIDENT_RATIO, dtype=np.float32),
            "pose_quality_status": np.asarray(pose_quality_status),
            "pitcher_boxes_xyxy": boxes_array,
            "detector_confidence": detector_conf_array,
            "detector_missed": detector_missed_array,
            "scene_cut_score": scene_cut_array,
            "segment_start_frame": np.asarray(start_frame, dtype=np.int32),
            "segment_end_frame": np.asarray(end_frame, dtype=np.int32),
            "segment_valid_ratio": np.asarray(segment["valid_ratio"], dtype=np.float32),
            "segment_quality_score": np.asarray(segment["quality_score"], dtype=np.float32),
            "segment_duration_seconds": np.asarray(segment["duration_seconds"], dtype=np.float64),
            "segment_duration_source": np.asarray(segment.get("duration_source", "unknown")),
            "competitor_segment_quality_score": np.asarray(competitor_score, dtype=np.float32),
            "pitcher_detection_success_rate": np.asarray(segment["valid_ratio"], dtype=np.float32),
            "scene_cut_count": np.asarray(scene_cut_count, dtype=np.int32),
            "segment_selection_method": np.asarray(selection_method),
            "extraction_mode": np.asarray(EXTRACTION_MODE),
            **({
                "pitcher_selector_version": np.asarray(PITCHER_SELECTOR_VERSION),
                "pitcher_selector_v2_decisions_json": np.asarray(json.dumps(
                    pitcher_selector_v2_decisions, ensure_ascii=False, sort_keys=True
                )),
            } if pitcher_selector_v2_decisions is not None else {}),
            "shot_first_version": np.asarray(SHOT_FIRST_VERSION if EXTRACTION_MODE == "shot_first" else "not_applicable"),
            "shot_first_candidate_shot_count": np.asarray(
                int(shot_first_evidence.get("candidate_shot_count", 0)) if shot_first_evidence is not None else 0,
                dtype=np.int32,
            ),
            "shot_first_selected_shot_id": np.asarray(selected_shot_id, dtype=np.int32),
            "shot_first_selected_camera_view": np.asarray(
                shot_first_evidence.get("selected_camera_view", {}).get("camera_view", "unknown")
                if shot_first_evidence is not None else "unknown"
            ),
            "shot_first_camera_view_source": np.asarray(
                shot_first_evidence.get("selected_camera_view", {}).get("source", "unknown")
                if shot_first_evidence is not None else "unknown"
            ),
            "shot_first_camera_view_confidence": np.asarray(
                float(shot_first_evidence.get("selected_camera_view", {}).get("confidence", 0.0))
                if shot_first_evidence is not None else 0.0,
                dtype=np.float32,
            ),
            "shot_first_camera_view_reason": np.asarray(
                shot_first_evidence.get("selected_camera_view", {}).get("reason", "not_applicable")
                if shot_first_evidence is not None else "not_applicable"
            ),
            "tracking_id_switch_risk": np.asarray(
                shot_first_evidence.get("tracking_id_switch_risk", "unknown")
                if shot_first_evidence is not None else "unknown"
            ),
            "tracking_switch_frames": np.asarray(
                shot_first_evidence.get("tracking_switch_frames", []) if shot_first_evidence is not None else [],
                dtype=np.int32,
            ),
            "segment_semantics": np.asarray(_segment_semantics(shot_first_evidence)),
            "clip_scene_filter_enabled": np.asarray(
                bool(shot_first_evidence and shot_first_evidence.get("clip_scene_filter_enabled")),
                dtype=bool,
            ),
            "clip_scene_filter_version": np.asarray(
                shot_first_evidence.get("clip_scene_filter_version", "disabled")
                if shot_first_evidence is not None else "disabled"
            ),
            "segment_review_required": np.asarray(review_required, dtype=bool),
            "review_reasons": np.asarray(review_reasons, dtype=np.str_),
            "source_seek_retry": np.asarray(source_seek_retry, dtype=bool),
            "decode_mismatch_review_required": np.asarray(decode_mismatch, dtype=bool),
            "detection_file": np.asarray(str(detection_file)),
            "detection_trace_scope": np.asarray(detection_trace_scope(detection_file)),
            "original_fps": np.asarray(fps, dtype=np.float64),
            "fps_status": np.asarray(fps_status),
            "timestamp_source": np.asarray("source packet PTS * exact stream time_base; original offset retained"),
            "timestamp_uncertainty_sec": np.asarray(np.nan, dtype=np.float64),
            "resolution": np.asarray([width, height], dtype=np.int32),
            "original_frame_count": np.asarray(actual_frame_count, dtype=np.int32),
            "declared_frame_count": np.asarray(declared_frame_count, dtype=np.int32),
            "extraction_complete": np.asarray(True, dtype=bool),
            "extraction_fingerprint": np.asarray(expected_fingerprint),
            "video_sha256": np.asarray(provenance["video_sha256"]),
            "video_bytes": np.asarray(provenance["video_bytes"], dtype=np.int64),
            "resolved_video_url": np.asarray(provenance["resolved_video_url"]),
            "decoder_backend": np.asarray(str(reader_metadata.get("decoder_backend", "unknown"))),
            "codec_name": np.asarray(str(reader_metadata.get("codec_name", "unknown"))),
            "decoder_metadata": np.asarray(json.dumps(plain_json_value(reader_metadata), sort_keys=True)),
            "detector_checkpoint": np.asarray(DETECTOR_CHECKPOINT),
            "detector_preprocessing_requested": np.asarray(DETECTOR_PREPROCESSING_REQUESTED),
            "detector_preprocessing_mode": np.asarray(DETECTOR_PREPROCESSING_FINGERPRINT_BACKEND),
            "detector_preprocessing_backend": np.asarray(DETECTOR_PREPROCESSING_BACKEND),
            "detector_preprocessing_fallback_reason": np.asarray(DETECTOR_PREPROCESSING_FALLBACK_REASON),
            "detector_model_revision": np.asarray(MODEL_REVISIONS.get("detector_model", MODEL_REVISIONS.get("detector", "unresolved"))),
            "detector_processor_revision": np.asarray(MODEL_REVISIONS.get("detector_processor", MODEL_REVISIONS.get("detector", "unresolved"))),
            "pose_checkpoint": np.asarray(VITPOSE_CHECKPOINT),
            "pose_model_revision": np.asarray(MODEL_REVISIONS.get("pose_model", MODEL_REVISIONS.get("pose", "unresolved"))),
            "pose_processor_revision": np.asarray(MODEL_REVISIONS.get("pose_processor", MODEL_REVISIONS.get("pose", "unresolved"))),
            "pose_preprocessing_version": np.asarray(VITPOSE_PREPROCESSING_VERSION),
            "precision": np.asarray("fp16_forward_fp32_pose_postprocess" if USE_CUDA_FP16 else "fp32"),
            "backend": np.asarray(str(DEVICE)),
            "camera_view": np.asarray(str(row.get("camera_view", "unknown"))),
            "camera_view_source": np.asarray(str(row.get("camera_view_source", "unknown"))),
            "camera_view_label_source": np.asarray(str(row.get("camera_view_source", "unknown"))),
            "inference_version": np.asarray(INFERENCE_VERSION),
            "run_id": np.asarray(RUN_ID),
            "video_id": np.asarray(video_id),
            "play_id": np.asarray(str(row.get("play_id", video_id))),
            "pitch_type": np.asarray(str(row.get("pitch", ""))),
            "season": np.asarray(str(row.get("season", "unknown"))),
            "group_key": np.asarray(str(row.get("group_key", "unknown"))),
            "group_key_source": np.asarray(str(row.get("group_key_source", "unknown"))),
            "pitcher": np.asarray(str(row.get("pitcher", TARGET_PITCHER_LABEL))),
            "video_link": np.asarray(str(row.get("video_link", ""))),
            "qc_error": np.asarray(" | ".join(qc_errors)),
            "keypoint_names": np.asarray([
                "nose", "left_eye", "right_eye", "left_ear", "right_ear",
                "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                "left_wrist", "right_wrist", "left_hip", "right_hip",
                "left_knee", "right_knee", "left_ankle", "right_ankle",
            ]),
        }
        with np.load(detection_file, allow_pickle=False) as archive:
            trace_payload = {key: archive[key].copy() for key in archive.files}
        with PIPELINE_PROFILER.stage("raw_npz_validate_and_save", items=1):
            save_validated_raw_sequence(
                output_path, raw_fields, trace_payload, video_id, expected_fingerprint
            )
        return {
            "video_id": video_id,
            "play_id": str(row.get("play_id", video_id)),
            **manifest_pitch_identity_fields(row),
            "pitcher": str(row.get("pitcher", TARGET_PITCHER_LABEL)),
            "pitch": str(row.get("pitch", "")),
            "date": str(row.get("date", "")),
            "season": str(row.get("season", "unknown")),
            "group_key": str(row.get("group_key", "unknown")),
            "group_key_source": str(row.get("group_key_source", "unknown")),
            "video_link": str(row.get("video_link", "")),
            "resolved_video_url": provenance["resolved_video_url"],
            "video_sha256": provenance["video_sha256"],
            "video_bytes": provenance["video_bytes"],
            "camera_view": str(row.get("camera_view", "unknown")),
            "camera_view_source": str(row.get("camera_view_source", "unknown")),
            "extraction_mode": EXTRACTION_MODE,
            "shot_first_candidate_shot_count": int(shot_first_evidence.get("candidate_shot_count", 0)) if shot_first_evidence is not None else 0,
            "shot_first_selected_shot_id": selected_shot_id,
            "shot_first_selected_camera_view": (
                shot_first_evidence.get("selected_camera_view", {}).get("camera_view", "unknown")
                if shot_first_evidence is not None else "unknown"
            ),
            "shot_first_camera_view_source": (
                shot_first_evidence.get("selected_camera_view", {}).get("source", "unknown")
                if shot_first_evidence is not None else "unknown"
            ),
            "shot_first_camera_view_confidence": float(
                shot_first_evidence.get("selected_camera_view", {}).get("confidence", 0.0)
                if shot_first_evidence is not None else 0.0
            ),
            "shot_first_camera_view_reason": (
                shot_first_evidence.get("selected_camera_view", {}).get("reason", "not_applicable")
                if shot_first_evidence is not None else "not_applicable"
            ),
            "shot_first_tracking_switch_frames": json.dumps(
                shot_first_evidence.get("tracking_switch_frames", []) if shot_first_evidence is not None else [],
                separators=(",", ":"),
            ),
            "clip_scene_filter_enabled": bool(
                shot_first_evidence and shot_first_evidence.get("clip_scene_filter_enabled")
            ),
            "clip_scene_filter_version": (
                shot_first_evidence.get("clip_scene_filter_version", "disabled")
                if shot_first_evidence is not None else "disabled"
            ),
            "clip_scene_checkpoint": (
                shot_first_evidence.get("clip_scene_checkpoint", "")
                if shot_first_evidence is not None else ""
            ),
            "clip_scene_cut_threshold": (
                float(shot_first_evidence.get("scene_cut_threshold", SCENE_CUT_HISTOGRAM_THRESHOLD))
                if shot_first_evidence is not None else SCENE_CUT_HISTOGRAM_THRESHOLD
            ),
            "clip_scene_studio_shot_count": sum(
                shot.get("clip_scene_class") == "studio"
                for shot in shot_first_evidence.get("shots", [])
            ) if shot_first_evidence is not None else 0,
            "clip_scene_field_shot_count": sum(
                shot.get("clip_scene_class") == "field"
                for shot in shot_first_evidence.get("shots", [])
            ) if shot_first_evidence is not None else 0,
            "clip_scene_review_shot_count": sum(
                shot.get("clip_scene_class") == "review"
                for shot in shot_first_evidence.get("shots", [])
            ) if shot_first_evidence is not None else 0,
            "tracking_id_switch_risk": (
                shot_first_evidence.get("tracking_id_switch_risk", "unknown")
                if shot_first_evidence is not None else "unknown"
            ),
            "inference_version": INFERENCE_VERSION,
            "run_id": RUN_ID,
            "extraction_fingerprint": expected_fingerprint,
            "status": "needs_review" if review_required else "success",
            "extraction_complete": True,
            "extraction_execution": "fresh_inference",
            "pose_valid_ratio": pose_valid_ratio,
            "pose_confident_frame_ratio": pose_confident_frame_ratio,
            "pose_confident_joint_ratio": pose_confident_joint_ratio,
            "throwing_arm_confident_ratio": throwing_arm_confident_ratio,
            "pose_quality_status": pose_quality_status,
            "keypoint_file": str(output_path),
            "detection_file": str(detection_file),
            "detection_trace_scope": detection_trace_scope(detection_file),
            "segment_semantics": _segment_semantics(shot_first_evidence),
            "clip_scene_filter_enabled": bool(
                shot_first_evidence and shot_first_evidence.get("clip_scene_filter_enabled")
            ),
            "clip_scene_filter_version": (
                shot_first_evidence.get("clip_scene_filter_version", "disabled")
                if shot_first_evidence is not None else "disabled"
            ),
            "clip_scene_checkpoint": (
                shot_first_evidence.get("clip_scene_checkpoint", "")
                if shot_first_evidence is not None else ""
            ),
            "clip_scene_cut_threshold": (
                float(shot_first_evidence.get("scene_cut_threshold", SCENE_CUT_HISTOGRAM_THRESHOLD))
                if shot_first_evidence is not None else SCENE_CUT_HISTOGRAM_THRESHOLD
            ),
            "fps": fps,
            "fps_status": fps_status,
            "detector_model_revision": MODEL_REVISIONS.get("detector_model", "unresolved"),
            "detector_processor_revision": MODEL_REVISIONS.get("detector_processor", "unresolved"),
            "detector_preprocessing_requested": DETECTOR_PREPROCESSING_REQUESTED,
            "detector_preprocessing_mode": DETECTOR_PREPROCESSING_FINGERPRINT_BACKEND,
            "detector_preprocessing_backend": DETECTOR_PREPROCESSING_BACKEND,
            "detector_preprocessing_fallback_reason": DETECTOR_PREPROCESSING_FALLBACK_REASON,
            "pose_model_revision": MODEL_REVISIONS.get("pose_model", "unresolved"),
            "pose_processor_revision": MODEL_REVISIONS.get("pose_processor", "unresolved"),
            "timestamp_source": "source packet PTS * exact stream time_base; original offset retained",
            "time_base_num": time_base_num,
            "time_base_den": time_base_den,
            "segment_review_required": review_required,
            "review_reasons": " | ".join(review_reasons),
            "source_seek_retry": source_seek_retry,
            "decode_mismatch_review_required": decode_mismatch,
            "segment_quality_score": float(segment["quality_score"]),
            "competitor_segment_quality_score": float(competitor_score),
            "width": width,
            "height": height,
            "original_frame_count": actual_frame_count,
            "declared_frame_count": declared_frame_count,
            "decoded_frame_count": actual_frame_count,
            "raw_frame_count": len(frame_indices),
            "segment_start_frame": start_frame,
            "segment_end_frame": end_frame,
            "segment_duration_seconds": float(segment["duration_seconds"]),
            "segment_duration_source": str(segment.get("duration_source", "unknown")),
            "pitcher_detection_success_rate": float(segment["valid_ratio"]),
            "detector_miss_ratio": inside_segment_valid_ratio,
            "mean_keypoint_confidence": finite_mean(scores_array),
            "throwing_arm_missing_ratio": float(np.mean((~np.isfinite(wrist_scores)) | (wrist_scores < KEYPOINT_CONFIDENCE_THRESHOLD))),
            "pose_valid_keypoint_ratio": float(pose_valid_mask.mean()),
            **pose_qc_fields,
            "scene_cut_count": scene_cut_count,
            "segment_selection_method": selection_method,
            "release_detection_status": "not_run",
            "release_event_frame": np.nan,
            "release_event_timestamp_sec": np.nan,
            "release_event_manual_review_status": "not_reviewed",
            "release_event_evidence_json": "",
            "temporal_validation_status": "not_run",
            "qc_error": " | ".join(qc_errors),
            "error": "",
        }
    except Exception:
        # Keep the available partial evidence; diagnostics never mask failure.
        save_clip_qc()
        raise
    finally:
        for active_reader in (reader, pose_reader):
            close_reader = getattr(active_reader, "close", None) if active_reader is not None else None
            if callable(close_reader):
                close_reader()
        if not KEEP_RAW_VIDEOS:
            video_path.unlink(missing_ok=True)
            video_path.with_suffix(".json").unlink(missing_ok=True)


RAW_MANIFEST_COLUMNS = [
    "video_id", "pitch_uid", "video_asset_id", "play_id", "game_pk", "pitcher_mlbam_id", "at_bat_number", "pitch_number", "p_throws",
    "pitcher", "pitch", "date", "season", "group_key", "group_key_source",
    "video_link", "resolved_video_url", "video_sha256", "video_bytes",
    "camera_view", "camera_view_source", "inference_version", "extraction_mode", "run_id", "extraction_fingerprint",
    "shot_first_candidate_shot_count", "shot_first_selected_shot_id", "shot_first_selected_camera_view",
    "shot_first_camera_view_source", "shot_first_camera_view_confidence", "shot_first_camera_view_reason",
    "shot_first_tracking_switch_frames", "clip_scene_filter_enabled", "clip_scene_filter_version",
    "clip_scene_checkpoint", "clip_scene_cut_threshold", "clip_scene_studio_shot_count",
    "clip_scene_field_shot_count", "clip_scene_review_shot_count",
    "status", "extraction_complete", "extraction_execution", "pose_valid_ratio", "pose_valid_keypoint_ratio", "pose_confident_frame_ratio",
    "video_processing_wall_seconds",
    "pose_confident_joint_ratio", "throwing_arm_confident_ratio", "pose_quality_status",
    "pose_qc_status", "pose_measurement_status", "qc_config_version", "qc_thresholds_json", "qc_decision", "qc_reasons",
    "throwing_arm_usable_valid_ratio", "throwing_arm_contiguous_valid_ratio", "out_of_bounds_joint_ratio", "out_of_bounds_joint_flag",
    "joint_motion_outlier_count", "joint_motion_outlier_frames_json", "joint_motion_max_body_lengths_per_sec",
    "joint_motion_outlier_threshold_body_lengths_per_sec", "bone_length_anomaly_count", "bone_length_anomaly_frames_json",
    "pose_joint_schema", "pose_joint_order_json", "throwing_hand", "throwing_hand_status",
    "joint_confident_ratio", "throwing_arm", "glove_arm", "stride_leg", "pivot_leg",
    "throwing_arm_joint_triplet_valid_ratio", "glove_arm_joint_triplet_valid_ratio",
    "left_arm_joint_triplet_valid_ratio", "right_arm_joint_triplet_valid_ratio",
    "stride_leg_triplet_valid_ratio", "pivot_leg_triplet_valid_ratio",
    "left_leg_joint_triplet_valid_ratio", "right_leg_joint_triplet_valid_ratio",
    "tracking_id_switch_risk", "camera_view_review_required", "pose_qc_scene_cut_count",
    "keypoint_file", "detection_file", "detection_trace_scope", "segment_semantics",
    "release_event_frame", "release_event_timestamp_sec", "release_event_manual_review_status",
    "release_event_evidence_json", "temporal_validation_status",
    "detector_model_revision", "detector_processor_revision", "pose_model_revision", "pose_processor_revision",
    "detector_preprocessing_requested", "detector_preprocessing_mode", "detector_preprocessing_backend", "detector_preprocessing_fallback_reason",
    "timestamp_source", "time_base_num", "time_base_den", "fps", "fps_status", "width", "height",
    "original_frame_count", "raw_frame_count", "segment_start_frame", "segment_end_frame", "segment_duration_seconds",
    "declared_frame_count", "decoded_frame_count", "decode_mismatch_review_required", "source_seek_retry", "segment_duration_source",
    "segment_quality_score", "competitor_segment_quality_score",
    "pitcher_detection_success_rate", "detector_miss_ratio", "mean_keypoint_confidence", "throwing_arm_missing_ratio",
    "scene_cut_count", "segment_selection_method", "segment_review_required", "review_reasons", "release_detection_status", "qc_error", "error",
]
MANIFEST_COLUMNS = RAW_MANIFEST_COLUMNS


def load_manifest():
    if MANIFEST_PATH.exists():
        manifest = pd.read_csv(MANIFEST_PATH)
        for column in MANIFEST_COLUMNS:
            if column not in manifest.columns:
                manifest[column] = np.nan
        manifest = manifest.reindex(columns=MANIFEST_COLUMNS)
        for index, row in manifest.iterrows():
            video_id = str(row.get("video_id", ""))
            saved_path = Path(str(row.get("keypoint_file", ""))) if str(row.get("keypoint_file", "")) not in {"", "nan", "None"} else None
            if saved_path is None or not saved_path.exists():
                imported_path = KEYPOINT_DIR / f"{video_id}.npz"
                if imported_path.exists():
                    manifest.at[index, "keypoint_file"] = str(imported_path)
        return manifest
    return pd.DataFrame(columns=MANIFEST_COLUMNS)


def upsert_manifest(existing, row):
    existing = existing[existing["video_id"].astype(str).ne(str(row["video_id"]))]
    row_frame = pd.DataFrame([row]).reindex(columns=MANIFEST_COLUMNS)
    if existing.empty:
        return row_frame.reset_index(drop=True)
    return pd.concat([existing, row_frame], ignore_index=True).reindex(columns=MANIFEST_COLUMNS)


def detection_trace_scope(path):
    """Read the coverage label from a saved detection sidecar, if available."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            return str(np.asarray(archive["trace_scope"]).item())
    except Exception:
        return ""


def extraction_config_for_video(row):
    """Return only inference/selection inputs; camera labels stay metadata-only."""
    return plain_json_value({
        "schema": "clip_extraction_fingerprint_v2",
        "dataset_id": DATASET_ID,
        "dataset_metadata_revision": globals().get("metadata_dataset_revision"),
        "video_id": str(row.get("video_id", "")),
        "video_link": str(row.get("video_link", "")),
        "pitcher": str(row.get("pitcher", TARGET_PITCHER_LABEL)),
        "pitch": str(row.get("pitch", "")),
        "inference_version": INFERENCE_VERSION,
        "detector_checkpoint": DETECTOR_CHECKPOINT,
        "detector_model_revision": MODEL_REVISIONS.get("detector_model"),
        "detector_processor_revision": MODEL_REVISIONS.get("detector_processor"),
        "pose_checkpoint": VITPOSE_CHECKPOINT,
        "pose_model_revision": MODEL_REVISIONS.get("pose_model"),
        "pose_processor_revision": MODEL_REVISIONS.get("pose_processor"),
        "precision": "fp16_forward_fp32_pose_postprocess" if USE_CUDA_FP16 else "fp32",
        "torch_compile_requested": COMPILE_MODELS,
        "backend": str(DEVICE),
        "detector_preprocessing_requested": DETECTOR_PREPROCESSING_REQUESTED,
        "detector_preprocessing_mode": DETECTOR_PREPROCESSING_FINGERPRINT_BACKEND,
        "detector_preprocessing_backend": DETECTOR_PREPROCESSING_BACKEND,
        "pose_preprocessing_version": VITPOSE_PREPROCESSING_VERSION,
        "library_versions": package_versions(),
        **({
            "pitcher_selector_version": PITCHER_SELECTOR_VERSION,
            "pitcher_selector_config_version": "pitcher_selector_v2_default_v1",
            "pitcher_selector_stage": "position_temporal_provisional_before_vitpose",
        } if PITCHER_SELECTOR_VERSION == "v2" else {}),
        "frame_step": FRAME_STEP,
        "detector_batch_size": DETECTOR_BATCH_SIZE,
        "pose_batch_size": POSE_BATCH_SIZE,
        "roi_normalized": PITCHER_MOUND_ROI_NORMALIZED,
        **({
            "extraction_mode": "shot_first",
            "shot_first_version": SHOT_FIRST_VERSION,
            "shot_first_short_shot_min_frames": SHOT_FIRST_SHORT_SHOT_MIN_FRAMES,
            "shot_first_cut_uncertainty_margin": SHOT_FIRST_SCENE_CUT_UNCERTAINTY_MARGIN,
            "shot_first_probe_rate_hz": SHOT_FIRST_PROBE_RATE_HZ,
        } if EXTRACTION_MODE == "shot_first" else {}),
        **({
            "clip_scene_filter_enabled": True,
            "clip_scene_filter_version": CLIP_SCENE_FILTER_VERSION,
            "clip_scene_checkpoint": str(CLIP_SCENE_CHECKPOINT),
            "clip_scene_margin": CLIP_SCENE_MARGIN,
            "clip_scene_consensus": CLIP_SCENE_CONSENSUS,
            "clip_scene_min_classified_fraction": CLIP_SCENE_MIN_CLASSIFIED_FRACTION,
            "clip_scene_cut_threshold": CLIP_SCENE_CUT_THRESHOLD,
            "clip_scene_cut_merge_window_frames": CLIP_SCENE_CUT_MERGE_WINDOW_FRAMES,
        } if CLIP_SCENE_FILTER_ENABLED else {}),
        "thresholds": {
            "person_detection": PERSON_DETECTION_THRESHOLD,
            "segment_detection": SEGMENT_MIN_DETECTOR_CONFIDENCE,
            "keypoint_confidence": KEYPOINT_CONFIDENCE_THRESHOLD,
            "minimum_pose_valid_ratio": MIN_POSE_VALID_RATIO,
            "minimum_confident_pose_frame_ratio": MIN_CONFIDENT_POSE_FRAME_RATIO,
            "minimum_throwing_arm_confident_ratio": MIN_THROWING_ARM_CONFIDENT_RATIO,
            "segment_drop_persistence_seconds": SEGMENT_DROP_PERSIST_SECONDS,
            "segment_min_stable_seconds": SEGMENT_MIN_STABLE_SECONDS,
            "segment_min_valid_ratio": SEGMENT_MIN_VALID_RATIO,
            "scene_cut_histogram": (
                CLIP_SCENE_CUT_THRESHOLD if CLIP_SCENE_FILTER_ENABLED
                else SCENE_CUT_HISTOGRAM_THRESHOLD
            ),
            "multiple_eligible_segments_require_review": True,
        },
        "person_index_override": PITCHER_PERSON_INDEX_OVERRIDE.get(str(row.get("video_id", ""))),
        "segment_override": VIDEO_SEGMENT_OVERRIDE.get(str(row.get("video_id", ""))),
    })


def validate_artifact_pair(raw_path, detection_path, video_id, fingerprint):
    """Validate a current raw/trace pair against one identity and extraction fingerprint."""
    raw = load_raw_sequence(raw_path)
    if str(np.asarray(raw.get("inference_version", "")).item()) != INFERENCE_VERSION:
        raise ValueError("Raw cache inference_version is not the current implementation.")
    validate_raw_payload(
        raw, expected_video_id=video_id, expected_fingerprint=fingerprint
    )
    with np.load(detection_path, allow_pickle=False) as archive:
        detection = {key: archive[key].copy() for key in archive.files}
    validate_detection_payload(
        detection, raw=raw, expected_video_id=video_id,
        expected_fingerprint=fingerprint,
    )
    return raw


def archive_unverified_artifacts(video_id, raw_paths=(), detection_path=None,
                                 previous_record=None, reason="fingerprint_or_schema_mismatch"):
    """Preserve old raw/trace bytes and the manifest row before reprocessing."""
    stamp = f"{time.time_ns()}_{uuid.uuid4().hex[:8]}"
    safe_video_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(video_id)).strip("._") or "unknown-video"
    archive_dir = OUTPUT_ROOT / "raw" / "archive" / "unverified" / f"{stamp}_{safe_video_id[:100]}"
    paths = []
    for path in raw_paths:
        if path:
            paths.append((Path(path), "raw"))
    if detection_path:
        paths.append((Path(detection_path), "detection"))
    moved = []
    for source, label in paths:
        if not source.exists() or any(source == existing for existing, _ in moved):
            continue
        archive_dir.mkdir(parents=True, exist_ok=True)
        destination = archive_dir / f"{label}{source.suffix or '.bin'}"
        suffix = 1
        while destination.exists():
            destination = archive_dir / f"{label}_{suffix}{source.suffix or '.bin'}"
            suffix += 1
        try:
            if source.resolve().is_relative_to(OUTPUT_ROOT.resolve()):
                os.replace(source, destination)
            else:
                shutil.copy2(source, destination)
        except (OSError, AttributeError):
            shutil.copy2(source, destination)
        moved.append((source, destination))
    if previous_record is not None:
        archive_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            archive_dir / "previous_manifest_record.json",
            json.dumps(plain_json_value(dict(previous_record)), indent=2, ensure_ascii=False) + "\n",
        )
    if moved or previous_record is not None:
        archive_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(archive_dir / "archive_reason.json", json.dumps({
            "video_id": video_id,
            "reason": reason,
            "archived_at_unix_ns": stamp.split("_", 1)[0],
            "artifacts": [str(destination) for _, destination in moved],
        }, indent=2) + "\n")
        return archive_dir
    return None


def update_camera_metadata(raw_path, detection_path, row):
    """Update a reviewed camera label without changing extraction arrays or rerunning models."""
    camera_view = str(row.get("camera_view", "unknown"))
    camera_source = str(row.get("camera_view_source", "unknown"))
    side_view_requires_review = (
        camera_view in {"side_first_base", "side_third_base"}
        and not (
            str(row.get("video_id", "")) in VIDEO_SEGMENT_OVERRIDE
            and str(row.get("video_id", "")) in PITCHER_PERSON_INDEX_OVERRIDE
        )
    )
    raw = load_raw_sequence(raw_path)
    raw["camera_view"] = np.asarray(camera_view)
    raw["camera_view_source"] = np.asarray(camera_source)
    raw["camera_view_label_source"] = np.asarray(camera_source)
    raw["camera_view_review_required"] = np.asarray(side_view_requires_review, dtype=bool)
    raw_reasons = [str(value) for value in np.asarray(
        raw.get("review_reasons", np.asarray([], dtype=np.str_))
    ).reshape(-1)]
    if side_view_requires_review:
        if "side_view_requires_manual_segment_and_person_review" not in raw_reasons:
            raw_reasons.append("side_view_requires_manual_segment_and_person_review")
        raw["segment_review_required"] = np.asarray(True, dtype=bool)
    raw["review_reasons"] = np.asarray(raw_reasons, dtype=np.str_)
    save_raw_sequence(raw_path, **raw)
    with np.load(detection_path, allow_pickle=False) as archive:
        trace = {key: archive[key].copy() for key in archive.files}
    trace["camera_view"] = np.asarray(camera_view)
    trace["camera_view_source"] = np.asarray(camera_source)
    trace["camera_view_label_source"] = np.asarray(camera_source)
    trace["camera_view_review_required"] = np.asarray(side_view_requires_review, dtype=bool)
    if side_view_requires_review:
        trace_reasons = [str(value) for value in np.asarray(
            trace.get("review_reasons", np.asarray([], dtype=np.str_))
        ).reshape(-1)]
        if "side_view_requires_manual_segment_and_person_review" not in trace_reasons:
            trace_reasons.append("side_view_requires_manual_segment_and_person_review")
        trace["segment_review_required"] = np.asarray(True, dtype=bool)
        trace["review_reasons"] = np.asarray(trace_reasons, dtype=np.str_)
    atomic_save_npz(detection_path, **trace)
    return raw


def make_failure_record(row, exc):
    video_id = str(row.get("video_id", ""))
    detection_path = DETECTION_DIR / f"{video_id}.npz"
    try:
        fingerprint = extraction_fingerprint(extraction_config_for_video(row))
    except Exception:
        fingerprint = ""
    return {
        "video_id": video_id, "play_id": str(row.get("play_id", "")),
        **manifest_pitch_identity_fields(row),
        "pitcher": str(row.get("pitcher", TARGET_PITCHER_LABEL)), "pitch": str(row.get("pitch", "")),
        "date": str(row.get("date", "")), "season": str(row.get("season", "unknown")),
        "group_key": str(row.get("group_key", "unknown")), "group_key_source": str(row.get("group_key_source", "unknown")),
        "video_link": str(row.get("video_link", "")), "camera_view": str(row.get("camera_view", "unknown")),
        "camera_view_source": str(row.get("camera_view_source", "unknown")),
        "inference_version": INFERENCE_VERSION, "extraction_mode": EXTRACTION_MODE, "run_id": RUN_ID,
        "shot_first_candidate_shot_count": 0, "shot_first_selected_shot_id": -1,
        "shot_first_selected_camera_view": "unknown", "shot_first_camera_view_source": "unknown",
        "shot_first_camera_view_confidence": 0.0, "shot_first_camera_view_reason": "not_applicable",
        "shot_first_tracking_switch_frames": "[]",
        "extraction_fingerprint": fingerprint,
        "status": "needs_review" if isinstance(exc, SegmentReviewError) else "failed",
        "extraction_complete": False, "extraction_execution": "failed",
        "pose_quality_status": "unavailable", "keypoint_file": "",
        "detection_file": str(detection_path) if detection_path.exists() else "",
        "detection_trace_scope": detection_trace_scope(detection_path) if detection_path.exists() else "",
        "error": f"{type(exc).__name__}: {exc}", "release_detection_status": "not_run",
        "release_event_frame": np.nan, "release_event_timestamp_sec": np.nan,
        "release_event_manual_review_status": "not_reviewed", "release_event_evidence_json": "",
        "temporal_validation_status": "not_run",
        "fps": np.nan, "fps_status": "unavailable", "width": np.nan, "height": np.nan,
        "original_frame_count": np.nan, "declared_frame_count": np.nan, "decoded_frame_count": np.nan, "raw_frame_count": np.nan,
        "segment_start_frame": np.nan, "segment_end_frame": np.nan, "segment_duration_seconds": np.nan,
        "segment_quality_score": np.nan, "competitor_segment_quality_score": np.nan,
        "pitcher_detection_success_rate": np.nan, "detector_miss_ratio": np.nan, "mean_keypoint_confidence": np.nan,
        "throwing_arm_missing_ratio": np.nan, "pose_valid_ratio": np.nan, "pose_valid_keypoint_ratio": np.nan,
        "pose_confident_frame_ratio": np.nan, "pose_confident_joint_ratio": np.nan,
        "throwing_arm_confident_ratio": np.nan, "scene_cut_count": np.nan,
        "pose_qc_status": "unavailable", "pose_measurement_status": "unavailable",
        "qc_config_version": "pose-qc-v2", "qc_thresholds_json": "", "qc_decision": "reject",
        "qc_reasons": "extraction_unavailable", "throwing_arm_usable_valid_ratio": np.nan,
        "throwing_arm_contiguous_valid_ratio": np.nan, "out_of_bounds_joint_ratio": np.nan,
        "joint_motion_outlier_count": np.nan, "joint_motion_outlier_frames_json": "",
        "joint_motion_max_body_lengths_per_sec": np.nan,
        "joint_motion_outlier_threshold_body_lengths_per_sec": np.nan,
        "bone_length_anomaly_count": np.nan, "bone_length_anomaly_frames_json": "",
        "out_of_bounds_joint_flag": False, "pose_joint_schema": "COCO17",
        "pose_joint_order_json": "", "throwing_hand": "unknown", "throwing_hand_status": "unknown",
        "joint_confident_ratio": np.nan, "throwing_arm": "unknown", "glove_arm": "unknown",
        "stride_leg": "unknown", "pivot_leg": "unknown",
        "throwing_arm_joint_triplet_valid_ratio": np.nan,
        "glove_arm_joint_triplet_valid_ratio": np.nan,
        "left_arm_joint_triplet_valid_ratio": np.nan,
        "right_arm_joint_triplet_valid_ratio": np.nan,
        "stride_leg_triplet_valid_ratio": np.nan, "pivot_leg_triplet_valid_ratio": np.nan,
        "left_leg_joint_triplet_valid_ratio": np.nan, "right_leg_joint_triplet_valid_ratio": np.nan,
        "tracking_id_switch_risk": "unknown",
        "camera_view_review_required": str(row.get("camera_view", "unknown")) == "unknown",
        "pose_qc_scene_cut_count": np.nan,
        "segment_selection_method": "", "segment_review_required": isinstance(exc, SegmentReviewError),
        "review_reasons": f"{type(exc).__name__}: {exc}",
        "decode_mismatch_review_required": False,
        "source_seek_retry": False,
        "detector_model_revision": MODEL_REVISIONS.get("detector_model", "unresolved"),
        "detector_processor_revision": MODEL_REVISIONS.get("detector_processor", "unresolved"),
        "detector_preprocessing_requested": DETECTOR_PREPROCESSING_REQUESTED,
        "detector_preprocessing_mode": DETECTOR_PREPROCESSING_FINGERPRINT_BACKEND,
        "detector_preprocessing_backend": DETECTOR_PREPROCESSING_BACKEND,
        "detector_preprocessing_fallback_reason": DETECTOR_PREPROCESSING_FALLBACK_REASON,
        "pose_model_revision": MODEL_REVISIONS.get("pose_model", "unresolved"),
        "pose_processor_revision": MODEL_REVISIONS.get("pose_processor", "unresolved"),
    }


def make_record_from_raw(row, raw_path):
    """Rebuild truthful manifest metadata after a crash between artifact and CSV writes."""
    raw = load_raw_sequence(raw_path)
    validate_raw_payload(raw, expected_video_id=str(row["video_id"]))
    scores = np.asarray(raw["keypoint_scores"], dtype=float)
    resolution = np.asarray(raw["resolution"], dtype=int).reshape(-1)
    quality_status = str(np.asarray(raw["pose_quality_status"]).item())
    extraction_complete = bool(np.asarray(raw["extraction_complete"]).item())
    decode_mismatch = bool(np.asarray(raw.get("decode_mismatch_review_required", False)).item())
    segment_review_required = bool(np.asarray(raw.get("segment_review_required", True)).item())
    review_reasons = np.asarray(raw.get("review_reasons", np.asarray([], dtype=np.str_))).reshape(-1)
    recovery_metadata_missing = any(key not in raw for key in (
        "segment_duration_seconds", "segment_quality_score", "scene_cut_count",
        "segment_selection_method", "detector_model_revision", "detector_processor_revision",
        "pose_model_revision", "pose_processor_revision",
    ))
    if recovery_metadata_missing and review_reasons.size == 0:
        review_reasons = np.asarray(["recovery_metadata_incomplete"], dtype=np.str_)
    reviewed = segment_review_required or quality_status != "valid" or decode_mismatch or recovery_metadata_missing
    fps = float(np.asarray(raw["original_fps"]).item())
    fps_status = str(np.asarray(raw["fps_status"]).item())
    start = int(np.asarray(raw["segment_start_frame"]).item())
    end = int(np.asarray(raw["segment_end_frame"]).item())
    if "pitcher_detection_success_rate" in raw:
        valid_ratio = float(np.asarray(raw["pitcher_detection_success_rate"]).item())
    else:
        boxes_for_detection = np.asarray(raw["pitcher_boxes_xyxy"], dtype=float)
        valid_ratio = float(np.isfinite(boxes_for_detection).all(axis=1).mean())
    pose_valid_ratio = float(np.asarray(raw["pose_valid_ratio"]).item())
    pose_mask = np.asarray(raw["pose_valid_mask"], dtype=bool)
    confident_frame_ratio = float(np.asarray(raw.get("pose_confident_frame_ratio", np.nan)).item())
    confident_joint_ratio = float(np.asarray(raw.get("pose_confident_joint_ratio", np.nan)).item())
    throwing_arm_confident_ratio = float(np.asarray(raw.get("throwing_arm_confident_ratio", np.nan)).item())
    wrist_scores = scores[:, 10] if scores.ndim == 2 and scores.shape[1] > 10 else np.full(len(scores), np.nan)
    detection_path = DETECTION_DIR / f"{str(row['video_id'])}.npz"
    raw_points = np.asarray(raw["keypoints_xy"])
    scene_cut_flags = None
    if detection_path.exists():
        try:
            with np.load(detection_path, allow_pickle=False) as archive:
                full_scene_flags = np.asarray(archive["scene_cut_flags"], dtype=bool)
            raw_frame_indices = np.asarray(raw["frame_indices"], dtype=int)
            if raw_frame_indices.size == len(raw_points) and (not raw_frame_indices.size or raw_frame_indices.max() < len(full_scene_flags)):
                scene_cut_flags = full_scene_flags[raw_frame_indices]
        except (KeyError, OSError, ValueError):
            scene_cut_flags = None
    stored_camera = str(np.asarray(raw.get("camera_view", "unknown")).item())
    stored_camera_source = str(np.asarray(raw.get("camera_view_source", "unknown")).item())
    inferred_camera = str(np.asarray(raw.get("shot_first_selected_camera_view", "unknown")).item())
    inferred_camera_source = str(np.asarray(raw.get("shot_first_camera_view_source", "unknown")).item())
    tracking_risk = str(np.asarray(raw.get("tracking_id_switch_risk", "unknown")).item())
    qc_row = dict(row)
    if str(qc_row.get("camera_view", "unknown")).casefold() in {"", "unknown", "unresolved"} and stored_camera.casefold() not in {"", "unknown", "unresolved"}:
        qc_row["camera_view"] = stored_camera
        qc_row["camera_view_source"] = stored_camera_source
    if str(qc_row.get("camera_view", "unknown")).casefold() in {"", "unknown", "unresolved"} and inferred_camera.casefold() not in {"", "unknown", "unresolved"}:
        qc_row["camera_view"] = inferred_camera
        qc_row["camera_view_source"] = inferred_camera_source
    pose_qc_fields = pose_qc_manifest_fields(
        raw_points, scores, qc_row, scene_cut_flags=scene_cut_flags,
        image_width=float(resolution[0]), image_height=float(resolution[1]),
        tracking_id_switch_risk=tracking_risk,
        timestamps_sec=np.asarray(raw.get("timestamps_sec"), dtype=np.float64),
    )
    if pose_qc_fields["qc_decision"] != "pass":
        qc_reasons = [reason for reason in pose_qc_fields["qc_reasons"].split(" | ") if reason]
        review_reasons = np.asarray([
            *review_reasons.tolist(), *(f"pose_qc:{reason}" for reason in qc_reasons)
        ], dtype=np.str_)
    reviewed = reviewed or pose_qc_fields["qc_decision"] != "pass"
    stored_version = str(np.asarray(raw["inference_version"]).item())
    stored_run_id = str(np.asarray(raw.get("run_id", "unknown")).item())
    return {
        "video_id": str(row["video_id"]), "play_id": str(row.get("play_id", row["video_id"])),
        **manifest_pitch_identity_fields(row),
        "pitcher": str(row.get("pitcher", TARGET_PITCHER_LABEL)),
        "pitch": str(row.get("pitch", "")), "date": str(row.get("date", "")),
        "season": str(row.get("season", "unknown")),
        "group_key": str(row.get("group_key", "unknown")),
        "group_key_source": str(row.get("group_key_source", "unknown")),
        "video_link": str(row.get("video_link", "")),
        "camera_view": str(qc_row.get("camera_view", "unknown")),
        "camera_view_source": str(qc_row.get("camera_view_source", "unknown")),
        "extraction_mode": str(np.asarray(raw.get("extraction_mode", "legacy")).item()),
        "shot_first_candidate_shot_count": int(np.asarray(raw.get("shot_first_candidate_shot_count", 0)).item()),
        "shot_first_selected_shot_id": int(np.asarray(raw.get("shot_first_selected_shot_id", -1)).item()),
        "shot_first_selected_camera_view": inferred_camera,
        "shot_first_camera_view_source": inferred_camera_source,
        "shot_first_camera_view_confidence": float(np.asarray(raw.get("shot_first_camera_view_confidence", 0.0)).item()),
        "shot_first_camera_view_reason": str(np.asarray(raw.get("shot_first_camera_view_reason", "not_applicable")).item()),
        "shot_first_tracking_switch_frames": json.dumps(
            np.asarray(raw.get("tracking_switch_frames", []), dtype=int).tolist(), separators=(",", ":")
        ),
        "inference_version": stored_version, "run_id": stored_run_id,
        "extraction_fingerprint": str(np.asarray(raw["extraction_fingerprint"]).item()),
        "status": "needs_review" if reviewed or not extraction_complete else "success",
        "extraction_complete": extraction_complete, "extraction_execution": "recovered_artifact",
        "keypoint_file": str(raw_path),
        "detection_file": str(detection_path) if detection_path.exists() else "",
        "detection_trace_scope": detection_trace_scope(detection_path) if detection_path.exists() else "",
        "fps": fps, "fps_status": fps_status, "width": int(resolution[0]), "height": int(resolution[1]),
        "original_frame_count": int(np.asarray(raw["original_frame_count"]).item()),
        "declared_frame_count": int(np.asarray(raw["declared_frame_count"]).item()),
        "decoded_frame_count": int(np.asarray(raw["original_frame_count"]).item()),
        "raw_frame_count": len(np.asarray(raw["frame_indices"])),
        "segment_start_frame": start, "segment_end_frame": end,
        "segment_duration_seconds": float(np.asarray(raw.get("segment_duration_seconds", np.nan)).item()),
        "segment_duration_source": str(np.asarray(raw.get("segment_duration_source", "unknown")).item()),
        "segment_quality_score": float(np.asarray(raw.get("segment_quality_score", np.nan)).item()),
        "competitor_segment_quality_score": float(np.asarray(raw.get("competitor_segment_quality_score", np.nan)).item()),
        "pitcher_detection_success_rate": valid_ratio, "detector_miss_ratio": 1.0 - valid_ratio,
        "mean_keypoint_confidence": finite_mean(scores),
        "throwing_arm_missing_ratio": float(np.mean((~np.isfinite(wrist_scores)) | (wrist_scores < KEYPOINT_CONFIDENCE_THRESHOLD))),
        "pose_valid_ratio": pose_valid_ratio, "pose_valid_keypoint_ratio": float(pose_mask.mean()),
        "pose_confident_frame_ratio": confident_frame_ratio,
        "pose_confident_joint_ratio": confident_joint_ratio,
        "throwing_arm_confident_ratio": throwing_arm_confident_ratio,
        "pose_quality_status": quality_status,
        **pose_qc_fields,
        "scene_cut_count": int(np.asarray(raw["scene_cut_count"]).item()) if "scene_cut_count" in raw else np.nan,
        "segment_selection_method": str(np.asarray(raw.get("segment_selection_method", "unknown")).item()),
        "segment_review_required": segment_review_required,
        "review_reasons": " | ".join(str(value) for value in review_reasons),
        "decode_mismatch_review_required": decode_mismatch,
        "source_seek_retry": bool(np.asarray(raw.get("source_seek_retry", False)).item()),
        "timestamp_source": str(np.asarray(raw["timestamp_source"]).item()),
        "time_base_num": int(np.asarray(raw["time_base_num"]).item()),
        "time_base_den": int(np.asarray(raw["time_base_den"]).item()),
        "video_sha256": str(np.asarray(raw["video_sha256"]).item()),
        "video_bytes": int(np.asarray(raw["video_bytes"]).item()),
        "resolved_video_url": str(np.asarray(raw["resolved_video_url"]).item()),
        "detector_model_revision": str(np.asarray(raw.get("detector_model_revision", "unknown")).item()),
        "detector_processor_revision": str(np.asarray(raw.get("detector_processor_revision", "unknown")).item()),
        "detector_preprocessing_requested": str(np.asarray(raw.get("detector_preprocessing_requested", "unknown")).item()),
        "detector_preprocessing_mode": str(np.asarray(raw.get("detector_preprocessing_mode", "unknown")).item()),
        "detector_preprocessing_backend": str(np.asarray(raw.get("detector_preprocessing_backend", "unknown")).item()),
        "detector_preprocessing_fallback_reason": str(np.asarray(raw.get("detector_preprocessing_fallback_reason", "")).item()),
        "pose_model_revision": str(np.asarray(raw.get("pose_model_revision", "unknown")).item()),
        "pose_processor_revision": str(np.asarray(raw.get("pose_processor_revision", "unknown")).item()),
        "segment_semantics": "pitcher_visible_segment", "release_detection_status": "not_run",
        "release_event_frame": np.nan, "release_event_timestamp_sec": np.nan,
        "release_event_manual_review_status": "not_reviewed", "release_event_evidence_json": "",
        "temporal_validation_status": "not_run",
        "qc_error": str(np.asarray(raw.get("qc_error", "")).item()), "error": "",
    }


def select_qc_visualization_ids(candidates, per_stratum=QC_VISUALIZATION_PER_PITCH_SEASON):
    """Choose a repeatable, season/pitch-stratified subset for full-resolution QC."""
    if candidates.empty or per_stratum <= 0:
        return set()
    grouped = {}
    for row in candidates.to_dict(orient="records"):
        key = (str(row.get("pitch", "unknown")), str(row.get("season", "unknown")))
        grouped.setdefault(key, []).append(str(row["video_id"]))
    selected = set()
    for (pitch, season), video_ids in grouped.items():
        ranked = sorted(
            set(video_ids),
            key=lambda video_id: hashlib.sha1(
                f"{RANDOM_SEED}|{pitch}|{season}|{video_id}".encode("utf-8")
            ).hexdigest(),
        )
        selected.update(ranked[:int(per_stratum)])
    return selected


def deduplicate_video_candidates(rows):
    """Collapse identical rows and quarantine conflicting identities by video id."""
    first = {}
    signatures = {}
    conflicts = set()
    for row in rows:
        video_id = str(row["video_id"])
        signature = json.dumps(plain_json_value(row), sort_keys=True, ensure_ascii=False)
        if video_id not in first:
            first[video_id], signatures[video_id] = row, signature
        elif signature != signatures[video_id]:
            conflicts.add(video_id)
    return (
        [row for video_id, row in first.items() if video_id not in conflicts],
        [row for video_id, row in first.items() if video_id in conflicts],
    )


def process_candidate_table(candidates):
    """Reuse only complete schema-valid pairs; archive old evidence before retrying."""
    manifest = load_manifest()
    if candidates is None or pd.DataFrame(candidates).empty:
        print("No eligible clips: model inference, video downloads, and prefetch are skipped.")
        return manifest

    unique_rows, conflicting_rows = deduplicate_video_candidates(candidates.to_dict(orient="records"))
    for row in conflicting_rows:
        video_id = str(row["video_id"])
        reason = "conflicting candidate rows share this video_id; identity requires review"
        previous = manifest[manifest["video_id"].astype(str).eq(video_id)]
        if previous.empty:
            record = make_failure_record({"video_id": video_id}, SegmentReviewError(reason))
        else:
            record = previous.iloc[-1].to_dict()
            record["status"] = "needs_review"
            record["review_reasons"] = reason
        manifest = upsert_manifest(manifest, record)
        atomic_to_csv(manifest, MANIFEST_PATH, index=False)
    candidates = pd.DataFrame(unique_rows, columns=candidates.columns)
    qc_video_ids = select_qc_visualization_ids(candidates) if SAVE_QC_FRAMES and not candidates.empty else set()
    print(
        f"QC pose-overlay sample: {len(qc_video_ids)} clips "
        f"({QC_VISUALIZATION_PER_PITCH_SEASON} per pitch/season); "
        f"policy={QC_IMAGE_POLICY}; review flags/metrics are always retained; "
        "contact sheets are opt-in and QC failures do not discard raw arrays."
    )
    pending = []

    def artifact_path(value):
        if value is None or pd.isna(value) or str(value).strip().casefold() in {"", "nan", "none", "<na>"}:
            return None
        return Path(str(value))

    for row in unique_rows:
        video_id = str(row["video_id"])
        previous = manifest[manifest["video_id"].astype(str).eq(video_id)]
        previous_record = previous.iloc[-1].to_dict() if not previous.empty else None
        expected_fingerprint = extraction_fingerprint(extraction_config_for_video(row))
        canonical_raw = KEYPOINT_DIR / f"{video_id}.npz"
        canonical_trace = DETECTION_DIR / f"{video_id}.npz"
        raw_candidates = []
        if previous_record:
            recorded_raw = artifact_path(previous_record.get("keypoint_file"))
            if recorded_raw is not None:
                raw_candidates.append(recorded_raw)
        raw_candidates.append(canonical_raw)
        raw_candidates = list(dict.fromkeys(raw_candidates))

        cache_pair = None
        if RESUME_FROM_CHECKPOINTS and not FORCE_REPROCESS:
            for raw_file in raw_candidates:
                if not raw_file.exists():
                    continue
                try:
                    raw_payload = validate_artifact_pair(
                        raw_file, canonical_trace, video_id, expected_fingerprint
                    )
                    cache_pair = (raw_file, raw_payload)
                    break
                except Exception:
                    continue

        if cache_pair is not None:
            raw_file, raw_payload = cache_pair
            try:
                # Imported/external checkpoints are read-only evidence. Reuse a
                # verified copy in this output tree before applying metadata-only edits.
                if raw_file != canonical_raw:
                    canonical_raw.parent.mkdir(parents=True, exist_ok=True)
                    if canonical_raw.exists():
                        archive_unverified_artifacts(
                            video_id, raw_paths=[canonical_raw],
                            reason="canonical_collision_before_cache_migration",
                        )
                    shutil.copy2(raw_file, canonical_raw)
                    raw_file = canonical_raw
                    raw_payload = validate_artifact_pair(
                        raw_file, canonical_trace, video_id, expected_fingerprint
                    )
                desired_camera = str(row.get("camera_view", "unknown"))
                desired_source = str(row.get("camera_view_source", "unknown"))
                stored_camera = str(np.asarray(raw_payload.get("camera_view", "unknown")).item())
                stored_source = str(np.asarray(raw_payload.get("camera_view_source", "unknown")).item())
                trace_camera = trace_source = "unknown"
                with np.load(canonical_trace, allow_pickle=False) as archive:
                    if "camera_view" in archive.files:
                        trace_camera = str(np.asarray(archive["camera_view"]).item())
                    if "camera_view_source" in archive.files:
                        trace_source = str(np.asarray(archive["camera_view_source"]).item())
                desired_is_known = desired_camera.casefold() not in {"", "unknown", "unresolved"}
                if desired_is_known and (
                    (stored_camera, stored_source) != (desired_camera, desired_source)
                    or (trace_camera, trace_source) != (desired_camera, desired_source)
                ):
                    raw_payload = update_camera_metadata(raw_file, canonical_trace, row)
                    validate_artifact_pair(raw_file, canonical_trace, video_id, expected_fingerprint)
                record = make_record_from_raw(row, raw_file)
                record["detection_file"] = str(canonical_trace)
                record["extraction_execution"] = "checkpoint_reused"
                if previous_record:
                    for field in (
                        "release_detection_status", "release_event_frame",
                        "release_event_timestamp_sec", "release_event_manual_review_status",
                        "release_event_evidence_json", "temporal_validation_status",
                    ):
                        old_value = previous_record.get(field)
                        if old_value is not None and not pd.isna(old_value) and str(old_value).strip().casefold() not in {"", "nan", "none", "<na>"}:
                            record[field] = old_value
            except Exception as exc:
                # A malformed cache or a failed metadata-only update must
                # converge on the normal archive-and-reprocess recovery path.
                print(f"CACHE RECOVERY {video_id}: {type(exc).__name__}: {exc}")
            else:
                manifest = upsert_manifest(manifest, record)
                atomic_to_csv(manifest, MANIFEST_PATH, index=False)
                continue

        # A legacy cache, mismatched fingerprint, partial pair, or requested
        # reprocessing is evidence: preserve every related byte before writing.
        trace_path = artifact_path(previous_record.get("detection_file")) if previous_record else None
        if trace_path is None or not trace_path.exists():
            trace_path = canonical_trace
        prior_inference = str(previous_record.get("inference_version", "")) if previous_record else ""
        reason = "force_reprocess" if FORCE_REPROCESS else "resume_disabled" if not RESUME_FROM_CHECKPOINTS else (
            "legacy_or_unverified_cache" if prior_inference != INFERENCE_VERSION
            else "schema_or_fingerprint_mismatch"
        )
        archive_unverified_artifacts(
            video_id, raw_paths=raw_candidates, detection_path=trace_path,
            previous_record=previous_record, reason=reason,
        )
        pending.append((row, video_id in qc_video_ids))

    def profiled_download(row):
        with PIPELINE_PROFILER.stage("video_download", items=1, cuda=False):
            return download_video(row)

    downloaded = prefetch_downloads(
        [row for row, _ in pending], profiled_download,
        max_workers=DOWNLOAD_PREFETCH_WORKERS,
        max_ahead=DOWNLOAD_PREFETCH_AHEAD,
    ) if pending else ()

    def prepare_downloads():
        try:
            for row, video_result in downloaded:
                if not isinstance(video_result, Exception):
                    try:
                        video_result = prepare_clip_source(video_result)
                    except Exception as exc:
                        video_result = exc
                yield row, video_result
        finally:
            close = getattr(downloaded, "close", None)
            if callable(close):
                close()

    def discard_prepared(item):
        _, video_result = item
        if not isinstance(video_result, Exception):
            video_result.close()

    # One prepared clip ahead, each with at most two queued decoded frames.
    if EXTRACTION_MODE == "optimized":
        ready = prefetch_batches(
            prepare_downloads(), max_prefetch=VIDEO_SOURCE_LOOKAHEAD,
            on_discard=discard_prepared,
        )
    else:
        # Legacy mode retains the prior per-video decode/inference path and
        # skips cross-video CPU preparation. Downloads remain bounded.
        ready = downloaded
    qc_by_id = {str(row["video_id"]): save_qc for row, save_qc in pending}
    progress_total = len(pending)
    progress_log_interval = max(1, math.ceil(progress_total / 100))
    try:
        for completed_count, (row, video_result) in enumerate(
            tqdm(
                ready,
                total=progress_total,
                desc="Download and extract eligible clips",
                disable=PLAIN_LOG_OUTPUT,
            ),
            start=1,
        ):
            video_id = str(row["video_id"])
            clip_started = time.perf_counter()
            try:
                if isinstance(video_result, Exception):
                    raise video_result
                if isinstance(video_result, PreparedClipSource):
                    record = process_one_clip(
                        row, save_qc=qc_by_id.get(video_id, False),
                        video_path=video_result.video_path, prepared_source=video_result,
                    )
                else:
                    record = process_one_clip(
                        row, save_qc=qc_by_id.get(video_id, False), video_path=video_result
                    )
            except Exception as exc:
                print(f"CLIP FAILED {video_id}: {type(exc).__name__}: {exc}")
                record = make_failure_record(row, exc)
            finally:
                if isinstance(video_result, PreparedClipSource):
                    video_result.close()
            record["video_processing_wall_seconds"] = max(0.0, time.perf_counter() - clip_started)
            manifest = upsert_manifest(manifest, record)
            atomic_to_csv(manifest, MANIFEST_PATH, index=False)
            if PLAIN_LOG_OUTPUT and (
                completed_count % progress_log_interval == 0
                or completed_count == progress_total
            ):
                percent = 100.0 * completed_count / progress_total
                print(
                    f"Download and extraction progress: {completed_count}/{progress_total} "
                    f"clips ({percent:.1f}%)",
                    flush=True,
                )
    finally:
        ready.close()

    run_payload = plain_json_value(current_run_config())
    run_payload.update({
        "stage": "extraction_complete",
        "pose_preprocessing_version": VITPOSE_PREPROCESSING_VERSION,
        "detector_preprocessing_backend": DETECTOR_PREPROCESSING_BACKEND,
        "model_compile_status": MODEL_COMPILE_STATUS,
        "profiler": PIPELINE_PROFILER.to_dict() if PIPELINE_PROFILER is not None else {},
    })
    atomic_write_text(RUN_CONFIG_DIR / f"{RUN_ID}.json", json.dumps(run_payload, indent=2, ensure_ascii=False) + "\n")
    atomic_write_text(OUTPUT_ROOT / "configs" / "active_run.json", json.dumps(run_payload, indent=2, ensure_ascii=False) + "\n")
    return manifest


def save_raw_sequence(path, **arrays):
    """Atomically persist one completed clip to the local SSD."""
    return atomic_save_npz(path, **arrays)


def load_raw_sequence(path):
    """Load and strictly validate a source-timed raw_pose_v2 artifact."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        payload = {key: archive[key].copy() for key in archive.files}
    validate_raw_payload(payload)
    return payload


def raw_cache_is_valid(path, video_id, expected_fingerprint):
    """Return true only for a current complete v2 raw artifact with this identity."""
    try:
        payload = load_raw_sequence(path)
        stored_id = str(np.asarray(payload.get("video_id", "")).item())
        stored_version = str(np.asarray(payload.get("inference_version", "")).item())
        return stored_id == str(video_id) and stored_version == INFERENCE_VERSION and str(np.asarray(payload["extraction_fingerprint"]).item()) == str(expected_fingerprint)
    except Exception:
        return False

# %% [cell 19]
raw_manifest = load_manifest() if IS_SCRIPT_RUN else pd.DataFrame(columns=RAW_MANIFEST_COLUMNS)
if RUN_VIDEO_EXTRACTION:
    if "extraction_candidates" not in globals():
        print("No candidate manifest is available; video extraction is skipped without loading models or downloading videos.")
    elif extraction_candidates.empty:
        print("No eligible candidates; video extraction is skipped without loading models or downloading videos.")
    else:
        # URL preflight is advisory. Failed sample URLs do not block other candidates,
        # and disabling preflight does not disable extraction.
        raw_manifest = process_candidate_table(extraction_candidates)
        print("Raw manifest:", MANIFEST_PATH.resolve())
elif IS_SCRIPT_RUN:
    print("Video/model extraction is disabled; existing raw NPZ and detection sidecars remain available.")

# %% [cell 20]
# Raw NPZ loader contract: variable source length and source time remain unchanged.
if not raw_manifest.empty:
    print("Raw extraction statuses:")
    display(raw_manifest.groupby(["pitch", "status"], dropna=False).size().rename("clips").reset_index())
    print("Raw NPZ files:", int(raw_manifest["keypoint_file"].fillna("").map(lambda value: bool(value) and Path(value).exists()).sum()))
elif IS_SCRIPT_RUN:
    print("No raw manifest entries yet.")

# Persist non-secret run configuration even when execution remains opt-in.
EXTRACTION_CONFIG = {
    "run_id": RUN_ID,
    "dataset_id": DATASET_ID, "pitcher_label": TARGET_PITCHER_LABEL, "throwing_hand": TARGET_THROWING_HAND,
    "pitch_types": list(TARGET_PITCH_TYPES), "inference_version": INFERENCE_VERSION,
    "selection_filters": configured_selection(),
    "dataset_metadata_revision": globals().get("metadata_dataset_revision"),
    "metadata_dataset_revision_verified": globals().get("metadata_revision_verified", False),
    "metadata_identity_kind": globals().get("metadata_identity", {}).get("identity_kind"),
    "metadata_descriptor_fingerprint": globals().get("metadata_descriptor_fingerprint"),
    "metadata_filter_fingerprint": globals().get("metadata_filter_fingerprint"),
    "detector_checkpoint": DETECTOR_CHECKPOINT, "vitpose_checkpoint": VITPOSE_CHECKPOINT,
    "model_revisions": MODEL_REVISIONS,
    "frame_step": FRAME_STEP, "detector_batch_size": DETECTOR_BATCH_SIZE,
    "pose_batch_size": POSE_BATCH_SIZE, "cuda_fp16": USE_CUDA_FP16,
    "precision": "fp16_forward_fp32_pose_postprocess" if USE_CUDA_FP16 else "fp32",
    "pose_quality_thresholds": {
        "keypoint_confidence": KEYPOINT_CONFIDENCE_THRESHOLD,
        "minimum_pose_valid_ratio": MIN_POSE_VALID_RATIO,
        "minimum_confident_pose_frame_ratio": MIN_CONFIDENT_POSE_FRAME_RATIO,
        "minimum_throwing_arm_confident_ratio": MIN_THROWING_ARM_CONFIDENT_RATIO,
    },
    "backend": str(DEVICE), "library_versions": package_versions(),
    "python_version": sys.version.split()[0],
    "detector_preprocessing_requested": DETECTOR_PREPROCESSING_REQUESTED,
    "detector_preprocessing_mode": DETECTOR_PREPROCESSING_FINGERPRINT_BACKEND,
    "detector_preprocessing_backend": DETECTOR_PREPROCESSING_BACKEND,
    "detector_preprocessing_fallback_reason": DETECTOR_PREPROCESSING_FALLBACK_REASON,
    "cuda_torchvision_preprocessing_requested": DETECTOR_CUDA_TORCHVISION_PREPROCESS,
    "pose_preprocessing_version": VITPOSE_PREPROCESSING_VERSION,
    "cuda_event_profiling": CUDA_EVENT_PROFILING,
    "model_compile_requested": COMPILE_MODELS, "model_compile_status": MODEL_COMPILE_STATUS,
    "download_prefetch_workers": DOWNLOAD_PREFETCH_WORKERS,
    "download_prefetch_ahead": DOWNLOAD_PREFETCH_AHEAD,
    "decode_prefetch_frames": DECODE_PREFETCH_FRAMES,
    "next_video_cpu_lookahead": VIDEO_SOURCE_LOOKAHEAD,
    "extraction_mode": EXTRACTION_MODE,
    "pitcher_selector_version": PITCHER_SELECTOR_VERSION,
    "shot_first_version": SHOT_FIRST_VERSION if EXTRACTION_MODE == "shot_first" else None,
    "shot_first_short_shot_min_frames": SHOT_FIRST_SHORT_SHOT_MIN_FRAMES,
    "shot_first_cut_uncertainty_margin": SHOT_FIRST_SCENE_CUT_UNCERTAINTY_MARGIN,
    "shot_first_probe_rate_hz": SHOT_FIRST_PROBE_RATE_HZ,
    "keep_video_cache": KEEP_RAW_VIDEOS,
    "require_cached_video": REQUIRE_CACHED_VIDEO,
    "video_cache_dir": str(VIDEO_CACHE_DIR),
    "active_batch_sizes_after_oom": ACTIVE_BATCH_SIZES,
    "save_qc_frames": SAVE_QC_FRAMES,
    "qc_visualization_per_pitch_season": QC_VISUALIZATION_PER_PITCH_SEASON,
    "detection_sidecars": (
        "raw/detections/<video_id>.npz; shot_first stores a complete source timeline plus explicit detector_coverage_mask and dense detections only inside candidate shots"
        if EXTRACTION_MODE == "shot_first" else
        "raw/detections/<video_id>.npz; complete decoded full-video person detections, scene evidence, segment candidates, and selection masks"
    ),
    "camera_view_label_source": (
        "manual override, conservative closeup geometry heuristic, or unknown; broadcast angle otherwise remains unknown"
        if EXTRACTION_MODE == "shot_first" else "manual_override or unknown; no automatic view classifier"
    ),
    "compact_detection_contact_sheet_per_clip": "opt-in; when enabled only sampled/review clips",
    "raw_only_mode": RAW_ONLY_MODE,
    "import_existing_checkpoints": IMPORT_EXISTING_CHECKPOINTS,
    "resume_compatible_inference_versions": sorted(RESUME_COMPATIBLE_INFERENCE_VERSIONS),
    "resume_from_checkpoints": RESUME_FROM_CHECKPOINTS,
    "force_reprocess": FORCE_REPROCESS,
    "pilot_cap_per_pitch": MAX_SAMPLES_PER_PITCH,
    "camera_view_override": CAMERA_VIEW_OVERRIDE, "video_extraction_enabled": RUN_VIDEO_EXTRACTION,
}
DATASET_BUILD_CONFIG = {
    "mode": "raw_dataset_only",
    "run_preprocessing": False,
    "camera_view_correction": False,
    "temporal_alignment_or_resampling": False,
    "keypoints_are_source_image_pixel_coordinates": True,
    "camera_view_is_automatically_inferred": EXTRACTION_MODE == "shot_first",
    "camera_view_label_source": (
        "manual override, conservative closeup geometry heuristic, or unknown"
        if EXTRACTION_MODE == "shot_first" else "manual_override or unknown"
    ),
}
if IS_SCRIPT_RUN:
    for config_name, config_value in (("extraction_config.json", EXTRACTION_CONFIG), ("dataset_build_config.json", DATASET_BUILD_CONFIG)):
        (OUTPUT_ROOT / "configs").mkdir(parents=True, exist_ok=True)
        atomic_write_text(OUTPUT_ROOT / "configs" / config_name, json.dumps(plain_json_value(config_value), indent=2, ensure_ascii=False) + "\n")

def print_pipeline_counts(candidate_frame=None, preflight=None, raw_frame=None, qc_frame=None):
    """Print only counts actually observed at each pipeline stage."""
    if candidate_frame is None:
        candidate_frame = globals().get("candidate_manifest")
    if candidate_frame is None:
        print("Eligible candidates: unknown (metadata download is disabled or has not run).")
    else:
        frame = pd.DataFrame(candidate_frame)
        print("Deduplicated eligible candidates:", len(frame))
        if {"pitch", "season"}.issubset(frame.columns):
            display(frame.groupby(["pitch", "season"], dropna=False).size().rename("candidates").reset_index())
        if "video_url_valid" in frame:
            print("Syntactically valid video links:", int(frame["video_url_valid"].fillna(False).sum()))
    if preflight is None: preflight = globals().get("video_preflight")
    if preflight is None or pd.DataFrame(preflight).empty:
        print("MP4 URL preflight: not run.")
    else:
        preflight = pd.DataFrame(preflight)
        print("MP4 URL preflight — checked:", len(preflight), "; accessible:", int(preflight["mp4_ok"].fillna(False).sum()), "; failed:", int((~preflight["mp4_ok"].fillna(False)).sum()))
    if raw_frame is None: raw_frame = globals().get("raw_manifest")
    if raw_frame is None or pd.DataFrame(raw_frame).empty:
        print("Download/raw extraction results: not available; no successful downloads are inferred.")
    else:
        frame = pd.DataFrame(raw_frame)
        if "status" in frame: display(frame.groupby([column for column in ("pitch", "status") if column in frame], dropna=False).size().rename("clips").reset_index())
    if qc_frame is None or pd.DataFrame(qc_frame).empty:
        print("Raw extraction QC, segment choice, and resume status are recorded in raw/manifest.csv.")
    else:
        display(pd.DataFrame(qc_frame).groupby(["version", "final_qc_status"], dropna=False).size().rename("clips").reset_index())


if IS_SCRIPT_RUN:
    print_pipeline_counts()
    print(
        "Raw-only mode: camera/temporal correction is not part of this dataset build. "
        f"Detection context sheets are in {VISUALIZATION_DIR / 'detection'}; "
        f"sampled raw-pose overlays are in {POSE_OVERLAY_DIR}."
    )
