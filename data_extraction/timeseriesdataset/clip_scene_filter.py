"""Optional, local OpenAI CLIP scene screening for already-selected video candidates.

CLIP labels broad scene context (studio versus baseball field); it does not
identify the pitcher or establish that a pitch is in progress. Ambiguous
scenes remain eligible for detection and are marked for review.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


CLIP_SCENE_FILTER_VERSION = "openai_clip_vit_b32_scene_context_v1"
DEFAULT_SCENE_MARGIN = 0.03
DEFAULT_SCENE_CONSENSUS = 0.70
DEFAULT_MIN_CLASSIFIED_FRACTION = 0.60

STUDIO_PROMPTS = (
    "sports commentators sitting at a desk in a television studio",
    "baseball announcers talking in a TV studio with microphones and headsets",
    "three broadcasters discussing baseball in a studio",
    "a man wearing a headset talking on a sports television set",
)
FIELD_PROMPTS = (
    "a live baseball game on a baseball field with pitcher batter and catcher",
    "a TV broadcast of a baseball game showing players on the field",
    "baseball game from behind home plate with pitcher on the mound",
    "MLB players playing a baseball game in a stadium",
)


def classify_clip_scene(
    studio_similarity: float,
    field_similarity: float,
    *,
    min_margin: float = DEFAULT_SCENE_MARGIN,
) -> dict[str, Any]:
    """Classify one frame by relative CLIP similarity, preserving uncertainty."""
    if not math.isfinite(float(min_margin)) or min_margin < 0:
        raise ValueError("min_margin must be a finite non-negative value")
    try:
        studio = float(studio_similarity)
        field = float(field_similarity)
    except (TypeError, ValueError):
        studio = field = float("nan")
    if not math.isfinite(studio) or not math.isfinite(field):
        scene_class = "review"
        signed_margin = float("nan")
        reason = "missing_or_non_finite_clip_similarity"
    else:
        signed_margin = field - studio
        if signed_margin >= min_margin:
            scene_class = "field"
            reason = "field_similarity_exceeds_studio"
        elif signed_margin <= -min_margin:
            scene_class = "studio"
            reason = "studio_similarity_exceeds_field"
        else:
            scene_class = "review"
            reason = "clip_scene_margin_below_threshold"
    return {
        "scene_class": scene_class,
        "studio_similarity": studio,
        "field_similarity": field,
        "scene_margin": signed_margin,
        "scene_reason": reason,
        "pose_candidate": scene_class != "studio",
        "candidate_review_required": scene_class == "review",
        "pitch_action_status": "unverified",
    }


def classify_shot_scenes(
    shots: Sequence[Mapping[str, Any]],
    frame_scores: Sequence[Mapping[str, Any]],
    *,
    min_margin: float = DEFAULT_SCENE_MARGIN,
    min_consensus: float = DEFAULT_SCENE_CONSENSUS,
    min_classified_fraction: float = DEFAULT_MIN_CLASSIFIED_FRACTION,
) -> list[dict[str, Any]]:
    """Attach a conservative broad-scene decision to each source-frame shot."""
    if not 0.5 <= float(min_consensus) <= 1.0:
        raise ValueError("min_consensus must be in [0.5, 1]")
    if not 0.0 <= float(min_classified_fraction) <= 1.0:
        raise ValueError("min_classified_fraction must be in [0, 1]")

    results = []
    ordered_scores = sorted(frame_scores, key=lambda row: int(row["frame_index"]))
    for shot in shots:
        start, end = int(shot["start_frame"]), int(shot["end_frame"])
        samples = [row for row in ordered_scores if start <= int(row["frame_index"]) <= end]
        decisions = [
            {
                "frame_index": int(row["frame_index"]),
                **classify_clip_scene(
                    row.get("studio_similarity", float("nan")),
                    row.get("field_similarity", float("nan")),
                    min_margin=min_margin,
                ),
            }
            for row in samples
        ]
        known = [row for row in decisions if row["scene_class"] in {"studio", "field"}]
        counts = {
            label: sum(row["scene_class"] == label for row in known)
            for label in ("studio", "field")
        }
        total_known = len(known)
        consensus = max(counts.values(), default=0) / total_known if total_known else 0.0
        classified_fraction = total_known / len(decisions) if decisions else 0.0
        dominant = max(counts, key=counts.get) if total_known else "review"
        if (not decisions or classified_fraction < min_classified_fraction
                or consensus < min_consensus):
            scene_class = "review"
            reason = "insufficient_confident_or_consistent_clip_frames"
        else:
            scene_class = dominant
            reason = f"clip_frame_consensus_{dominant}"
        margins = [
            abs(float(row["scene_margin"])) for row in known
            if math.isfinite(float(row["scene_margin"]))
        ]
        results.append({
            **dict(shot),
            "clip_scene_class": scene_class,
            "clip_scene_reason": reason,
            "clip_scene_sample_count": len(decisions),
            "clip_scene_known_fraction": classified_fraction,
            "clip_scene_consensus": consensus,
            "clip_scene_studio_count": counts["studio"],
            "clip_scene_field_count": counts["field"],
            "clip_scene_mean_margin": float(np.mean(margins)) if margins else None,
            "clip_scene_sample_frames": decisions,
            "pose_candidate": scene_class != "studio",
            "candidate_review_required": scene_class == "review",
            "pitch_action_status": "unverified",
        })
    return results


class OpenAIClipSceneScorer:
    """Score RGB frames with a local OpenAI CLIP ViT-B/32 checkpoint.

    No download is attempted. The checkpoint must already exist at the
    configured path so a pilot or dry run cannot unexpectedly access network.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str = "auto",
        batch_size: int = 16,
    ) -> None:
        checkpoint = Path(checkpoint_path).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Local CLIP checkpoint not found: {checkpoint}. Set PICKLEBOT_CLIP_CHECKPOINT "
                "to an existing OpenAI CLIP ViT-B/32 .pt file; automatic downloads are disabled."
            )
        if int(batch_size) < 1:
            raise ValueError("batch_size must be positive")
        try:
            import clip
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "CLIP scene screening requires the optional 'clip' and 'torch' packages."
            ) from exc

        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self._clip = clip
        self._torch = torch
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, module=r"torch\.jit")
            self.model, self.preprocess = clip.load(
                str(checkpoint), device=self.device, jit=True,
            )
        self.model.eval()
        self.checkpoint_path = str(checkpoint.resolve())
        self.prompt_groups = {
            "studio": STUDIO_PROMPTS,
            "field": FIELD_PROMPTS,
        }
        self._prompt_indices: dict[str, list[int]] = {}
        prompts = []
        for label, group in self.prompt_groups.items():
            first = len(prompts)
            prompts.extend(group)
            self._prompt_indices[label] = list(range(first, len(prompts)))
        tokens = clip.tokenize(prompts).to(self.device)
        with torch.inference_mode():
            text_features = self.model.encode_text(tokens).float()
            text_features /= text_features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        self._text_features = text_features

    @staticmethod
    def _as_pil_image(frame: Any):
        from PIL import Image

        if isinstance(frame, Image.Image):
            return frame.convert("RGB")
        image = np.asarray(frame)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("CLIP input frames must be uint8 RGB arrays or PIL images")
        return Image.fromarray(image, mode="RGB")

    def score_rgb_batch(self, frames: Sequence[Any]) -> list[dict[str, float | str]]:
        """Return per-frame cosine similarities and conservative scene labels."""
        output = []
        for offset in range(0, len(frames), self.batch_size):
            batch = frames[offset:offset + self.batch_size]
            pixels = self._torch.stack([
                self.preprocess(self._as_pil_image(frame)) for frame in batch
            ]).to(self.device)
            with self._torch.inference_mode():
                image_features = self.model.encode_image(pixels).float()
                image_features /= image_features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                similarities = image_features @ self._text_features.T
            for row in similarities.cpu().tolist():
                grouped = {}
                for label, indices in self._prompt_indices.items():
                    values = sorted((float(row[index]) for index in indices), reverse=True)
                    grouped[label] = float(np.mean(values[:2]))
                output.append(classify_clip_scene(
                    grouped["studio"], grouped["field"],
                ))
        return output
