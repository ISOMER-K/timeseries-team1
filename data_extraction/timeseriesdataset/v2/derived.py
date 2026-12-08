"""Versioned path and provenance interface for future derived motion artifacts.

This module defines storage metadata only. It does not estimate events or pose3D.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

DERIVED_KINDS = frozenset({"events", "pose2d", "pose3d", "ball3d"})


def derived_artifact_path(
    dataset_root: str | Path,
    kind: str,
    *,
    version: str = "v1",
    video_asset_id: str | None = None,
    pitch_uid: str | None = None,
) -> Path:
    """Return the contract path for a derived artifact without creating it."""
    if kind not in DERIVED_KINDS:
        raise ValueError(f"Unsupported derived artifact kind: {kind}")
    if not version or Path(version).name != version or version in {".", ".."}:
        raise ValueError("version must be a single non-empty path component")
    if kind == "ball3d":
        identity = pitch_uid
    else:
        identity = video_asset_id
    if not identity or Path(identity).name != identity or identity in {".", ".."}:
        raise ValueError(f"{kind} requires a safe {'pitch_uid' if kind == 'ball3d' else 'video_asset_id'}")
    base = Path(dataset_root) / "derived" / kind
    if kind == "events":
        return base / f"{identity}.json"
    return base / version / f"{identity}.npz"


@dataclass(frozen=True)
class DerivedArtifactMetadata:
    kind: str
    version: str
    path: str
    status: str = "not_run"
    pitch_uid: str | None = None
    video_asset_id: str | None = None
    method: str = "unknown"
    model_name: str | None = None
    model_revision: str | None = None
    coordinate_frame: str = "unknown"
    coordinate_unit: str = "unknown"
    temporal_reference: str = "unknown"
    source_artifact_refs: tuple[str, ...] = ()
    confidence: float | None = None
    uncertainty: float | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.kind not in DERIVED_KINDS:
            raise ValueError(f"Unsupported derived artifact kind: {self.kind}")
        if self.status not in {"not_run", "observed", "estimated", "failed", "review_required"}:
            raise ValueError(f"Unsupported derived artifact status: {self.status}")
        if not self.version or not self.path:
            raise ValueError("version and path are required")
        if self.confidence is not None and not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        result = asdict(self)
        result["source_artifact_refs"] = list(self.source_artifact_refs)
        return result


def make_derived_artifact_metadata(
    dataset_root: str | Path,
    kind: str,
    *,
    version: str = "v1",
    pitch_uid: str | None = None,
    video_asset_id: str | None = None,
    status: str = "not_run",
    method: str = "unknown",
    model_name: str | None = None,
    model_revision: str | None = None,
    coordinate_frame: str = "unknown",
    coordinate_unit: str = "unknown",
    temporal_reference: str = "unknown",
    source_artifact_refs: Iterable[str] = (),
    confidence: float | None = None,
    uncertainty: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = derived_artifact_path(
        dataset_root, kind, version=version,
        video_asset_id=video_asset_id, pitch_uid=pitch_uid,
    )
    return DerivedArtifactMetadata(
        kind=kind, version=version, path=str(path), status=status,
        pitch_uid=pitch_uid, video_asset_id=video_asset_id,
        method=method, model_name=model_name, model_revision=model_revision,
        coordinate_frame=coordinate_frame, coordinate_unit=coordinate_unit,
        temporal_reference=temporal_reference,
        source_artifact_refs=tuple(source_artifact_refs),
        confidence=confidence, uncertainty=uncertainty, metadata=metadata,
    ).to_dict()
