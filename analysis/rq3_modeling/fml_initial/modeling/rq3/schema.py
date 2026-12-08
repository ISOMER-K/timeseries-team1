"""Fixed RQ3 target schema and conservative input leakage checks."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

RAW_ZONES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)
ZONE_TO_CLASS = {zone: index for index, zone in enumerate(RAW_ZONES)}
CLASS_TO_ZONE = {index: zone for zone, index in ZONE_TO_CLASS.items()}
N_CLASSES = len(RAW_ZONES)


class LeakageError(ValueError):
    """Raised when a configured input is not safe for the declared cutoff."""


_IDENTIFIER_NAMES = {
    "pitch_uid", "video_id", "video_asset_id", "game_pk", "game_id", "play_id",
    "at_bat_number", "pitch_number", "pitch_index_in_game", "source_row_id",
    "batter_mlbam_id", "pitcher_mlbam_id", "pitcher_id", "batter_id",
}
_FORBIDDEN_FEATURE_PREFIXES = (
    "release_speed", "release_spin", "spin_axis", "release_pos_", "effective_speed",
    "vx0_", "vy0_", "vz0_", "ax_", "ay_", "az_", "pfx_", "api_break_",
)
_TARGET_NAME_PARTS = {
    "zone", "outside", "plate_x", "plate_z", "plate_crossing", "pitch_result",
    "description", "events", "outcome", "target", "label",
}
_POST_RELEASE_TERMS = ("post_release", "post_play", "after_release", "after release", "postrelease")


def map_raw_zones(values: Sequence[object] | np.ndarray) -> np.ndarray:
    """Map raw Statcast zone values to stable 0–12 model indices.

    Raw labels remain untouched in the source data. Zone 10, null, and any
    invalid value raise instead of being folded into another class.
    """
    mapped: list[int] = []
    for value in values:
        if pd.isna(value):
            raise ValueError("zone label is missing; it cannot be mapped to a class")
        try:
            zone = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid raw zone value: {value!r}") from exc
        if str(value).strip() not in {str(zone), f"{zone}.0"} and not isinstance(value, (int, np.integer)):
            raise ValueError(f"invalid raw zone value: {value!r}")
        if zone not in ZONE_TO_CLASS:
            raise ValueError(f"raw zone {zone} is not one of {RAW_ZONES}")
        mapped.append(ZONE_TO_CLASS[zone])
    return np.asarray(mapped, dtype=np.int64)


def _normal_name(name: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _metadata_for(feature: str, metadata: pd.DataFrame) -> pd.Series | None:
    if "name" in metadata.columns:
        exact = metadata[metadata["name"].astype(str) == feature]
        if len(exact) == 1:
            return exact.iloc[0]
        if len(exact) > 1:
            raise LeakageError(f"feature metadata has duplicate entries for {feature!r}")
    if "family" in metadata.columns:
        family_name = None
        if feature.startswith("S_"):
            family_name = "S_"
        elif feature.startswith("U_"):
            family_name = "U_<f>_<mean|sd|min|max>"
        elif feature.startswith("T_"):
            family_name = "T_dur_*, T_delta_*, T_slope_*, T_time_*_to_cutoff_ms, T_peak_*, T_tpeak_*"
        elif feature.startswith("P_"):
            family_name = "P_*"
        if family_name is not None:
            family = metadata[metadata["family"].astype(str) == family_name]
            if len(family) == 1:
                return family.iloc[0]
    return None


def validate_feature_selection(
    feature_names: Sequence[str],
    metadata: pd.DataFrame | None,
    *,
    cutoff: str | None,
    evaluation_mode: str = "retrospective_pre_release",
    approvals: Mapping[str, Mapping[str, object]] | None = None,
) -> None:
    """Reject labels, identifiers, future observations, and all-data templates.

    Features are explicit allowlist entries. Ambiguous timing metadata needs a
    per-feature RQ2 approval recording the chosen cutoff and availability.
    A full-video alignment or an all-data fitted reference is always rejected.
    """
    if not feature_names:
        raise ValueError("feature allowlist is empty")
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("feature allowlist contains duplicates")
    if cutoff is None:
        raise ValueError("cutoff is unresolved; wait for the RQ2 handoff")
    approvals = approvals or {}

    for feature in feature_names:
        normalized = _normal_name(feature)
        parts = set(normalized.split("_"))
        if normalized in _IDENTIFIER_NAMES or normalized.endswith("_id") or normalized.endswith("uid"):
            raise LeakageError(f"identifier {feature!r} cannot be a model input")
        if any(part in _TARGET_NAME_PARTS for part in parts) or normalized in _TARGET_NAME_PARTS:
            raise LeakageError(f"target/outcome-like feature {feature!r} cannot be a model input")
        if normalized.startswith(_FORBIDDEN_FEATURE_PREFIXES):
            raise LeakageError(f"post-release physics feature {feature!r} cannot be a model input")
        if "template" in normalized or "dtw" in normalized:
            raise LeakageError(f"template/DTW feature {feature!r} requires a separately approved train-only reference")

        if metadata is None:
            raise LeakageError(f"no provenance metadata supplied for {feature!r}")
        row = _metadata_for(feature, metadata)
        approval = approvals.get(feature, {})
        if row is None and not approval:
            raise LeakageError(f"no provenance metadata or RQ2 approval found for {feature!r}")

        values: dict[str, str] = {}
        if row is not None:
            for field in ("available_at", "alignment_scope", "fit_scope", "note", "decision_reason"):
                if field in row.index and pd.notna(row[field]):
                    values[field] = str(row[field]).strip().lower()
        for field in ("available_at", "alignment_scope", "fit_scope", "note"):
            if field in approval and approval[field] is not None:
                values[field] = str(approval[field]).strip().lower()

        fit_scope = values.get("fit_scope", "")
        alignment = values.get("alignment_scope", "")
        available = values.get("available_at", "")
        provenance_note = " ".join(values.get(k, "") for k in ("note", "decision_reason"))
        if "all_data" in fit_scope or "all data" in fit_scope:
            raise LeakageError(f"{feature!r} uses a reference fitted on all data")
        if alignment in {"full", "full_clip", "full_video"} or "full clip" in alignment:
            raise LeakageError(f"{feature!r} uses full-clip alignment")
        if any(term in available for term in _POST_RELEASE_TERMS):
            raise LeakageError(f"{feature!r} is observed after release")
        if "full clip" in available or "full_video" in available or "post-release" in provenance_note:
            raise LeakageError(f"{feature!r} depends on post-cutoff/full-clip evidence")

        direct_safe = any(token in available for token in ("pre_pitch", "pre_release", "at_release", "cutoff"))
        if not direct_safe:
            if approval.get("rq2_status") != "approved":
                raise LeakageError(f"{feature!r} has ambiguous availability; record explicit RQ2 approval")
            if str(approval.get("cutoff", "")) != str(cutoff):
                raise LeakageError(f"{feature!r} approval does not match cutoff {cutoff!r}")
            if not approval.get("rationale"):
                raise LeakageError(f"{feature!r} RQ2 approval needs a rationale")
        if "retrospective" in provenance_note and evaluation_mode != "retrospective_pre_release":
            raise LeakageError(f"{feature!r} uses retrospective event timing, not online availability")

