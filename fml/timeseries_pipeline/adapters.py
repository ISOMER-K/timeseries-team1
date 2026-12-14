"""Adapter contracts and the two built-in, non-modeling stages."""

from __future__ import annotations

import csv
import hashlib
import importlib
import inspect
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schema import extract_scoped_zone_targets, inspect_manifest, read_split_ids, write_scoped_targets
from .split import build_game_split


SAFE_PREPROCESS_FIELDS = (
    "video_id", "pitch_uid", "game_pk", "pitcher", "pitcher_id", "pitcher_mlbam_id",
    "date", "season", "pitch", "pitch_type", "fps", "keypoint_file", "status",
    "source_fps", "original_frame_count", "raw_frame_count", "processed_frame_count",
    "source_frame_count", "frame_step", "source_frame_indices", "timestamp_source",
    "time_base_num", "time_base_den", "width", "height", "camera_view", "camera_view_source",
    "segment_start_frame", "segment_end_frame", "segment_duration_seconds", "segment_valid_ratio",
    "segment_quality_score", "segment_competing_quality_score", "scene_cut_count",
    "pose_quality_status", "pose_valid_ratio", "pose_valid_keypoint_ratio",
    "pose_confident_frame_ratio", "throwing_hand", "throwing_arm_missing_ratio",
    "group_key", "group_key_source", "identity_method", "identity_evidence_json",
    "balls", "strikes", "outs_when_up", "inning", "on_1b", "on_2b", "on_3b",
    "home_score", "away_score", "bat_score", "fld_score", "stand", "p_throws",
    "inning_topbot", "at_bat_number", "pitch_number", "batter_mlbam_id",
)


class StageBlocked(RuntimeError):
    """A stage cannot run because a required design or data condition is absent."""


@dataclass
class StageOutcome:
    status: str = "success"
    message: str = ""
    artifacts: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class StageContext:
    stage_name: str
    input_manifest: Path | None
    input_root: Path | None
    output_dir: Path
    config: dict
    stage_config: dict
    validation: dict
    upstream: dict[str, dict]
    allowed_inputs: list[Path]
    attempt_id: str


class StageAdapter:
    """Implement this interface to connect an existing analysis stage.

    `run` may read only paths listed in `context.allowed_inputs`, and may write
    only below `context.output_dir`. Return artifact paths relative to that
    directory. Adapters must not access held-out targets outside their granted
    manifest paths.
    """

    version = "1"

    def run(self, context: StageContext) -> StageOutcome:
        raise NotImplementedError


class InputValidationAdapter(StageAdapter):
    def run(self, context: StageContext) -> StageOutcome:
        validation = inspect_manifest(context.input_manifest, context.config["cohort"])
        fields = list(validation["fields"])
        for name in ("season", "pitch_type", "season_source"):
            if name not in fields:
                fields.append(name)
        preprocessing_manifest = context.output_dir / "preprocessing_manifest.csv"
        identity_manifest = context.output_dir / "pitch_identity.csv"
        context_manifest = context.output_dir / "pre_pitch_context.csv"
        safe_fields = [name for name in SAFE_PREPROCESS_FIELDS if name in fields]
        if "keypoint_file" not in safe_fields:
            safe_fields.append("keypoint_file")
        identity_fields = [name for name in ("video_id", "pitch_uid", "game_pk", "pitcher", "pitcher_id",
                                               "pitcher_mlbam_id", "date", "season", "pitch", "pitch_type", "fps",
                                               "group_key", "group_key_source", "identity_method", "identity_evidence_json",
                                               "keypoint_file")
                           if name in fields or name == "keypoint_file"]
        with preprocessing_manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=safe_fields, extrasaction="ignore")
            writer.writeheader()
            for row in validation["selected_rows"]:
                safe_row = {key: row.get(key, "") for key in safe_fields}
                safe_row["keypoint_file"] = row["_resolved_keypoint_file"]
                writer.writerow(safe_row)
        with identity_manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=identity_fields, extrasaction="ignore")
            writer.writeheader()
            for row in validation["selected_rows"]:
                identity_row = {key: row.get(key, "") for key in identity_fields}
                identity_row["keypoint_file"] = row["_resolved_keypoint_file"]
                writer.writerow(identity_row)
        context_names = ("video_id", "pitch_uid", "game_pk", "balls", "strikes", "outs_when_up", "inning",
                         "on_1b", "on_2b", "on_3b", "home_score", "away_score", "bat_score", "fld_score",
                         "stand", "p_throws", "inning_topbot", "at_bat_number", "pitch_number")
        context_fields = [name for name in context_names if name in fields]
        with context_manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=context_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(validation["selected_rows"])
        audit = {
            "manifest_path": validation["manifest_path"],
            "rows_in_manifest": validation["rows_in_manifest"],
            "rows_selected": validation["rows_selected"],
            "fields": validation["fields"],
            "group_identity": validation["group_identity"],
            "pose_files_validated": len(validation["pose_info"]),
            "pose_frame_counts": {key: value.get("frames") for key, value in validation["pose_info"].items()},
            "input_hashes": validation["input_hashes"],
        }
        audit_path = context.output_dir / "input_audit.json"
        audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return StageOutcome(artifacts=["preprocessing_manifest.csv", "pitch_identity.csv",
                                       "pre_pitch_context.csv", "input_audit.json"], details=audit)


class GameSplitAdapter(StageAdapter):
    def run(self, context: StageContext) -> StageOutcome:
        rows = context.validation["selected_rows"]
        result = build_game_split(rows, context.config["split"], context.output_dir)
        feature_paths = [path for path in context.allowed_inputs if path.name == "features.csv"]
        registry_paths = [path for path in context.allowed_inputs if path.name == "feature_registry.json"]
        if len(feature_paths) != 1 or len(registry_paths) != 1:
            raise StageBlocked("feature_bank adapter must export features.csv and feature_registry.json")
        feature_fields, feature_rows = _read_csv(feature_paths[0])
        if not {"pitch_uid", "game_pk"} <= set(feature_fields):
            raise StageBlocked("features.csv must contain pitch_uid and game_pk")
        forbidden = {"split", "zone_num", "zone_id", "zone_source_raw", "target_zone_class", "target_zone_lr"}
        leaked = sorted(name for name in feature_fields
                        if name in forbidden or _is_target_name(name))
        if leaked:
            raise StageBlocked(f"features.csv contains label or split columns that must not be features: {leaked}")
        registry = _validate_feature_registry(registry_paths[0], feature_fields)
        by_pitch: dict[str, dict[str, str]] = {}
        for row in feature_rows:
            pitch_uid = (row.get("pitch_uid") or "").strip()
            game_pk = (row.get("game_pk") or "").strip()
            if not pitch_uid or not game_pk:
                raise StageBlocked("features.csv has empty pitch_uid or game_pk")
            if pitch_uid in by_pitch:
                raise StageBlocked(f"features.csv has duplicate pitch_uid {pitch_uid}")
            by_pitch[pitch_uid] = row
        split_rows = {name: _read_csv(context.output_dir / f"{name}_manifest.csv")[1]
                      for name in ("train", "validation", "test")}
        manifest_pitches = {row["pitch_uid"]: row["game_pk"]
                            for part in split_rows.values() for row in part}
        if set(by_pitch) != set(manifest_pitches):
            missing = sorted(set(manifest_pitches) - set(by_pitch))[:5]
            extra = sorted(set(by_pitch) - set(manifest_pitches))[:5]
            raise StageBlocked(f"feature rows must cover each split pitch exactly once; missing={missing}, extra={extra}")
        for pitch_uid, row in by_pitch.items():
            if row["game_pk"].strip() != manifest_pitches[pitch_uid]:
                raise StageBlocked(f"features.csv game_pk conflicts with split manifest for {pitch_uid}")
        for split_name, manifest_rows in split_rows.items():
            wanted = {row["pitch_uid"] for row in manifest_rows}
            _write_csv(context.output_dir / f"{split_name}_features.csv", feature_fields,
                       [by_pitch[pitch] for pitch in sorted(wanted)])
        artifacts = result["artifacts"] + [f"{name}_features.csv" for name in ("train", "validation", "test")]
        shutil.copyfile(registry_paths[0], context.output_dir / "feature_registry.json")
        artifacts.append("feature_registry.json")
        details = dict(result["details"])
        details["feature_rows"] = len(by_pitch)
        details["feature_label_columns_rejected"] = leaked
        details["registered_features"] = len(registry["features"])
        details["feature_bank_fit_scope"] = "none; per-pitch deterministic candidate calculations only"
        return StageOutcome(artifacts=artifacts, details=details)


class ScopedTargetAdapter(StageAdapter):
    """Export label cells for exactly one frozen split after its allowed gate."""

    def __init__(self, split_name: str):
        self.split_name = split_name

    def run(self, context: StageContext) -> StageOutcome:
        if context.input_manifest is None:
            raise StageBlocked("scoped target export has no source manifest")
        ids_name = f"{self.split_name}_ids.csv"
        ids_paths = [path for path in context.allowed_inputs if path.name == ids_name]
        if len(ids_paths) != 1:
            raise StageBlocked(f"scoped target export requires exactly one {ids_name}")
        payload = context.validation.get("scoped_targets")
        if payload is None:
            ids = read_split_ids(ids_paths[0])
            payload = extract_scoped_zone_targets(context.input_manifest, ids)
        filename = f"{self.split_name}_targets.csv"
        write_scoped_targets(context.output_dir / filename, payload)
        details = {key: value for key, value in payload.items() if key != "records"}
        details["split_name"] = self.split_name
        details["scope_is_exclusive"] = True
        return StageOutcome(artifacts=[filename], details=details)


class UnavailableAdapter(StageAdapter):
    def __init__(self, stage_name: str, reason: str):
        self.stage_name = stage_name
        self.reason = reason

    def run(self, context: StageContext) -> StageOutcome:
        raise StageBlocked(self.reason)


class IntegratedReportAdapter(StageAdapter):
    def run(self, context: StageContext) -> StageOutcome:
        # The report is a diagnostic artifact, not a claim that blocked analyses succeeded.
        stages = context.upstream
        blocked = [name for name, result in stages.items() if result.get("status") in {"blocked", "failed"}]
        input_details = stages.get("input_validation", {}).get("details", {})
        identity = input_details.get("group_identity", {})
        preflight = []
        if not identity.get("pitch_uid_column_present") or identity.get("selected_rows_with_pitch_uid") != identity.get("selected_rows"):
            preflight.append("verified pitch_uid is missing or incomplete; no video_id-to-pitch proxy is inferred")
        if not identity.get("game_pk_column_present") or identity.get("selected_rows_with_game_pk") != identity.get("selected_rows"):
            preflight.append("verified game_pk is missing or incomplete; date is not used as a game split key")
        if identity.get("selected_rows_with_game_pk_provenance") != identity.get("selected_rows"):
            preflight.append("game_pk provenance is incomplete; each row needs group_key_source='game_pk', identity_method, and identity_evidence_json")
        preflight.extend(identity.get("issues", []))
        if context.config["split"]["train"] is None or context.config["split"]["seed"] is None:
            preflight.append("game split ratios and seed are not frozen in the cohort config")
        report = {
            "status": "completed_with_blockers" if blocked else "success",
            "report_is_analysis_success": not blocked,
            "blocked_or_failed_stages": blocked,
            "data_preflight_blockers": preflight,
            "stages": stages,
            "integrity": {
                "test_evaluation_enabled": context.config["evaluation"]["enabled"],
                "existing_test_rerun_automated": False,
                "rq2_scope": "train only by adapter contract",
                "rq3_selection_scope": "train and validation only by adapter contract",
            },
        }
        target = context.output_dir / "integrated_report.json"
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        markdown = ["# Integrated Pipeline Report", "", f"**Status:** `{report['status']}`", "",
                    "This report records stage execution; it does not imply analyses ran when adapters are blocked.", "",
                    "## Data preflight blockers", ""]
        markdown.extend([f"- {item}" for item in preflight] or ["- None detected"])
        markdown.extend(["", "## Stage status", "", "| Stage | Status | Reason |", "|---|---|---|"])
        for name, result in stages.items():
            reason = str(result.get("message", "")).replace("|", "\\|").replace("\n", " ")
            markdown.append(f"| `{name}` | `{result.get('status', 'unknown')}` | {reason} |")
        markdown.extend(["", "## Integrity notes", "",
                         "- Existing Test evaluation was not automatically rerun.",
                         "- RQ2 adapter scope is Train only; it receives no Validation/Test target files.",
                         "- RQ3 selection scope is Train and Validation; Test target access requires the separate freeze gate.", ""])
        (context.output_dir / "integrated_report.md").write_text("\n".join(markdown), encoding="utf-8")
        return StageOutcome(status=report["status"], artifacts=["integrated_report.json", "integrated_report.md"], details=report)


def load_configured_adapter(reference: str | None, stage_name: str) -> StageAdapter | None:
    if reference is None:
        return None
    module_name, class_name = reference.split(":", 1)
    try:
        module = importlib.import_module(module_name)
        adapter_type = getattr(module, class_name)
        adapter = adapter_type()
    except (ImportError, AttributeError, TypeError) as exc:
        raise ValueError(f"cannot load adapter for {stage_name} from {reference}: {exc}") from exc
    if not callable(getattr(adapter, "run", None)):
        raise ValueError(f"adapter {reference} for {stage_name} must implement run(context)")
    return adapter


def adapter_sources(adapters: dict[str, StageAdapter]) -> dict[str, str]:
    """Return stable adapter identity strings for cache keys and provenance."""
    sources = {}
    for name, adapter in adapters.items():
        identity = f"{type(adapter).__module__}.{type(adapter).__qualname__}@{getattr(adapter, 'version', 'unknown')}"
        try:
            source = Path(inspect.getsourcefile(type(adapter)) or "").resolve()
            if source.is_file():
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                identity += f"#{digest}"
        except (OSError, TypeError):
            pass
        sources[name] = identity
    return sources


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _is_target_name(name: str) -> bool:
    lower = name.lower()
    return ("target" in lower or "label" in lower or "result" in lower or
            lower == "zone" or lower.startswith("zone_") or lower == "zone_num" or lower == "zone_id")


def _validate_feature_registry(path: Path, fields: list[str]) -> dict:
    try:
        registry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StageBlocked(f"cannot read feature_registry.json: {exc}") from exc
    if not isinstance(registry, dict) or registry.get("registry_version") != 1 or not isinstance(registry.get("features"), list):
        raise StageBlocked("feature_registry.json must declare registry_version=1 and a features list")
    feature_names = [item.get("name") if isinstance(item, dict) else None for item in registry["features"]]
    if any(not isinstance(name, str) or not name.strip() for name in feature_names) or len(set(feature_names)) != len(feature_names):
        raise StageBlocked("feature registry feature names must be non-empty and unique")
    csv_features = set(fields) - {"pitch_uid", "game_pk"}
    if set(feature_names) != csv_features:
        raise StageBlocked(f"feature registry names must match feature columns; registry={sorted(feature_names)}, csv={sorted(csv_features)}")
    required = {"name", "formula", "unit", "joints", "coordinate_frame", "mask_policy", "fit_scope",
                "uses_cross_pitch_reference", "uses_dtw_template", "uses_target", "uses_test_data_for_fit",
                "availability", "depends_on_future_frames", "realtime_claim_allowed"}
    for item in registry["features"]:
        missing = sorted(required - set(item))
        if missing:
            raise StageBlocked(f"feature {item['name']} is missing registry fields: {missing}")
        if item["fit_scope"] != "none" or item["uses_cross_pitch_reference"] or item["uses_dtw_template"]:
            raise StageBlocked(f"feature {item['name']} fits or uses a cohort reference before the game split")
        if item["uses_target"] or item["uses_test_data_for_fit"]:
            raise StageBlocked(f"feature {item['name']} depends on target values or Test data")
        if not isinstance(item["availability"], str) or not item["availability"].strip():
            raise StageBlocked(f"feature {item['name']} must state its information availability boundary")
        if type(item["depends_on_future_frames"]) is not bool or type(item["realtime_claim_allowed"]) is not bool:
            raise StageBlocked(f"feature {item['name']} must state future-frame and real-time eligibility flags")
        if item["depends_on_future_frames"] and item["realtime_claim_allowed"]:
            raise StageBlocked(f"feature {item['name']} depends on future frames and cannot be called real-time eligible")
    return registry
