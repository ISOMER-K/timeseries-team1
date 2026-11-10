"""Resumable, provenance-recording pipeline orchestration."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .adapters import (GameSplitAdapter, InputValidationAdapter, IntegratedReportAdapter,
                       ScopedTargetAdapter,
                       StageAdapter, StageBlocked, StageContext, StageOutcome,
                       UnavailableAdapter, adapter_sources, load_configured_adapter)
from .config import load_config, stage_config
from .schema import (InputSchemaError, extract_scoped_zone_targets, inspect_manifest,
                     read_split_ids, write_scoped_targets)


STAGES = (
    ("input_validation", ()),
    ("preprocessing", ("input_validation",)),
    ("feature_bank", ("preprocessing",)),
    ("split_freeze", ("feature_bank",)),
    ("rq1", ("split_freeze", "feature_bank")),
    ("train_target_access", ("rq1", "split_freeze")),
    ("rq2", ("train_target_access", "rq1", "split_freeze", "feature_bank")),
    ("validation_target_access", ("rq2", "split_freeze")),
    ("rq3_selection", ("validation_target_access", "rq2", "split_freeze", "feature_bank")),
    ("rq3_test_evaluation", ("rq3_selection",)),
    ("integrated_report", ()),
)
DEFAULT_BLOCKERS = {
    "preprocessing": "No preprocessing adapter is connected. The legacy preprocessor assumes right-handed pitchers, fixed 30fps processing, and date-based grouping in some stages; generic use is blocked until an adapter honors the project contract.",
    "feature_bank": "The shared, versioned feature-bank implementation is not present in this checkout.",
    "rq1": "The final RQ1 analysis adapter is not present in this cm checkout; exploratory plots are not treated as the completed RQ1 analysis.",
    "rq2": "The final RQ2 analysis adapter is not present in this cm checkout.",
    "rq3_selection": "The saved RQ3 notebooks and artifacts are not registered as a new-cohort adapter; existing results are read-only and are not replayed.",
    "rq3_test_evaluation": "Test evaluation is disabled by default and no new-cohort Test adapter is connected. Existing E7 Test evaluation is never replayed by this runner.",
}


class PipelineError(RuntimeError):
    """The run directory, cache, or stage contract is invalid."""


@dataclass
class StageResult:
    name: str
    status: str
    message: str = ""
    fingerprint: str = ""
    cache_hit: bool = False
    artifacts: list[str] | None = None
    details: dict[str, Any] | None = None
    started_at: str | None = None
    finished_at: str | None = None
    duration_seconds: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input_file_hashes(paths: list[Path]) -> list[dict[str, str]]:
    unique = sorted(set(paths), key=lambda item: str(item))
    missing = [str(path) for path in unique if not path.is_file()]
    if missing:
        raise PipelineError(f"stage input file(s) are missing: {missing[:5]}")
    return sorted([{"name": path.name, "sha256": _file_hash(path)} for path in unique],
                  key=lambda item: (item["name"], item["sha256"]))


def _artifact_path(run_root: Path, result: StageResult, artifact_name: str) -> Path:
    if not result.fingerprint or artifact_name not in (result.artifacts or []):
        raise PipelineError(f"required artifact {artifact_name} is absent from {result.name}")
    path = run_root / "cache" / result.name / result.fingerprint / artifact_name
    if not path.is_file():
        raise PipelineError(f"required artifact file does not exist: {path}")
    return path


def _source_fingerprint() -> str:
    package = Path(__file__).resolve().parent
    contents = {path.name: _file_hash(path) for path in sorted(package.glob("*.py"))}
    return _digest(contents)


def _git_commit() -> str | None:
    root = Path(__file__).resolve().parents[1]
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _artifacts_valid(directory: Path, result: dict) -> bool:
    for item in result.get("artifacts", []):
        relative = Path(item)
        if relative.is_absolute() or ".." in relative.parts:
            return False
        path = directory / relative
        if not path.is_file() or _file_hash(path) != result.get("artifact_hashes", {}).get(item):
            return False
    return True


def _hashed_result(directory: Path, result: StageOutcome, fingerprint: str, stage: str) -> dict:
    paths = []
    hashes = {}
    for item in result.artifacts:
        relative = Path(item)
        if relative.is_absolute() or ".." in relative.parts:
            raise PipelineError(f"{stage} artifact must be a relative path inside its stage output: {item}")
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file():
            raise PipelineError(f"{stage} did not create its declared artifact: {item}")
        paths.append(relative.as_posix())
        hashes[relative.as_posix()] = _file_hash(path)
    return {"name": stage, "status": result.status, "message": result.message,
            "fingerprint": fingerprint, "artifacts": paths, "artifact_hashes": hashes,
            "details": result.details or {}, "finished_at": datetime.now(timezone.utc).isoformat()}


def _validation_summary(validation: dict) -> dict:
    return {"manifest_path": validation["manifest_path"], "input_root": validation["input_root"],
            "rows_in_manifest": validation["rows_in_manifest"], "rows_selected": validation["rows_selected"],
            "fields": validation["fields"], "group_identity": validation["group_identity"],
            "input_hashes": validation["input_hashes"]}


def _allowed_upstream_inputs(stage_name: str, results: dict[str, StageResult], run_root: Path) -> list[Path]:
    """Apply split-specific file grants to modeling adapters."""
    if stage_name == "integrated_report":
        return []
    artifacts: list[Path] = []
    for name, result in results.items():
        if result.status != "success" or not result.artifacts:
            continue
        base = run_root / "cache" / name / result.fingerprint
        for item in result.artifacts:
            path = base / item
            file_name = path.name
            split_registry = name == "split_freeze" and file_name == "feature_registry.json"
            if stage_name == "preprocessing":
                allowed = name == "input_validation" and file_name == "preprocessing_manifest.csv"
            elif stage_name == "feature_bank":
                if name == "input_validation":
                    allowed = file_name in {"pitch_identity.csv", "pre_pitch_context.csv"}
                elif name == "preprocessing":
                    allowed = path.suffix.lower() in {".npz", ".npy"}
                    if path.suffix.lower() == ".csv":
                        fields, _ = _read_csv_header(path)
                        unsafe = [field for field in fields if _is_target_field(field)]
                        if unsafe:
                            raise StageBlocked(f"preprocessing artifact {file_name} contains target columns: {unsafe}")
                        allowed = True
                else:
                    allowed = False
            elif stage_name == "rq1":
                # RQ1's primary description is label-free and may summarize the
                # frozen full cohort. RQ3 candidate decisions informed by RQ1
                # must still be recomputed on Train games/folds; no RQ1 output
                # is granted to the RQ3 adapter below.
                allowed = file_name in {
                    "train_features.csv", "validation_features.csv", "test_features.csv",
                    "train_ids.csv", "validation_ids.csv", "test_ids.csv", "split_lock.json",
                } or split_registry
            elif stage_name == "train_target_access":
                allowed = file_name == "train_ids.csv"
            elif stage_name == "rq2":
                allowed = file_name in {"train_targets.csv", "train_features.csv", "train_ids.csv"} or split_registry
            elif stage_name == "validation_target_access":
                allowed = file_name == "validation_ids.csv"
            elif stage_name == "rq3_selection":
                allowed = file_name in {"train_targets.csv", "validation_targets.csv", "train_features.csv",
                                        "validation_features.csv"} or split_registry
            elif stage_name == "rq3_test_evaluation":
                allowed = file_name in {"test_manifest.csv", "test_features.csv", "test_ids.csv"} or split_registry
            else:
                allowed = True
            if allowed:
                artifacts.append(path)
    return artifacts


def _read_csv_header(path: Path) -> tuple[list[str], list[dict]]:
    import csv
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), []


def _is_target_field(name: str) -> bool:
    lower = name.lower()
    return ("target" in lower or "label" in lower or "result" in lower or
            lower == "zone" or lower.startswith("zone_") or lower in {"zone_num", "zone_id"})


def _validate_adapter_audit(stage_name: str, details: dict) -> None:
    if stage_name == "rq1":
        if details.get("data_scope") not in {"all_cohort_pose", "train"}:
            raise StageBlocked("RQ1 adapter must record data_scope='all_cohort_pose' or 'train'")
        if details.get("target_accessed") is not False:
            raise StageBlocked("RQ1 is descriptive and must explicitly record target_accessed=false")
        if details.get("rq3_candidate_scope") not in {"train", "training_folds", "not_used"}:
            raise StageBlocked("RQ1-informed RQ3 candidates must be recomputed on Train/folds or marked not_used")
    if stage_name == "rq2" and details.get("target_scope") != "train":
        raise StageBlocked("RQ2 adapter must record target_scope='train'")
    if stage_name == "rq3_selection":
        if details.get("selection_scope") != "train_validation":
            raise StageBlocked("RQ3 selection adapter must record selection_scope='train_validation'")
        if details.get("feature_selection_fit_scope") not in {"train", "training_folds"}:
            raise StageBlocked("RQ3 feature selection must be fit within Train/fold only")
        if details.get("learned_transform_fit_scope") not in {"train", "training_folds"}:
            raise StageBlocked("RQ3 learned transforms and feature selection must be fit within Train/fold only")
        if details.get("dtw_template_fit_scope") not in {"train", "training_folds", "not_used"}:
            raise StageBlocked("RQ3 DTW templates must be Train/fold-only, or marked not_used")
        if details.get("test_accessed") is not False:
            raise StageBlocked("RQ3 selection must explicitly record test_accessed=false")
    if stage_name == "rq3_test_evaluation":
        if details.get("model_fit_scope") not in {"train", "train_validation"}:
            raise StageBlocked("Test evaluator must record a permitted Train or Train+Validation model fit scope")
        if details.get("learned_transform_fit_scope") not in {"train", "training_folds"}:
            raise StageBlocked("Test evaluator must record Train/fold-only learned transform fitting")
        if details.get("feature_selection_fit_scope") not in {"train", "training_folds"}:
            raise StageBlocked("Test evaluator must record Train/fold-only feature selection")
        if details.get("dtw_template_fit_scope") not in {"train", "training_folds", "not_used"}:
            raise StageBlocked("Test evaluator must record Train/fold-only DTW template fitting or not_used")
        if details.get("test_accessed_after_freeze") is not True:
            raise StageBlocked("Test evaluator must record that Test was opened only after freeze and authorization")
        if details.get("existing_test_predictions_reused") is not False:
            raise StageBlocked("existing Test predictions cannot be replayed as a new evaluation")


def _check_test_access(config: dict, config_path: Path) -> dict:
    evaluation = config["evaluation"]
    if not evaluation["enabled"]:
        raise StageBlocked("evaluation.enabled is false; Test targets remain inaccessible")
    if not evaluation["protocol_frozen"] or not evaluation["selection_frozen"]:
        raise StageBlocked("the evaluation protocol and model selection must both be frozen before Test access")
    record = evaluation["authorization_record"]
    if record is None:
        raise StageBlocked("evaluation.authorization_record is required before Test access")
    record_path = Path(record).expanduser()
    if not record_path.is_absolute():
        record_path = config_path.parent / record_path
    if not record_path.is_file():
        raise StageBlocked(f"evaluation authorization record not found: {record_path}")
    try:
        payload = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StageBlocked(f"cannot read evaluation authorization record: {exc}") from exc
    if payload.get("protocol_frozen") is not True or payload.get("selection_frozen") is not True or payload.get("test_access_authorized") is not True:
        raise StageBlocked("authorization record must explicitly confirm frozen protocol, frozen selection, and Test access")
    if not isinstance(payload.get("record_id"), str) or not payload["record_id"].strip():
        raise StageBlocked("authorization record must include a non-empty record_id")
    return {"path": str(record_path.resolve()), "sha256": _file_hash(record_path), "record_id": payload["record_id"]}


def _prepare_run_directory(output: Path, resume: bool) -> None:
    marker = output / ".timeseries_pipeline_run.json"
    if not output.exists():
        if resume:
            raise PipelineError("--resume requires an initialized run directory")
        output.mkdir(parents=True)
        _atomic_json(marker, {"created_at": datetime.now(timezone.utc).isoformat(), "format_version": 1})
        return
    if not output.is_dir():
        raise PipelineError(f"output path is not a directory: {output}")
    contents = list(output.iterdir())
    if not contents:
        if resume:
            raise PipelineError("--resume requires an initialized run directory")
        _atomic_json(marker, {"created_at": datetime.now(timezone.utc).isoformat(), "format_version": 1})
        return
    if not resume or not marker.is_file():
        raise PipelineError("output must be new/empty; use --resume only for a directory initialized by this pipeline")


def _record_input_failure(output: Path, attempt_id: str, input_manifest: Path, config_path: Path,
                          config: dict, exc: InputSchemaError, code_fingerprint: str) -> dict:
    attempt_dir = output / "attempts" / attempt_id
    attempt_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    provenance = {
        "attempt_id": attempt_id, "started_at": now, "completed_at": now,
        "input_manifest": str(input_manifest),
        "input_manifest_sha256": _file_hash(input_manifest) if input_manifest.is_file() else None,
        "config_path": str(config_path), "config_sha256": _file_hash(config_path), "config": config,
        "code_fingerprint": code_fingerprint, "git_commit": _git_commit(),
        "python": sys.version, "platform": platform.platform(), "adapters": {},
    }
    results: dict[str, StageResult] = {
        "input_validation": StageResult("input_validation", "failed", str(exc),
                                         started_at=now, finished_at=now, duration_seconds=0.0)
    }
    for name, _ in STAGES[1:-1]:
        results[name] = StageResult(name, "blocked", "prerequisite input_validation failed",
                                    started_at=now, finished_at=now, duration_seconds=0.0)
    report = {
        "status": "completed_with_blockers", "report_is_analysis_success": False,
        "blocked_or_failed_stages": [name for name, result in results.items() if result.status in {"blocked", "failed"}],
        "data_preflight_blockers": [f"input validation failed: {exc}"],
        "stages": {name: result.to_dict() for name, result in results.items()},
        "integrity": {"existing_test_rerun_automated": False, "test_targets_opened": False},
    }
    report_path = attempt_dir / "integrated_report.json"
    _atomic_json(report_path, report)
    (attempt_dir / "integrated_report.md").write_text(
        "# Integrated Pipeline Report\n\n**Status:** `completed_with_blockers`\n\n"
        "## Input validation failure\n\n- " + str(exc).replace("\n", " ") +
        "\n\nDownstream stages were blocked. No Test targets were opened.\n", encoding="utf-8")
    results["integrated_report"] = StageResult("integrated_report", "completed_with_blockers",
                                               "input validation failed; see integrated_report.json",
                                               artifacts=["integrated_report.json", "integrated_report.md"], details=report,
                                               started_at=now, finished_at=now, duration_seconds=0.0)
    summary = {"attempt_id": attempt_id, "completed_at": now, "overall_status": "completed_with_blockers",
               "stages": {name: result.to_dict() for name, result in results.items()}}
    _atomic_json(attempt_dir / "provenance.json", provenance)
    _atomic_json(attempt_dir / "stage_status.json", summary["stages"])
    _atomic_json(attempt_dir / "attempt.json", {**provenance, **summary})
    _atomic_json(output / "current_attempt.json", {"attempt_id": attempt_id, "path": str(attempt_dir.relative_to(output))})
    _atomic_json(output / "latest_status.json", {"attempt_id": attempt_id, "overall_status": summary["overall_status"],
                  "attempt_path": str(attempt_dir.relative_to(output)), "stages": summary["stages"]})
    log_path = output / "run.log"
    for result in results.values():
        _log(log_path, result)
    return summary


def _adapter_map(config: dict) -> dict[str, StageAdapter]:
    adapters: dict[str, StageAdapter] = {
        "input_validation": InputValidationAdapter(),
        "split_freeze": GameSplitAdapter(),
        "train_target_access": ScopedTargetAdapter("train"),
        "validation_target_access": ScopedTargetAdapter("validation"),
        "integrated_report": IntegratedReportAdapter(),
    }
    refs = {
        "preprocessing": "preprocessing", "feature_bank": "feature_bank", "rq1": "rq1",
        "rq2": "rq2", "rq3_selection": "rq3_selection", "rq3_test_evaluation": "rq3_test_evaluation",
    }
    for stage, key in refs.items():
        adapter = load_configured_adapter(config["adapters"][key], stage)
        if adapter is None:
            adapters[stage] = UnavailableAdapter(stage, DEFAULT_BLOCKERS[stage])
        else:
            adapters[stage] = adapter
    return adapters


def run_pipeline(input_source: str | Path, config_source: str | Path | None, output_source: str | Path,
                 *, resume: bool = False, dry_run: bool = False,
                 adapters: dict[str, StageAdapter] | None = None) -> dict:
    input_manifest, input_root = _resolve_input(input_source)
    config, config_path = load_config(config_source)
    output = Path(output_source).expanduser().resolve()
    if output == input_root or output in input_root.parents or input_root in output.parents:
        raise PipelineError("input and output directory trees must not overlap")
    if dry_run:
        validation = inspect_manifest(input_manifest, config["cohort"])
        unresolved = []
        if config["split"]["train"] is None:
            unresolved.append("game split ratios and seed")
        unconnected = sorted(name for name, reference in config["adapters"].items() if reference is None)
        return {"dry_run": True, "manifest": str(input_manifest), "rows_selected": validation["rows_selected"],
                "group_identity": validation["group_identity"],
                "unresolved_settings": unresolved,
                "unconnected_adapters": unconnected,
                "stages": [{"name": name, "dependencies": list(dependencies)} for name, dependencies in STAGES]}

    _prepare_run_directory(output, resume)
    attempt_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
    attempt_dir = output / "attempts" / attempt_id
    attempt_dir.mkdir(parents=True)
    source_fingerprint = _source_fingerprint()
    try:
        validation = inspect_manifest(input_manifest, config["cohort"])
    except InputSchemaError as exc:
        return _record_input_failure(output, attempt_id, input_manifest, config_path, config, exc, source_fingerprint)
    adapter_map = adapters or _adapter_map(config)
    provenance = {
        "attempt_id": attempt_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "input_manifest": str(input_manifest),
        "input_hashes": validation["input_hashes"],
        "config_path": str(config_path),
        "config_sha256": _file_hash(config_path),
        "config": config,
        "code_fingerprint": source_fingerprint,
        "git_commit": _git_commit(),
        "python": sys.version,
        "platform": platform.platform(),
        "adapters": adapter_sources(adapter_map),
    }
    _atomic_json(attempt_dir / "provenance.json", provenance)
    _atomic_json(output / "current_attempt.json", {"attempt_id": attempt_id, "path": str(attempt_dir.relative_to(output))})
    log_path = output / "run.log"
    results: dict[str, StageResult] = {}
    results_path = attempt_dir / "stage_status.json"

    def write_status() -> None:
        _atomic_json(results_path, {name: result.to_dict() for name, result in results.items()})

    for stage_name, dependencies in STAGES:
        started = datetime.now(timezone.utc).isoformat()
        start_clock = time.monotonic()
        work_dir: Path | None = None
        if stage_name != "integrated_report":
            failed = [dep for dep in dependencies if results.get(dep) is None or results[dep].status != "success"]
            if failed:
                result = StageResult(stage_name, "blocked", f"prerequisite stage did not succeed: {', '.join(failed)}",
                                     started_at=started, finished_at=datetime.now(timezone.utc).isoformat(),
                                     duration_seconds=time.monotonic() - start_clock)
                results[stage_name] = result
                _log(log_path, result)
                write_status()
                continue
        try:
            authorization = None
            scoped_targets = None
            if stage_name == "train_target_access" and isinstance(adapter_map["rq2"], UnavailableAdapter):
                raise StageBlocked("RQ2 adapter is not connected; Train target cells were not opened")
            if stage_name == "validation_target_access" and isinstance(adapter_map["rq3_selection"], UnavailableAdapter):
                raise StageBlocked("RQ3 selection adapter is not connected; Validation target cells were not opened")
            if stage_name == "rq3_test_evaluation":
                authorization = _check_test_access(config, config_path)
                if isinstance(adapter_map[stage_name], UnavailableAdapter):
                    raise StageBlocked(DEFAULT_BLOCKERS[stage_name])

            allowed = _allowed_upstream_inputs(stage_name, results, output)
            if stage_name == "input_validation":
                allowed = [input_manifest]
            elif stage_name == "preprocessing":
                allowed = [input_manifest]
            elif stage_name == "split_freeze":
                allowed = [path for path in allowed if path.name in {"features.csv", "feature_registry.json"}]

            if stage_name in {"train_target_access", "validation_target_access", "rq3_test_evaluation"}:
                split_name = {"train_target_access": "train", "validation_target_access": "validation",
                              "rq3_test_evaluation": "test"}[stage_name]
                ids_name = f"{split_name}_ids.csv"
                ids_paths = [path for path in allowed if path.name == ids_name]
                if len(ids_paths) != 1:
                    raise StageBlocked(f"target access requires the frozen {ids_name}")
                try:
                    scoped_targets = extract_scoped_zone_targets(input_manifest, read_split_ids(ids_paths[0]))
                except InputSchemaError as exc:
                    raise StageBlocked(str(exc)) from exc

            upstream_signature = {dep: results[dep].status for dep in dependencies if dep in results}
            if stage_name == "input_validation":
                input_signature = validation["input_hashes"]
            elif stage_name == "preprocessing":
                input_signature = {
                    "safe_manifest": _file_hash(_artifact_path(output, results["input_validation"], "preprocessing_manifest.csv")),
                    "keypoint_hashes": {key: value for key, value in validation["input_hashes"].items() if key != "manifest"},
                }
            elif stage_name == "split_freeze":
                safe_identity = [{key: row.get(key, "") for key in (
                    "video_id", "pitch_uid", "game_pk", "pitcher", "pitcher_id", "pitcher_mlbam_id",
                    "date", "season", "pitch", "pitch_type", "fps")}
                    for row in validation["selected_rows"]]
                input_signature = {"identity": _digest(safe_identity), "files": _input_file_hashes(allowed)}
            elif stage_name == "integrated_report":
                input_signature = {"attempt_id": attempt_id,
                                   "stage_statuses": {name: result.status for name, result in results.items()}}
            elif scoped_targets is not None:
                input_signature = {"scoped_target_values": _digest(scoped_targets),
                                   "authorization": authorization}
                if stage_name == "rq3_test_evaluation":
                    input_signature["test_inputs"] = _input_file_hashes(allowed)
            else:
                input_signature = _input_file_hashes(allowed)

            fingerprint = _digest({
                "stage": stage_name, "input": input_signature,
                "config": stage_config(config, stage_name),
                "upstream_status": upstream_signature,
                "adapter": adapter_sources({stage_name: adapter_map[stage_name]}),
                "pipeline_code": source_fingerprint,
            })
            cache_dir = output / "cache" / stage_name / fingerprint
            cached_result_path = cache_dir / "result.json"
            if resume and cached_result_path.is_file():
                cached = json.loads(cached_result_path.read_text(encoding="utf-8"))
                if cached.get("status") == "success" and _artifacts_valid(cache_dir, cached):
                    result = StageResult(stage_name, "success", cached.get("message", "reused valid cache"), fingerprint,
                                         True, cached.get("artifacts", []), cached.get("details", {}), started,
                                         datetime.now(timezone.utc).isoformat(), time.monotonic() - start_clock)
                    results[stage_name] = result
                    _log(log_path, result)
                    write_status()
                    continue
            work_dir = cache_dir / "work"
            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.mkdir(parents=True, exist_ok=True)

            if stage_name == "preprocessing":
                validation_result = results["input_validation"]
                stage_input_manifest = _artifact_path(output, validation_result, "preprocessing_manifest.csv")
                allowed = [stage_input_manifest] + [Path(row["_resolved_keypoint_file"])
                                                      for row in validation["selected_rows"]]
                validation_access = {"selected_rows": [
                    {key: row.get(key, "") for key in (
                        "video_id", "pitch_uid", "game_pk", "pitcher", "pitcher_id", "pitcher_mlbam_id",
                        "date", "season", "pitch", "pitch_type", "fps", "status", "_resolved_keypoint_file")}
                    for row in validation["selected_rows"]], "rows_selected": validation["rows_selected"]}
            elif stage_name in {"train_target_access", "validation_target_access"}:
                stage_input_manifest = input_manifest
                validation_access = {"scoped_targets": scoped_targets}
            elif stage_name == "rq3_test_evaluation":
                stage_input_manifest = None
                write_scoped_targets(work_dir / "test_targets.csv", scoped_targets)
                allowed = [*allowed, work_dir / "test_targets.csv"]
                validation_access = {"authorization": authorization, "scoped_target_audit": {
                    key: value for key, value in scoped_targets.items() if key != "records"}}
            elif stage_name in {"input_validation", "split_freeze"}:
                stage_input_manifest = input_manifest if stage_name == "input_validation" else None
                validation_access = validation
            else:
                stage_input_manifest = None
                validation_access = _validation_summary(validation)

            if stage_name == "integrated_report":
                upstream_context = {name: result.to_dict() for name, result in results.items()}
            else:
                upstream_context = {
                    name: {"status": result.status, "fingerprint": result.fingerprint,
                           "artifacts": result.artifacts or []}
                    for name, result in results.items()
                }
            context = StageContext(stage_name, stage_input_manifest,
                                   input_root if stage_name == "input_validation" else None, work_dir, config,
                                   stage_config(config, stage_name), validation_access, upstream_context,
                                   allowed, attempt_id)
            outcome = adapter_map[stage_name].run(context)
            _validate_adapter_audit(stage_name, outcome.details)
            if stage_name == "rq3_test_evaluation":
                if "test_targets.csv" not in outcome.artifacts:
                    outcome.artifacts.append("test_targets.csv")
                outcome.details["test_access_audit"] = {
                    "record_id": authorization["record_id"],
                    "authorization_record_sha256": authorization["sha256"],
                    "protocol_frozen": True, "selection_frozen": True,
                    "test_access_authorized": True,
                    "scope_pitch_count": scoped_targets["pitch_count"],
                }
            if outcome.status not in {"success", "completed_with_blockers"}:
                raise PipelineError(f"adapter returned unsupported status {outcome.status!r}")
            if outcome.status == "success":
                cache_dir.mkdir(parents=True, exist_ok=True)
                # Keep adapter output below the stable fingerprint directory.
                for child in list(work_dir.iterdir()):
                    shutil.move(str(child), str(cache_dir / child.name))
                work_dir.rmdir()
                record = _hashed_result(cache_dir, outcome, fingerprint, stage_name)
                _atomic_json(cached_result_path, record)
                result = StageResult(stage_name, "success", outcome.message, fingerprint, False,
                                     record["artifacts"], outcome.details, started,
                                     datetime.now(timezone.utc).isoformat(), time.monotonic() - start_clock)
            else:
                # The reporting stage may truthfully report that upstream work is blocked.
                record = _hashed_result(work_dir, outcome, fingerprint, stage_name)
                result = StageResult(stage_name, outcome.status, outcome.message, fingerprint, False,
                                     outcome.artifacts, outcome.details, started,
                                     datetime.now(timezone.utc).isoformat(), time.monotonic() - start_clock)
                if stage_name == "integrated_report":
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    for child in list(work_dir.iterdir()):
                        shutil.move(str(child), str(cache_dir / child.name))
                    work_dir.rmdir()
                    _atomic_json(cached_result_path, record)
            results[stage_name] = result
        except StageBlocked as exc:
            if work_dir is not None and work_dir.exists():
                shutil.rmtree(work_dir)
            result = StageResult(stage_name, "blocked", str(exc), started_at=started,
                                 finished_at=datetime.now(timezone.utc).isoformat(), duration_seconds=time.monotonic() - start_clock)
            results[stage_name] = result
        except Exception as exc:
            if work_dir is not None and work_dir.exists():
                shutil.rmtree(work_dir)
            result = StageResult(stage_name, "failed", f"{type(exc).__name__}: {exc}", started_at=started,
                                 finished_at=datetime.now(timezone.utc).isoformat(), duration_seconds=time.monotonic() - start_clock)
            results[stage_name] = result
        _log(log_path, result)
        write_status()

    completed = datetime.now(timezone.utc).isoformat()
    overall = "success" if all(r.status == "success" for name, r in results.items() if name != "integrated_report") else "completed_with_blockers"
    attempt_summary = {"attempt_id": attempt_id, "completed_at": completed, "overall_status": overall,
                       "stages": {name: result.to_dict() for name, result in results.items()}}
    _atomic_json(attempt_dir / "attempt.json", {**provenance, **attempt_summary})
    _atomic_json(output / "latest_status.json", {"attempt_id": attempt_id, "overall_status": overall,
                  "attempt_path": str(attempt_dir.relative_to(output)), "stages": attempt_summary["stages"]})
    return attempt_summary


def _resolve_input(source: str | Path) -> tuple[Path, Path]:
    from .schema import resolve_manifest
    return resolve_manifest(source)


def _log(path: Path, result: StageResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"{result.finished_at} {result.name} {result.status}: {result.message}\n")
