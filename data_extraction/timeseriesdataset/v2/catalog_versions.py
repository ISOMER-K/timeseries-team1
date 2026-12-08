"""Versioned, rollback-safe replacement of a related set of catalog Parquets."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import uuid
from typing import Callable, Mapping


CURRENT_FILE = "catalog_versions/CURRENT.json"
JOURNAL_FILE = ".catalog_transaction.json"


def _read_current(root: Path) -> str | None:
    try:
        value = json.loads((root / CURRENT_FILE).read_text(encoding="utf-8"))
        generation = str(value.get("generation") or "")
        if generation and "/" not in generation and "\\" not in generation and generation not in {".", ".."}:
            return generation
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return None


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _copy_catalog_tree(source_root: Path, target_root: Path) -> None:
    for child in ("catalog", "qc"):
        source = source_root / child
        if not source.is_dir():
            continue
        for source_path in source.rglob("*"):
            if not source_path.is_file():
                continue
            relative = source_path.relative_to(source_root)
            _link_or_copy(source_path, target_root / relative)


def _safe_relative(value: str) -> Path:
    parsed = PurePosixPath(value)
    if parsed.is_absolute() or not parsed.parts or parsed.parts[0] not in {"catalog", "qc"}:
        raise ValueError(f"Catalog transaction path must be under catalog/ or qc/: {value}")
    if any(part in {"", ".", ".."} for part in parsed.parts):
        raise ValueError(f"Invalid catalog transaction path: {value}")
    return Path(*parsed.parts)


def recover_catalog_transaction(dataset_root: str | Path) -> bool:
    """Repair canonical catalog paths after an interrupted multi-file commit."""
    root = Path(dataset_root)
    journal_path = root / JOURNAL_FILE
    if not journal_path.is_file():
        return False
    try:
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        generation = str(journal["generation"])
        if "/" in generation or "\\" in generation or generation in {".", ".."}:
            raise ValueError("invalid generation id in catalog transaction journal")
        version_root = root / "catalog_versions" / generation
        current_generation = _read_current(root)
        committed = current_generation == generation
        for row in journal["files"]:
            relative = _safe_relative(str(row["path"]))
            target = root / relative
            if committed:
                source = version_root / relative
                if not source.is_file():
                    raise FileNotFoundError(f"Active catalog version is missing {relative}")
                restore = source
            elif row.get("had_original"):
                restore = version_root / "previous" / relative
                if not restore.is_file():
                    raise FileNotFoundError(f"Catalog rollback snapshot is missing {relative}")
            else:
                target.unlink(missing_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f".{target.name}.recover-{uuid.uuid4().hex}.tmp")
            try:
                shutil.copy2(restore, temporary)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        journal_path.unlink(missing_ok=True)
        return True
    except Exception as exc:
        raise RuntimeError(f"Could not recover catalog transaction under {root}: {exc}") from exc


def recover_for_catalog_path(path: str | Path) -> bool:
    """Run recovery before reading a canonical catalog table, if a journal exists."""
    candidate = Path(path)
    if candidate.parent.name not in {"catalog", "qc"}:
        return False
    if candidate.parent.parent.name == "catalog_versions":
        return False
    return recover_catalog_transaction(candidate.parent.parent)


def resolve_catalog_read_path(path: str | Path) -> Path:
    """Resolve a compatibility catalog path through CURRENT.json when present.

    Canonical catalog/ and qc/ paths remain available for older tooling, but
    readers in this package follow the immutable generation selected by the
    atomic CURRENT pointer. Recovery runs first so an interrupted replacement
    cannot expose a mixed compatibility-path set to older readers.
    """
    candidate = Path(path)
    if candidate.parent.name not in {"catalog", "qc"} or candidate.parent.parent.name == "catalog_versions":
        return candidate
    root = candidate.parent.parent
    recover_catalog_transaction(root)
    generation = _read_current(root)
    if generation is None:
        return candidate
    version_root = root / "catalog_versions" / generation
    if not version_root.is_dir():
        raise RuntimeError(f"CURRENT.json points to missing catalog generation: {generation}")
    version_path = version_root / candidate.relative_to(root)
    if not version_path.is_file():
        raise FileNotFoundError(f"Active catalog generation {generation} is missing {candidate.relative_to(root)}")
    return version_path


def active_catalog_root(dataset_root: str | Path) -> Path:
    """Return the immutable root selected by CURRENT.json, or the legacy root."""
    root = Path(dataset_root)
    if root.parent.name == "catalog_versions":
        return root
    recover_catalog_transaction(root)
    generation = _read_current(root)
    if generation is None:
        return root
    version_root = root / "catalog_versions" / generation
    if not version_root.is_dir():
        raise RuntimeError(f"CURRENT.json points to missing catalog generation: {generation}")
    return version_root


def commit_catalog_outputs(
    dataset_root: str | Path,
    outputs: Mapping[str, str | Path],
    *,
    _replace_target: Callable[[Path, Path], None] | None = None,
    _verify_snapshot: bool = True,
) -> dict[str, object]:
    """Publish staged tables as one version and restore the prior set on errors.

    Immutable generations use hard links for unchanged Parquets to avoid duplicating
    large catalog files. A single atomic CURRENT.json update marks the committed
    generation. The journal allows the next read to finish or roll back a commit
    interrupted between individual compatibility-path replacements.
    """
    root = Path(dataset_root)
    root.mkdir(parents=True, exist_ok=True)
    recover_catalog_transaction(root)
    replace_target = _replace_target or os.replace
    normalized: dict[Path, Path] = {}
    for raw_relative, raw_source in outputs.items():
        relative = _safe_relative(str(raw_relative))
        source = Path(raw_source)
        if not source.is_file():
            raise FileNotFoundError(f"Staged catalog output is missing: {source}")
        normalized[relative] = source
    if not normalized:
        raise ValueError("A catalog generation must contain at least one output")

    versions_root = root / "catalog_versions"
    versions_root.mkdir(parents=True, exist_ok=True)
    generation = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid.uuid4().hex[:8]
    staging = versions_root / f".{generation}.tmp"
    version_root = versions_root / generation
    current_generation = _read_current(root)
    base_root = versions_root / current_generation if current_generation else root
    try:
        _copy_catalog_tree(base_root, staging)
        previous_root = staging / "previous"
        file_journal = []
        for relative, source in normalized.items():
            staged_version_path = staging / relative
            staged_version_path.parent.mkdir(parents=True, exist_ok=True)
            # Existing snapshot files may be hard links to the current version;
            # unlink first so copying new bytes cannot mutate an older generation.
            staged_version_path.unlink(missing_ok=True)
            shutil.copy2(source, staged_version_path)
            current_path = root / relative
            existed = current_path.is_file()
            file_journal.append({"path": relative.as_posix(), "had_original": existed})
            if existed:
                _link_or_copy(current_path, previous_root / relative)
        (staging / "manifest.json").write_text(json.dumps({
            "generation": generation,
            "parent_generation": current_generation,
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "files": [relative.as_posix() for relative in sorted(normalized)],
        }, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")

        snapshot_tables = [
            *(f"catalog/{name}.parquet" for name in (
                "pitches", "video_assets", "labels", "pitch_physics", "venues", "joins"
            )),
            "qc/review_queue.parquet",
        ]
        snapshot_complete = all((staging / relative).is_file() for relative in snapshot_tables)
        snapshot_validation = "not_requested"
        if _verify_snapshot and snapshot_complete:
            from .catalog import validate_dataset
            validation = validate_dataset(staging)
            if not validation.get("valid"):
                raise ValueError("Staged catalog generation failed schema/foreign-key validation")
            snapshot_validation = "valid"
        elif _verify_snapshot:
            # Small, direct unit fixtures can contain only the table under test.
            # Production metadata creates all tables and receives full FK validation.
            snapshot_validation = "incomplete_catalog_fixture"

        os.replace(staging, version_root)
        journal = {"generation": generation, "parent_generation": current_generation, "files": file_journal}
        _write_json_atomic(root / JOURNAL_FILE, journal)
        try:
            for relative in normalized:
                source = version_root / relative
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(f".{target.name}.commit-{generation}.tmp")
                try:
                    _link_or_copy(source, temporary)
                    replace_target(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
            _write_json_atomic(root / CURRENT_FILE, {
                "generation": generation,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            })
        except Exception:
            recover_catalog_transaction(root)
            raise
        (root / JOURNAL_FILE).unlink(missing_ok=True)
        return {"generation": generation, "parent_generation": current_generation,
                "version_path": str(version_root), "table_paths": [path.as_posix() for path in sorted(normalized)],
                "snapshot_validation": snapshot_validation}
    finally:
        shutil.rmtree(staging, ignore_errors=True)

