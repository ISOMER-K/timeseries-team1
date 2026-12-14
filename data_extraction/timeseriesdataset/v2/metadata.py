"""Streaming Picklebot source inspection and stable, evidence-backed identities."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import parse_qsl, urlsplit

from .schemas import require_arrow

REQUIRED_SOURCE_COLUMNS = frozenset({"pitcher", "pitch", "video_link"})


def source_dataset(path: str | Path):
    require_arrow()
    import pyarrow.dataset as ds
    dataset = ds.dataset(str(path), format="parquet")
    missing = REQUIRED_SOURCE_COLUMNS - set(dataset.schema.names)
    if missing:
        raise ValueError(f"Picklebot Parquet {path} is missing required columns {sorted(missing)}; observed={dataset.schema.names}")
    return dataset


def inspect_metadata_schema(paths: Iterable[str | Path]) -> list[dict[str, str]]:
    return [{"source_path": str(path), "column": field.name, "dtype": str(field.type)}
            for path in paths for field in source_dataset(path).schema]


def iter_source_batches(path: str | Path, *, batch_size: int = 4096, columns=None, filter_expression=None):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    yield from source_dataset(path).scanner(columns=columns, filter=filter_expression, batch_size=batch_size).to_batches()


def clean(value: Any):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    if isinstance(value, str):
        value = value.strip()
        if value.casefold() in {"", "none", "nan", "null", "<na>"}:
            return None
    return value


def first(row: Mapping[str, Any], *keys: str):
    for key in keys:
        value = clean(row.get(key))
        if value is not None:
            return value
    return None


def text(value: Any):
    return None if clean(value) is None else str(value).strip()


def integer(value: Any):
    try:
        v = float(value)
        return int(v) if math.isfinite(v) and v.is_integer() else None
    except (ValueError, TypeError, OverflowError):
        return None


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def external_play_id(row: Mapping[str, Any]):
    explicit = text(first(row, "play_id", "playId", "playID"))
    if explicit:
        return explicit, "source_column"
    url = text(first(row, "video_link", "source_url"))
    if url:
        for key, value in parse_qsl(urlsplit(url).query):
            if key.casefold() in {"playid", "play_id"} and value.strip():
                return value.strip(), "url_query"
    return None, "source_missing"


def pitch_identity(row: Mapping[str, Any], source_row_id: str):
    play, play_source = external_play_id(row)
    game = text(first(row, "game_pk", "gamePk", "game_id"))
    ab, number = integer(first(row, "at_bat_number", "atBatNumber")), integer(first(row, "pitch_number", "pitchNumber"))
    url = text(first(row, "video_link", "source_url"))
    if game and play:
        method, components = "game_pk_play_id", [game, play]
    elif game and ab is not None and number is not None:
        method, components = "game_at_bat_pitch_number", [game, ab, number]
    elif url:
        method, components = "url_sha256_fallback", [digest(url)]
    else:
        method, components = "source_row_fallback", [source_row_id]
    evidence = {"method": method, "components": components, "play_id_source": play_source}
    uid = "pitch-" + digest(json.dumps([method, components], sort_keys=True, separators=(",", ":")))
    return uid, play, game, evidence


def throwing_hand(row: Mapping[str, Any]):
    hand = text(first(row, "p_throws", "throwing_hand", "pitcher_hand"))
    if hand:
        hand = hand.upper()
        if hand in {"R", "RIGHT", "RIGHT-HANDED"}:
            return "R"
        if hand in {"L", "LEFT", "LEFT-HANDED"}:
            return "L"
    match = re.search(r"\(\s*([RL])\s*\)\s*$", str(row.get("pitcher") or ""), re.I)
    return match.group(1).upper() if match else None


def download_picklebot_metadata(cache_dir: str | Path, *, timeout: float = 60.0,
                                max_attempts: int = 3) -> tuple[list[Path], str | None]:
    """Download metadata Parquet shards on explicit request, with bounded retries.

    The revision is returned only when the viewer exposes a commit-like value.
    Shards without a trusted revision or digest are downloaded again on each call.
    """
    import time
    from urllib.parse import urlencode
    from urllib.request import Request, urlopen

    if timeout <= 0 or max_attempts < 1:
        raise ValueError("timeout must be positive and max_attempts must be at least one")
    url = "https://datasets-server.huggingface.co/parquet?" + urlencode({"dataset": "hbfreed/Picklebot-2M"})
    def attempt(fn):
        for index in range(max_attempts):
            try:
                return fn()
            except (OSError, ValueError) as exc:
                if index + 1 == max_attempts:
                    raise RuntimeError(f"Picklebot metadata download failed after {max_attempts} attempts: {exc}") from exc
                time.sleep(min(2 ** index, 8))
    def fetch_descriptors():
        with urlopen(Request(url, headers={"User-Agent": "timeseriesdataset-v2"}), timeout=timeout) as response:
            payload = json.load(response)
            info = payload.get("dataset_info") or {}
            candidate = (response.headers.get("X-Repo-Commit") or response.headers.get("X-Revision") or
                         info.get("sha") or info.get("revision") or payload.get("dataset_revision") or payload.get("revision"))
            revision = str(candidate).lower() if candidate and re.fullmatch(r"[0-9a-fA-F]{40,64}", str(candidate)) else None
            return payload.get("parquet_files") or [], revision
    descriptors, revision = attempt(fetch_descriptors)
    if not descriptors:
        raise RuntimeError("Picklebot-2M dataset viewer returned no Parquet metadata shards")
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    result = []
    for item in descriptors:
        source = item.get("url")
        if not source or urlsplit(source).scheme != "https":
            raise ValueError("Picklebot metadata descriptor has a missing or non-HTTPS URL")
        expected_size = int(item.get("size") or 0)
        expected_sha = str(item.get("sha256") or "").lower()
        if expected_sha and not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            raise ValueError("Picklebot metadata descriptor has an invalid SHA-256")
        name = f"{digest(_json_descriptor(item, revision))[:24]}-{Path(str(item.get('filename') or 'shard.parquet')).name}"
        destination = cache / name
        def verified(path):
            if not path.is_file() or (expected_size and path.stat().st_size != expected_size):
                return False
            if expected_sha:
                hasher = hashlib.sha256()
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        hasher.update(chunk)
                return hasher.hexdigest() == expected_sha
            return bool(revision and expected_size)
        if not verified(destination):
            partial = destination.with_suffix(destination.suffix + ".part")
            def download():
                hasher = hashlib.sha256()
                with urlopen(Request(source, headers={"User-Agent": "timeseriesdataset-v2"}), timeout=timeout) as response, partial.open("wb") as handle:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        handle.write(chunk)
                        hasher.update(chunk)
                if expected_size and partial.stat().st_size != expected_size:
                    raise OSError("metadata shard size does not match descriptor")
                if expected_sha and hasher.hexdigest() != expected_sha:
                    raise OSError("metadata shard SHA-256 does not match descriptor")
                partial.replace(destination)
            try:
                attempt(download)
            finally:
                partial.unlink(missing_ok=True)
        result.append(destination)
    return result, revision


def _json_descriptor(item: Mapping[str, Any], revision: str | None) -> str:
    return json.dumps({"revision": revision, "split": item.get("split"), "filename": item.get("filename"),
                       "url": item.get("url"), "size": item.get("size"), "sha256": item.get("sha256")},
                      sort_keys=True, separators=(",", ":"))
