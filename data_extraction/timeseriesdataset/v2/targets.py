"""Build legacy-compatible video targets exclusively from the v2 catalogs."""
from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit

from .config import DatasetFilters, matches_filters


def _present(value: Any) -> bool:
    return value is not None and str(value).strip().casefold() not in {"", "nan", "none", "null", "<na>"}


def _source_order(value: Any) -> tuple[str, int, str]:
    text = str(value or "")
    match = re.search(r"#row=(\d+)$", text)
    if match:
        return text[:match.start()], int(match.group(1)), text
    return text, -1, text


def _is_http_url(value: Any) -> bool:
    parts = urlsplit(str(value or "").strip())
    return parts.scheme.casefold() in {"http", "https"} and bool(parts.netloc)


def _legacy_pitch_ids(pitches: list[dict[str, Any]]) -> dict[str, str]:
    """Keep the historical play-<playId> ID where that ID is unambiguous."""
    by_play: dict[str, list[dict[str, Any]]] = {}
    for pitch in pitches:
        play = str(pitch.get("play_id") or "").strip()
        if play:
            by_play.setdefault(play, []).append(pitch)

    ids: dict[str, str] = {}
    used: set[str] = set()
    for play, rows in sorted(by_play.items()):
        rows.sort(key=lambda row: (_source_order(row.get("source_row_id")), str(row["pitch_uid"])))
        for index, row in enumerate(rows):
            video_id = "play-" + play
            if index:
                evidence = f"{row.get('game_pk') or row.get('game_date') or 'unknown'}:{row.get('pitcher_mlbam_id') or ''}"
                video_id += "-g" + hashlib.sha1(evidence.encode("utf-8")).hexdigest()[:10]
            if video_id in used:
                suffix = hashlib.sha1(str(row["pitch_uid"]).encode("utf-8")).hexdigest()[:10]
                video_id += "-p" + suffix
            used.add(video_id)
            ids[str(row["pitch_uid"])] = video_id
    return ids


def build_catalog_extraction_targets(
    pitches: Iterable[Mapping[str, Any]],
    video_assets: Iterable[Mapping[str, Any]],
    filters: DatasetFilters | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select pitch rows once, then include every catalog video asset for them.

    This function deliberately never reads Picklebot or applies a second video-level
    sample cap. `sample_limit` is interpreted as a pitch cap using the same stable
    `pitch_uid` hash as metadata catalog creation.
    """
    filters = filters or DatasetFilters()
    matched = []
    all_pitch_uids: set[str] = set()
    for source_pitch in pitches:
        pitch = dict(source_pitch)
        if pitch.get("pitch_uid"):
            all_pitch_uids.add(str(pitch["pitch_uid"]))
        if pitch.get("pitch_uid") and matches_filters(pitch, filters):
            matched.append(pitch)
    # The sample rank is the catalog's authoritative rank; sorting also makes the
    # result independent of Parquet row-group order.
    matched.sort(key=lambda row: str(row["pitch_uid"]))
    if filters.sample_limit is None:
        selected = matched
    else:
        selected = sorted(matched, key=lambda row: (filters.sample_key(str(row["pitch_uid"])), str(row["pitch_uid"])))[:filters.sample_limit]

    selected_by_uid = {str(row["pitch_uid"]): row for row in selected}
    selected_asset_count = 0
    legacy_ids = _legacy_pitch_ids(selected)
    assets_by_uid: dict[str, list[dict[str, Any]]] = {}
    total_assets = orphan_assets = 0
    for source_asset in video_assets:
        asset = dict(source_asset)
        total_assets += 1
        uid = str(asset.get("pitch_uid") or "")
        if uid not in selected_by_uid:
            if uid not in all_pitch_uids:
                orphan_assets += 1
            continue
        selected_asset_count += 1
        assets_by_uid.setdefault(uid, []).append(asset)

    targets: list[dict[str, Any]] = []
    pitches_without_assets = 0
    missing_urls = invalid_urls = 0
    for pitch in sorted(selected, key=lambda row: str(row["pitch_uid"])):
        uid = str(pitch["pitch_uid"])
        assets = sorted(assets_by_uid.get(uid, []), key=lambda row: (_source_order(row.get("source_row_id")), str(row.get("video_asset_id") or "")))
        if not assets:
            pitches_without_assets += 1
            continue
        base_id = legacy_ids.get(uid) or ("pitch-" + uid.removeprefix("pitch-"))
        extractable_ordinal = 0
        for asset in assets:
            url = asset.get("source_url") or asset.get("resolved_url")
            if not _present(url):
                missing_urls += 1
                continue
            if not _is_http_url(url):
                invalid_urls += 1
                continue
            video_id = base_id
            if extractable_ordinal:
                video_id += "-v" + hashlib.sha1(str(url).encode("utf-8")).hexdigest()[:12]
            pitch_type = pitch.get("pitch_type_normalized") or pitch.get("pitch_type_raw")
            row = {
                **pitch,
                "catalog_pitch_uid": uid,
                "catalog_video_asset_id": asset.get("video_asset_id"),
                "video_asset_id": asset.get("video_asset_id"),
                "video_id": video_id,
                "play_id": pitch.get("play_id"),
                "pitcher": pitch.get("pitcher_name_display") or pitch.get("pitcher_name_source") or "",
                "pitcher_id_value": pitch.get("pitcher_mlbam_id") or "",
                "pitch": str(pitch_type).upper() if _present(pitch_type) else "",
                "season": pitch.get("season") or (str(pitch.get("game_date"))[:4] if _present(pitch.get("game_date")) else "unknown"),
                "date": pitch.get("game_date"),
                "video_link": str(url),
                "source_url": str(url),
                "source_row_id": asset.get("source_row_id") or pitch.get("source_row_id"),
                "camera_view": asset.get("camera_view") or "unknown",
                "camera_view_source": asset.get("view_source") or "unknown",
                "group_key": pitch.get("game_pk") or pitch.get("game_date") or "unknown",
                "video_url_valid": True,
            }
            targets.append(row)
            extractable_ordinal += 1

    summary = {
        "catalog_pitch_count": len(matched),
        "selected_pitch_count": len(selected),
        "catalog_video_asset_count": total_assets,
        "selected_catalog_video_asset_count": selected_asset_count,
        "selected_video_asset_count": len(targets),
        "selected_pitch_without_video_count": pitches_without_assets,
        "source_url_missing_count": missing_urls,
        "source_url_invalid_count": invalid_urls,
        "orphan_video_asset_count": orphan_assets,
    }
    return targets, summary
