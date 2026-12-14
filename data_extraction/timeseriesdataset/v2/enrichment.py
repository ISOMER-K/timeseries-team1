"""Statcast normalization, safe pitch matching, and cached MLB feed access."""

from __future__ import annotations

from datetime import datetime, timezone
import csv
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .zones import is_valid_statcast_zone

STATCAST_LABEL_FIELDS = {
    "zone": "zone_statcast_raw",
    "plate_x": "plate_x_ft",
    "plate_z": "plate_z_ft",
    "sz_top": "sz_top_ft",
    "sz_bot": "sz_bot_ft",
    "description": "description",
    "type": "type",
    "events": "events",
    "pitch_type": "pitch_type_raw",
    "pitcher": "pitcher_mlbam_id",
    "batter": "batter_mlbam_id",
    "p_throws": "p_throws",
    "stand": "stand",
    "balls": "balls",
    "strikes": "strikes",
    "outs_when_up": "outs_when_up",
    "inning": "inning",
    "inning_topbot": "inning_topbot",
    "at_bat_number": "at_bat_number",
    "pitch_number": "pitch_number",
    "game_pk": "game_pk",
    "game_date": "game_date",
    "game_type": "game_type",
    "home_score": "home_score",
    "away_score": "away_score",
    "on_1b": "on_1b",
    "on_2b": "on_2b",
    "on_3b": "on_3b",
}
STATCAST_PHYSICS_FIELDS = {
    "release_speed": "release_speed_mph",
    "release_spin_rate": "release_spin_rate_rpm",
    "spin_axis": "spin_axis_deg",
    "release_pos_x": "release_pos_x_ft",
    "release_pos_y": "release_pos_y_ft",
    "release_pos_z": "release_pos_z_ft",
    "release_extension": "release_extension_ft",
    "effective_speed": "effective_speed_mph",
    "arm_angle": "arm_angle_deg",
    "vx0": "vx0_ft_s",
    "vy0": "vy0_ft_s",
    "vz0": "vz0_ft_s",
    "ax": "ax_ft_s2",
    "ay": "ay_ft_s2",
    "az": "az_ft_s2",
    "pfx_x": "pfx_x_ft",
    "pfx_z": "pfx_z_ft",
    "api_break_x_arm": "api_break_x_arm_in",
    "api_break_z_with_gravity": "api_break_z_with_gravity_in",
}
PHYSICS_SOURCE_UNITS = {
    "release_speed": "mph", "release_spin_rate": "rpm", "spin_axis": "degrees",
    "release_pos_x": "ft", "release_pos_y": "ft", "release_pos_z": "ft",
    "release_extension": "ft", "effective_speed": "mph", "arm_angle": "degrees",
    "vx0": "ft_per_second", "vy0": "ft_per_second", "vz0": "ft_per_second",
    "ax": "ft_per_second_squared", "ay": "ft_per_second_squared", "az": "ft_per_second_squared",
    "pfx_x": "ft", "pfx_z": "ft",
    "api_break_x_arm": "inches", "api_break_z_with_gravity": "inches",
}
PHYSICS_AVAILABLE_AT = "post_release"


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value or value.casefold() in {"nan", "none", "null", "<na>"}:
            return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _number(value: Any) -> float | None:
    value = _clean(value)
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _integer(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None and number.is_integer() else None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def plate_crossing_reference(game_date: Any) -> str:
    """Return documented plate-crossing basis; unknown dates remain unknown."""
    if game_date is None:
        return "unknown"
    try:
        year = int(str(game_date).strip()[:4])
    except (TypeError, ValueError):
        return "unknown"
    if year <= 2025:
        return "front_of_plate"
    return "middle_of_plate"


def normalize_statcast_record(
    record: Mapping[str, Any],
    *,
    source_record_id: str | None = None,
    game_date: Any = None,
    retrieved_at_utc: str | None = None,
    source_dataset: str = "baseballsavant_statcast",
) -> dict[str, dict[str, Any]]:
    """Separate observed location labels from post-release physics values."""
    source_date = _clean(record.get("game_date")) or _clean(game_date)
    is_statcast = source_dataset in {"baseballsavant_statcast", "statcast"}
    raw_zone_value = _clean(record.get("zone")) if is_statcast else None
    raw_mlb_feed_zone = _clean(record.get("zone")) if source_dataset == "mlb_statsapi_play_by_play" else None
    # Arrow catalog columns store the raw code as text for a stable mixed-source
    # schema; the original typed source value remains in statcast_original_json.
    raw_zone = None if raw_zone_value is None else str(raw_zone_value)
    zone_valid = is_valid_statcast_zone(raw_zone_value)
    plate_x = _number(record.get("plate_x")) if is_statcast else None
    plate_z = _number(record.get("plate_z")) if is_statcast else None
    feed_coordinates = {
        "plate_x_mlb_feed_raw": _number(record.get("plate_x")) if not is_statcast else None,
        "plate_z_mlb_feed_raw": _number(record.get("plate_z")) if not is_statcast else None,
        "sz_top_mlb_feed_raw": _number(record.get("sz_top")) if not is_statcast else None,
        "sz_bot_mlb_feed_raw": _number(record.get("sz_bot")) if not is_statcast else None,
    }
    if raw_zone is not None and not zone_valid:
        zone_status = "invalid"
        label_status = "invalid"
    else:
        zone_status = "observed" if zone_valid else "source_missing"
        label_status = "observed" if zone_valid or (plate_x is not None and plate_z is not None) else "source_missing"

    labels: dict[str, Any] = {
        "zone_statcast_raw": raw_zone,
        "zone_mlb_feed_raw": None if raw_mlb_feed_zone is None else str(raw_mlb_feed_zone),
        **feed_coordinates,
        "plate_x_ft": plate_x,
        "plate_z_ft": plate_z,
        "sz_top_ft": _number(record.get("sz_top")) if is_statcast else None,
        "sz_bot_ft": _number(record.get("sz_bot")) if is_statcast else None,
        "plate_crossing_reference": plate_crossing_reference(source_date) if is_statcast else "unknown",
        "zone_definition_version": f"statcast-zone-{str(source_date)[:4]}" if source_date and is_statcast else "unknown",
        "target_type": "plate_crossing_location",
        "label_source": "statcast" if is_statcast else source_dataset,
        "label_status": label_status,
        "label_join_confidence": None,
        "available_at": "post_release",
        "coordinate_unit": "ft",
        "coordinate_perspective": "catcher_home_plate_crossing" if is_statcast else "unknown",
        "source_dataset": source_dataset,
        "source_record_id": source_record_id,
        "source_version": _clean(record.get("source_version")),
        "retrieved_at_utc": retrieved_at_utc or _clean(record.get("retrieved_at_utc")) or _utc_now(),
        "field_status": label_status,
        "zone_field_status": zone_status if is_statcast else "not_requested",
        "zone_vs_xy_consistency": "not_checked",
        "statcast_original_json" if is_statcast else "mlb_feed_original_json": json.dumps({
            "source_dataset": source_dataset,
            "source_record_id": source_record_id,
            "source_version": _clean(record.get("source_version")),
            "record": dict(record),
        }, sort_keys=True, ensure_ascii=False, default=str),
    }
    for source, target in STATCAST_LABEL_FIELDS.items():
        if target in labels or source not in record:
            continue
        value = _clean(record.get(source))
        if source in {"pitcher", "batter", "game_pk", "at_bat_number", "pitch_number", "balls", "strikes", "outs_when_up", "inning", "home_score", "away_score", "on_1b", "on_2b", "on_3b"}:
            parsed = _integer(value)
            labels[target] = parsed if parsed is not None else value
        elif source == "pitch_type":
            labels[target] = str(value).upper() if value is not None else None
            labels["pitch_type_normalized"] = labels[target]
        else:
            labels[target] = value
    for target in ("plate_x_ft", "plate_z_ft", "sz_top_ft", "sz_bot_ft"):
        labels.setdefault(target, None)
    if labels["plate_x_ft"] is not None and labels["plate_z_ft"] is not None:
        labels["coordinate_status"] = "observed"
    else:
        labels["coordinate_status"] = "source_missing" if is_statcast else "not_requested"
    if labels["zone_statcast_raw"] is not None and not is_valid_statcast_zone(labels["zone_statcast_raw"]):
        labels["review_reasons"] = "invalid_statcast_zone"
    else:
        labels["review_reasons"] = ""

    physics: dict[str, Any] = {
        "pitch_uid": _clean(record.get("pitch_uid")),
        "source_dataset": source_dataset,
        "source_record_id": source_record_id,
        "source_version": _clean(record.get("source_version")),
        "retrieved_at_utc": retrieved_at_utc or _clean(record.get("retrieved_at_utc")) or _utc_now(),
        "available_at": PHYSICS_AVAILABLE_AT,
        "field_status": "observed" if (
            any(_clean(record.get(key)) is not None for key in STATCAST_PHYSICS_FIELDS)
            or _clean(record.get("spin_direction_source")) is not None
        ) else "source_missing",
        "ball_flight_parameter_reference": "statcast_source_definition" if source_dataset == "baseballsavant_statcast" else "unknown",
    }
    for source, target in STATCAST_PHYSICS_FIELDS.items():
        physics[target] = _number(record.get(source))
        physics[f"{target}_source_unit"] = _clean(record.get(f"{source}_unit")) or PHYSICS_SOURCE_UNITS[source]
    physics["spin_direction_source_deg"] = _number(record.get("spin_direction_source"))
    physics["spin_direction_source_deg_source_unit"] = "degrees" if physics["spin_direction_source_deg"] is not None else None
    return {"labels": labels, "pitch_physics": physics}


def _merge_label_records(old: Mapping[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
    """Keep each source's raw fields and prefer verified Statcast target fields."""
    if old.get("label_source") == "statcast" and incoming.get("label_source") != "statcast":
        merged = {**incoming, **old}
    else:
        merged = {**old, **incoming}
    for name in ("zone_mlb_feed_raw", "plate_x_mlb_feed_raw", "plate_z_mlb_feed_raw",
                 "sz_top_mlb_feed_raw", "sz_bot_mlb_feed_raw", "mlb_feed_original_json",
                 "statcast_original_json"):
        if incoming.get(name) is not None:
            merged[name] = incoming[name]
        elif old.get(name) is not None:
            merged[name] = old[name]
    return merged


def _key(value: Any) -> str | None:
    value = _clean(value)
    if value is None:
        return None
    text = str(value).strip()
    # CSV parsers produce integer-looking identifiers as strings while APIs
    # may return JSON integers. Normalize only explicit decimal suffixes.
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def _first(record: Mapping[str, Any], *names: str) -> Any:
    return next((_clean(record.get(name)) for name in names if _clean(record.get(name)) is not None), None)


def _identity(record: Mapping[str, Any]) -> dict[str, Any]:
    return {field: _key(_first(record, *names)) for field, names in {
        "game_pk": ("game_pk", "gamePk"), "play_id": ("play_id", "playId"),
        "pitcher_mlbam_id": ("pitcher_mlbam_id", "pitcher_id", "pitcher"),
        "batter_mlbam_id": ("batter_mlbam_id", "batter_id", "batter"),
        "at_bat_number": ("at_bat_number",), "pitch_number": ("pitch_number",),
        "game_date": ("game_date",), "source_record_id": ("source_record_id",),
    }.items()}


def _crosscheck_mismatches(pitch: Mapping[str, Any], candidate: Mapping[str, Any]) -> list[str]:
    mismatches: list[str] = []
    for pitch_names, source_names, label in (
        (("game_pk", "gamePk"), ("game_pk", "gamePk"), "game_pk"),
        (("play_id", "playId"), ("play_id", "playId"), "play_id"),
        (("pitcher_mlbam_id", "pitcher_id"), ("pitcher", "pitcher_mlbam_id", "pitcher_id"), "pitcher"),
        (("batter_mlbam_id", "batter_id"), ("batter", "batter_mlbam_id", "batter_id"), "batter"),
        (("at_bat_number",), ("at_bat_number",), "at_bat_number"),
        (("pitch_number",), ("pitch_number",), "pitch_number"),
        (("game_date",), ("game_date",), "game_date"),
    ):
        expected = {_key(pitch.get(name)) for name in pitch_names if _clean(pitch.get(name)) is not None}
        observed = {_key(candidate.get(name)) for name in source_names if _clean(candidate.get(name)) is not None}
        if len(expected) > 1 or len(observed) > 1 or (expected and observed and expected != observed):
            mismatches.append(label)
    return mismatches


def _pitch_update_from_record(record: Mapping[str, Any], pitch_uid: str, source_name: str) -> dict[str, Any]:
    """Project verified pre-pitch context while retaining full source evidence."""
    aliases = {
        "play_id": ("play_id", "playId"), "game_pk": ("game_pk", "gamePk"),
        "at_bat_number": ("at_bat_number",), "pitch_number": ("pitch_number",),
        "statsapi_at_bat_index": ("statsapi_at_bat_index",),
        "at_bat_numbering_method": ("at_bat_numbering_method",),
        "play_event_index": ("play_event_index",),
        "game_date": ("game_date",), "pitcher_mlbam_id": ("pitcher_mlbam_id", "pitcher", "pitcher_id"),
        "batter_mlbam_id": ("batter_mlbam_id", "batter", "batter_id"),
        "pitch_type_raw": ("pitch_type_raw", "pitch_type"), "p_throws": ("p_throws",), "stand": ("stand",),
        "balls": ("balls",), "strikes": ("strikes",), "outs_when_up": ("outs_when_up", "outs"),
        "inning": ("inning",), "inning_topbot": ("inning_topbot", "half_inning"),
        "on_1b": ("on_1b",), "on_2b": ("on_2b",), "on_3b": ("on_3b",),
        "home_score": ("home_score",), "away_score": ("away_score",),
        "bat_score": ("bat_score",), "fld_score": ("fld_score",),
        "home_team": ("home_team",), "away_team": ("away_team",),
        "fielder_2_mlbam_id": ("fielder_2_mlbam_id", "fielder_2", "catcher_id"),
        "venue_mlb_id": ("venue_mlb_id", "venue_id", "venueId"),
        "venue_name_source": ("venue_name_source", "venue_name", "venue"),
    }
    numeric = {"at_bat_number", "pitch_number", "statsapi_at_bat_index", "play_event_index",
               "balls", "strikes", "outs_when_up", "inning",
               "on_1b", "on_2b", "on_3b", "home_score", "away_score", "bat_score", "fld_score"}
    update: dict[str, Any] = {"pitch_uid": pitch_uid}
    for target, names in aliases.items():
        value = next((_clean(record.get(name)) for name in names if _clean(record.get(name)) is not None), None)
        if value is None:
            continue
        if target in numeric:
            value = _integer(value)
        elif target.endswith("mlbam_id") or target in {"game_pk", "play_id"}:
            value = str(value)
        elif target == "p_throws":
            hand = str(value).upper()
            value = "R" if hand.startswith("R") else "L" if hand.startswith("L") else None
        elif target == "pitch_type_raw":
            value = str(value).upper()
        if value is not None:
            update[target] = value
    if update.get("pitch_type_raw"):
        update["pitch_type_normalized"] = update["pitch_type_raw"]
    update["context_enrichment_json"] = json.dumps({
        "source_dataset": source_name,
        "source_record_id": _clean(record.get("source_record_id")),
        "source_version": _clean(record.get("source_version")),
        **({"pre_pitch_count_evidence": {
            "source_event_index": record["statsapi_pre_pitch_count_event_index"],
            "statsapi_at_bat_index": record.get("statsapi_at_bat_index"),
            "available_at": "pre_pitch",
        }} if record.get("statsapi_pre_pitch_count_event_index") is not None else {}),
    }, sort_keys=True, ensure_ascii=False)
    return update


def match_statcast_pitch(pitch: Mapping[str, Any], candidates: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Match by verified IDs first, and block 1:N or contradictory joins."""
    rows = list(candidates)
    game = _key(_first(pitch, "game_pk", "gamePk"))
    play = _key(_first(pitch, "play_id", "playId"))
    play_matches = [row for row in rows if play and _key(_first(row, "play_id", "playId")) == play]
    exact = [row for row in play_matches if not game or _key(_first(row, "game_pk", "gamePk")) == game]
    if exact:
        matches = exact
        method = "game_pk_play_id" if game else "statsapi_play_id_restore_game_pk"
    elif play_matches:
        matches = play_matches
        method = "game_pk_play_id"
    else:
        required = [(_key(pitch.get(name)), name) for name in ("at_bat_number", "pitch_number")]
        expected_pitcher = _key(_first(pitch, "pitcher_mlbam_id", "pitcher_id"))
        if not game or any(value is None for value, _ in required) or expected_pitcher is None:
            return {"join_status": "unmatched", "join_method": "none", "join_confidence": 0.0, "record": None, "join_evidence": {"reason": "insufficient_external_ids"}}
        matches = [
            row for row in rows
            if _key(_first(row, "game_pk", "gamePk")) == game
            and all(value == _key(row.get(right)) for value, right in required)
        ]
        method = "game_at_bat_pitcher_pitch_number"
    if len(matches) != 1:
        return {
            "join_status": "join_ambiguous" if len(matches) > 1 else "unmatched",
            "join_method": method,
            "join_confidence": 0.0,
            "record": None,
            "join_evidence": {"candidate_count": len(matches), "game_pk": game, "play_id": play,
                              "candidate_identities": [_identity(row) for row in matches]},
        }
    candidate = matches[0]
    if not game and (candidate.get("source_dataset") != "mlb_statsapi_play_by_play"
                     or _key(_first(candidate, "game_pk", "gamePk")) is None):
        return {"join_status": "unmatched", "join_method": method, "join_confidence": 0.0,
                "record": None, "join_evidence": {"reason": "unverified_game_identity", "candidate_count": 1}}
    if _key(_first(candidate, "game_pk", "gamePk")) is None or (
            method == "game_at_bat_pitcher_pitch_number"
            and _first(candidate, "pitcher_mlbam_id", "pitcher_id", "pitcher") is None):
        return {"join_status": "unmatched", "join_method": method, "join_confidence": 0.0,
                "record": None, "join_evidence": {"reason": "insufficient_source_identity",
                "candidate_count": 1, "candidate_identities": [_identity(candidate)]}}
    mismatches = _crosscheck_mismatches(pitch, candidate)
    if candidate.get("at_bat_numbering_method") == "conflicting_observed_number":
        mismatches.append("at_bat_numbering")
    if mismatches:
        return {
            "join_status": "join_ambiguous",
            "join_method": method,
            "join_confidence": 0.0,
            "record": None,
            "join_evidence": {"mismatches": mismatches, "candidate_count": 1,
                              "expected_identity": _identity(pitch), "candidate_identities": [_identity(candidate)]},
        }
    expected_identity, source_identity = _identity(pitch), _identity(candidate)
    evidence = {"candidate_count": 1, "game_pk": _key(_first(candidate, "game_pk", "gamePk")),
                "play_id": play, "candidate_identities": [source_identity],
                "crosschecks": [label for label, field in (("pitcher", "pitcher_mlbam_id"),
                    ("batter", "batter_mlbam_id"), ("at_bat_number", "at_bat_number"),
                    ("pitch_number", "pitch_number"), ("game_date", "game_date"))
                    if expected_identity[field] is not None and source_identity[field] is not None]}
    if not game:
        evidence["restored_game_pk"] = evidence["game_pk"]
    if candidate.get("source_dataset") == "mlb_statsapi_play_by_play":
        evidence.update({"statsapi_at_bat_index": candidate.get("statsapi_at_bat_index"),
                         "at_bat_numbering_method": candidate.get("at_bat_numbering_method")})
    exact_method = method in {"game_pk_play_id", "statsapi_play_id_restore_game_pk"}
    return {
        "join_status": "matched_exact" if exact_method else "matched_crosschecked",
        "join_method": method,
        "join_confidence": 1.0 if exact_method else 0.9,
        "record": candidate,
        "join_evidence": evidence,
        "review_reasons": (["unverified_at_bat_numbering"]
                           if candidate.get("at_bat_numbering_method") == "unverified_sequence" else []),
    }


def iter_mlb_pitch_events(feed: Mapping[str, Any], *, game_pk: int | str | None = None) -> Iterable[dict[str, Any]]:
    """Flatten MLB StatsAPI play-by-play into pitch events without inventing fields."""
    game_pk = feed.get("gamePk") or feed.get("gamePkId") or game_pk
    official_date = (feed.get("gameData") or {}).get("datetime", {}).get("officialDate")
    plays = feed.get("allPlays")
    if plays is None:
        plays = (feed.get("liveData") or {}).get("plays", {}).get("allPlays", [])
    plays = plays or []
    indexes = [_integer(_first(play, "atBatIndex") if _clean(play.get("atBatIndex")) is not None
                        else (play.get("about") or {}).get("atBatIndex")) for play in plays]
    index_conflict = any(
        _clean(play.get("atBatIndex")) is not None
        and _clean((play.get("about") or {}).get("atBatIndex")) is not None
        and _key(play["atBatIndex"]) != _key(play["about"]["atBatIndex"])
        for play in plays
    )
    # A partial or colliding play sequence cannot establish the +1 mapping.
    verified_numbering = bool(plays) and not index_conflict and indexes == list(range(len(plays)))
    for at_bat, raw_index in zip(plays, indexes):
        observed_number = _integer(_first(at_bat, "at_bat_number", "atBatNumber"))
        canonical_number = raw_index + 1 if verified_numbering and raw_index is not None else None
        numbering_method = "verified_zero_based_sequence" if verified_numbering else "unverified_sequence"
        if observed_number is not None:
            numbering_method = ("conflicting_observed_number" if canonical_number is not None
                                and observed_number != canonical_number else "observed_at_bat_number")
            canonical_number = observed_number
        matchup = at_bat.get("matchup") or {}
        pitcher = (matchup.get("pitcher") or {}).get("id")
        batter = (matchup.get("batter") or {}).get("id")
        previous_count: dict[str, Any] = {}
        previous_event_index: int | None = None
        for event_index, event in enumerate(at_bat.get("playEvents", []) or []):
            source_event_index = _integer(event.get("index"))
            count_is_prior = (previous_event_index is not None and source_event_index is not None
                              and source_event_index == previous_event_index + 1)
            pre_pitch_count = previous_count if count_is_prior else {}
            count_source_index = previous_event_index if pre_pitch_count else None
            previous_count = dict(event.get("count") or {})
            previous_event_index = source_event_index
            if not event.get("isPitch"):
                continue
            details = event.get("details") or {}
            pitch_data = event.get("pitchData") or {}
            coords = pitch_data.get("coordinates") or {}
            breaks = event.get("breaks") or {}
            output = {
                "game_pk": game_pk,
                "play_id": event.get("playId"),
                "statsapi_at_bat_index": raw_index,
                "at_bat_number": canonical_number,
                "at_bat_numbering_method": numbering_method,
                "pitch_number": event.get("pitchNumber"),
                "play_event_index": event.get("index", event_index),
                "pitcher_mlbam_id": pitcher,
                "batter_mlbam_id": batter,
                "p_throws": matchup.get("pitchHand", {}).get("code"),
                "stand": matchup.get("batSide", {}).get("code"),
                "pitch_type_raw": (details.get("type") or {}).get("code"),
                "description": details.get("description"),
                "zone": event.get("zone") if event.get("zone") is not None else pitch_data.get("zone"),
                "plate_x": coords.get("pX"),
                "plate_z": coords.get("pZ"),
                "sz_top": pitch_data.get("strikeZoneTop"),
                "sz_bot": pitch_data.get("strikeZoneBottom"),
                "release_speed": pitch_data.get("startSpeed"),
                "release_spin_rate": breaks.get("spinRate"),
                "spin_direction_source": breaks.get("spinDirection"),
                "vx0": coords.get("vX0"), "vy0": coords.get("vY0"), "vz0": coords.get("vZ0"),
                "ax": coords.get("aX"), "ay": coords.get("aY"), "az": coords.get("aZ"),
                "release_pos_x": coords.get("x0"), "release_pos_y": coords.get("y0"), "release_pos_z": coords.get("z0"),
                "release_extension": event.get("pitchData", {}).get("extension"),
                "balls": pre_pitch_count.get("balls"),
                "strikes": pre_pitch_count.get("strikes"),
                "outs_when_up": pre_pitch_count.get("outs"),
                "statsapi_pre_pitch_count_event_index": count_source_index,
                "statsapi_post_event_count": dict(event.get("count") or {}),
                "inning": (at_bat.get("about") or {}).get("inning"),
                "inning_topbot": (at_bat.get("about") or {}).get("halfInning"),
                "game_date": official_date,
                "source_dataset": "mlb_statsapi_play_by_play",
                "source_record_id": f"game_{game_pk}#play_id={event.get('playId')}" if game_pk and event.get("playId") else f"game_{game_pk}#event={raw_index}:{event.get('index', event_index)}",
            }
            yield output


class StatsApiClient:
    """Small cache-first StatsAPI client with bounded timeout and retry backoff."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        timeout: float = 20.0,
        max_attempts: int = 3,
        backoff_seconds: float = 0.5,
        opener: Callable[..., Any] = urlopen,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.timeout = timeout
        self.max_attempts = max(1, int(max_attempts))
        self.backoff_seconds = max(0.0, float(backoff_seconds))
        self.opener = opener
        self.sleep = sleep

    def get_game_play_by_play(self, game_pk: int | str, *, cache_only: bool = False) -> dict[str, Any]:
        game = str(game_pk)
        cache_path = self.cache_dir / "mlb_feed" / f"game_{game}.json"
        if cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))
        if cache_only:
            raise FileNotFoundError(f"No cached MLB feed for game_pk={game}")
        url = f"https://statsapi.mlb.com/api/v1/game/{game}/playByPlay"
        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                request = Request(url, headers={"Accept": "application/json", "User-Agent": "timeseriesdataset-v2"})
                with self.opener(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                if not isinstance(payload, dict) or not isinstance(payload.get("allPlays"), list):
                    raise ValueError("StatsAPI response is missing allPlays")
                observed_game_pk = _clean(payload.get("gamePk") or payload.get("gamePkId"))
                if observed_game_pk is not None and _key(observed_game_pk) != _key(game):
                    raise ValueError(f"StatsAPI response gamePk={observed_game_pk} conflicts with request game_pk={game}")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache_path.with_suffix(".json.part")
                temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                temporary.replace(cache_path)
                return payload
            except (HTTPError, URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt + 1 < self.max_attempts:
                    self.sleep(self.backoff_seconds * (2 ** attempt))
        raise RuntimeError(f"MLB StatsAPI request failed for game_pk={game}: {last_error}") from last_error

    def get_schedule(self, game_date: str, *, cache_only: bool = False) -> dict[str, Any]:
        """Load the schedule for one observed catalog date; cache before returning."""
        try:
            parsed_date = datetime.strptime(str(game_date), "%Y-%m-%d").date().isoformat()
        except ValueError as exc:
            raise ValueError(f"Invalid observed game date for schedule lookup: {game_date!r}") from exc
        cache_path = self.cache_dir / "mlb_schedule" / f"schedule_{parsed_date}.json"
        if cache_path.exists():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        elif cache_only:
            raise FileNotFoundError(f"No cached MLB schedule for date={parsed_date}")
        else:
            url = f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&date={parsed_date}"
            last_error: Exception | None = None
            payload = None
            for attempt in range(self.max_attempts):
                try:
                    request = Request(url, headers={"Accept": "application/json", "User-Agent": "timeseriesdataset-v2"})
                    with self.opener(request, timeout=self.timeout) as response:
                        payload = json.loads(response.read().decode("utf-8"))
                    if not isinstance(payload, dict) or not isinstance(payload.get("dates"), list):
                        raise ValueError("StatsAPI schedule response is missing dates")
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = cache_path.with_suffix(".json.part")
                    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                    temporary.replace(cache_path)
                    break
                except (HTTPError, URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                    last_error = exc
                    if attempt + 1 < self.max_attempts:
                        self.sleep(self.backoff_seconds * (2 ** attempt))
            if payload is None:
                raise RuntimeError(f"MLB StatsAPI schedule request failed for date={parsed_date}: {last_error}") from last_error
        if not isinstance(payload, dict) or not isinstance(payload.get("dates"), list):
            raise ValueError(f"Cached MLB schedule is invalid for date={parsed_date}")
        return payload


def iter_statcast_csv(path: str | Path) -> Iterable[dict[str, Any]]:
    """Yield a downloaded Baseball Savant CSV row by row, retaining all columns."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), start=2):
            record = dict(row)
            record.setdefault("source_record_id", f"{Path(path).name}#line={row_number}")
            yield record


def read_statcast_csv(path: str | Path) -> list[dict[str, Any]]:
    """Compatibility helper for small fixture files; use iter_statcast_csv at scale."""
    return list(iter_statcast_csv(path))


def enrich_pitch_records(
    pitches: Iterable[Mapping[str, Any]],
    source_records: Iterable[Mapping[str, Any]],
    *,
    source_name: str = "statcast",
) -> dict[str, list[dict[str, Any]]]:
    """Enrich records only after unique, cross-checked external-ID matching."""
    source_rows = list(source_records)
    labels: list[dict[str, Any]] = []
    physics: list[dict[str, Any]] = []
    pitch_updates: list[dict[str, Any]] = []
    joins: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    for pitch in pitches:
        result = match_statcast_pitch(pitch, source_rows)
        uid = pitch.get("pitch_uid")
        joins.append({
            "pitch_uid": uid,
            "source_dataset": source_name,
            "join_status": result["join_status"],
            "join_method": result["join_method"],
            "join_confidence": result["join_confidence"],
            "join_evidence_json": json.dumps(result["join_evidence"], sort_keys=True),
        })
        if result["record"] is None:
            reason = "ambiguous_external_join" if result["join_status"] == "join_ambiguous" else "unresolved_external_join"
            review.append({"pitch_uid": uid, "review_reason": reason,
                           "source_record_id": None, "review_status": "pending",
                           "evidence_json": joins[-1]["join_evidence_json"]})
            continue
        normalized = normalize_statcast_record(
            result["record"],
            source_record_id=str(result["record"].get("source_record_id") or ""),
            game_date=result["record"].get("game_date") or pitch.get("game_date"),
            retrieved_at_utc=result["record"].get("retrieved_at_utc"),
            source_dataset=source_name,
        )
        label = {**normalized["labels"], "pitch_uid": uid, "label_join_confidence": result["join_confidence"]}
        physics_row = {**normalized["pitch_physics"], "pitch_uid": uid}
        labels.append(label)
        physics.append(physics_row)
        pitch_updates.append(_pitch_update_from_record(result["record"], str(uid), source_name))
        for reason in result.get("review_reasons", []):
            review.append({"pitch_uid": uid, "review_reason": reason,
                           "source_record_id": result["record"].get("source_record_id"),
                           "review_status": "pending", "evidence_json": joins[-1]["join_evidence_json"]})
        if label["label_status"] == "invalid":
            review.append({"pitch_uid": uid, "review_reason": "invalid_statcast_zone", "evidence_json": json.dumps({"zone": label["zone_statcast_raw"]})})
    return {"labels": labels, "pitch_physics": physics, "pitch_updates": pitch_updates,
            "joins": joins, "review_queue": review}
