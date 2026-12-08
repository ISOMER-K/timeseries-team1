"""Shared selection configuration. Empty filters intentionally mean all rows."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any, Iterable, Mapping


def _tuple_or_none(values: Iterable[Any] | None) -> tuple[str, ...] | None:
    if values is None:
        return None
    result = tuple(str(value).strip() for value in values if str(value).strip())
    return result or None


def normalize_name(value: Any) -> str:
    text = re.sub(r"\s*\([RL]\)\s*$", "", str(value or ""), flags=re.IGNORECASE)
    return " ".join(sorted(re.findall(r"[a-z0-9]+", text.casefold())))


@dataclass(frozen=True)
class DatasetFilters:
    pitcher_ids: tuple[str, ...] | None = None
    pitcher_names: tuple[str, ...] | None = None
    hands: tuple[str, ...] | None = None
    pitch_types: tuple[str, ...] | None = None
    seasons: tuple[str, ...] | None = None
    sample_limit: int | None = None
    seed: int = 2026
    preset: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        for name in ("pitcher_ids", "pitcher_names", "hands", "pitch_types", "seasons"):
            object.__setattr__(self, name, _tuple_or_none(getattr(self, name)))
        if self.hands is not None:
            hands = tuple(hand.upper() for hand in self.hands)
            if any(hand not in {"R", "L"} for hand in hands):
                raise ValueError("hands must contain only R and/or L")
            object.__setattr__(self, "hands", hands)
        if self.pitch_types is not None:
            object.__setattr__(self, "pitch_types", tuple(value.upper() for value in self.pitch_types))
        if self.sample_limit is not None:
            try:
                sample_limit = int(self.sample_limit)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("sample_limit must be a non-negative integer or omitted") from exc
            if str(sample_limit) != str(self.sample_limit) or sample_limit < 0:
                raise ValueError("sample_limit must be a non-negative integer or omitted")
            object.__setattr__(self, "sample_limit", sample_limit)
        try:
            seed = int(self.seed)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("seed must be an integer") from exc
        if str(seed) != str(self.seed):
            raise ValueError("seed must be an integer")
        object.__setattr__(self, "seed", seed)

    @classmethod
    def legacy_gerrit_cole(cls, **overrides: Any) -> "DatasetFilters":
        values: dict[str, Any] = {
            "pitcher_names": ("Gerrit Cole",),
            "hands": ("R",),
            "pitch_types": ("FF", "SI"),
            "preset": "legacy-gerrit-cole-ff-si",
        }
        values.update(overrides)
        return cls(**values)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "DatasetFilters":
        aliases = {
            "pitcher_ids": "pitcher_ids", "pitcher_names": "pitcher_names",
            "hands": "hands", "pitch_types": "pitch_types", "seasons": "seasons",
            "sample_limit": "sample_limit", "seed": "seed", "preset": "preset",
        }
        values = {target: payload[source] for source, target in aliases.items() if source in payload}
        if payload.get("legacy_gerrit_cole_ff_si"):
            legacy = cls.legacy_gerrit_cole()
            legacy_values = legacy.to_dict()
            legacy_values.update(values)
            values = legacy_values
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pitcher_ids": list(self.pitcher_ids) if self.pitcher_ids else None,
            "pitcher_names": list(self.pitcher_names) if self.pitcher_names else None,
            "hands": list(self.hands) if self.hands else None,
            "pitch_types": list(self.pitch_types) if self.pitch_types else None,
            "seasons": list(self.seasons) if self.seasons else None,
            "sample_limit": self.sample_limit,
            "seed": self.seed,
            "preset": self.preset,
        }

    def sample_key(self, pitch_uid: str) -> str:
        return hashlib.sha256(f"{self.seed}:{pitch_uid}".encode("utf-8")).hexdigest()


def _value(row: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip().casefold() not in {"", "nan", "none", "<na>"}:
            return value
    return None


def matches_filters(row: Mapping[str, Any], filters: DatasetFilters) -> bool:
    """Return whether a source row matches only the filters the user supplied."""
    pitcher_id = _value(row, "pitcher_mlbam_id", "pitcher_id", "pitcherId", "pitcher")
    if filters.pitcher_ids and (pitcher_id is None or str(pitcher_id) not in filters.pitcher_ids):
        return False
    pitcher_name = _value(row, "pitcher_name_display", "pitcher_name_source", "pitcher")
    if filters.pitcher_names:
        accepted = {normalize_name(name) for name in filters.pitcher_names}
        if pitcher_name is None or normalize_name(pitcher_name) not in accepted:
            return False
    hand = _value(row, "p_throws", "throwing_hand", "pitcher_hand")
    if hand is not None:
        hand = str(hand).strip().upper()
        if hand.startswith("RIGHT"):
            hand = "R"
        elif hand.startswith("LEFT"):
            hand = "L"
        else:
            match = re.search(r"\(\s*([RL])\s*\)\s*$", str(pitcher_name or ""), re.IGNORECASE)
            hand = match.group(1).upper() if match else hand
    if filters.hands and hand not in filters.hands:
        return False
    pitch_type = _value(row, "pitch_type_normalized", "pitch_type", "pitch")
    if filters.pitch_types and (pitch_type is None or str(pitch_type).strip().upper() not in filters.pitch_types):
        return False
    season = _value(row, "season", "game_year")
    if season is None:
        game_date = _value(row, "game_date", "date")
        season = str(game_date)[:4] if game_date is not None else None
    if filters.seasons and (season is None or str(season) not in filters.seasons):
        return False
    return True


def deterministic_sample(rows: Iterable[Mapping[str, Any]], filters: DatasetFilters) -> list[Mapping[str, Any]]:
    rows = list(rows)
    if filters.sample_limit is None or filters.sample_limit >= len(rows):
        return rows
    if filters.sample_limit == 0:
        return []
    ranked = sorted(
        rows,
        key=lambda row: filters.sample_key(str(row.get("pitch_uid", ""))),
    )
    return ranked[: filters.sample_limit]
