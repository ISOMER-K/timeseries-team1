"""Validation helpers for MLB Statcast's original pitch-zone codes."""

from __future__ import annotations

from typing import Any

STATCAST_ZONE_CODES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)


def _zone_integer(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not numeric.is_integer():
        return None
    return int(numeric)


def is_valid_statcast_zone(zone: Any) -> bool:
    """Return whether a value is one of the 13 original Statcast zone codes."""
    code = _zone_integer(zone)
    return code in STATCAST_ZONE_CODES if code is not None else False
