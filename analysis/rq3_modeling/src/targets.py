"""Fixed target encodings for the RQ3 Savant location labels."""

import math
from numbers import Real

RAW_ZONE_ORDER = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)
ZONE_TO_ID = {raw: index for index, raw in enumerate(RAW_ZONE_ORDER)}


def _validated_raw_zone(raw_zone):
    if isinstance(raw_zone, bool) or not isinstance(raw_zone, Real):
        raise ValueError(f"unsupported Savant zone: {raw_zone!r}")
    value = float(raw_zone)
    if not math.isfinite(value) or not value.is_integer():
        raise ValueError(f"unsupported Savant zone: {raw_zone!r}")
    return int(value)


def encode_zone(raw_zone: int) -> int:
    """Map Savant raw zone IDs 1–9 and 11–14 to the fixed IDs 0–12."""
    try:
        return ZONE_TO_ID[_validated_raw_zone(raw_zone)]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"unsupported Savant zone: {raw_zone!r}") from exc


def encode_inside_outside(raw_zone: int) -> int:
    """Map recorded location to inside=0, outside=1 (not an umpire call)."""
    zone = _validated_raw_zone(raw_zone)
    if 1 <= zone <= 9:
        return 0
    if 11 <= zone <= 14:
        return 1
    raise ValueError(f"unsupported Savant zone: {raw_zone!r}")
