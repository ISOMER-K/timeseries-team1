"""Stable hashes of fit settings, separate from hashes of fit outcomes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence


OUTCOME_FIELDS = frozenset({
    "final_train_loss", "epoch_train_losses", "train_loss", "validation_loss",
    "fit_seconds", "training_seconds", "elapsed_fit_seconds",
})


def fit_configuration_payload(config: Mapping) -> dict:
    """Remove measured fit outcomes while preserving settings and input contract."""
    def clean(value):
        if isinstance(value, Mapping):
            return {
                str(key): clean(item)
                for key, item in value.items()
                if str(key) not in OUTCOME_FIELDS
            }
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        return value

    return clean(config)


def fit_configuration_hash(config: Mapping) -> str:
    """SHA-256 of canonical fixed fit settings, independent of observed losses."""
    canonical = json.dumps(
        fit_configuration_payload(config),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
