"""Validated, cohort-specific configuration for the shared runner."""

from __future__ import annotations

import json
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pipeline.template.json"


class ConfigError(ValueError):
    """Configuration is incomplete or internally inconsistent."""


def _text_or_none(value: object, label: str) -> None:
    if value is not None and (not isinstance(value, str) or not value.strip() or value != value.strip()):
        raise ConfigError(f"{label} must be a non-empty string or null")


def load_config(path: str | Path | None = None) -> tuple[dict, Path]:
    source = DEFAULT_CONFIG if path is None else Path(path).expanduser().resolve()
    try:
        config = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read pipeline config {source}: {exc}") from exc

    expected = {
        "version", "cohort", "preprocessing", "feature_bank", "split",
        "rq1", "rq2", "rq3", "evaluation", "adapters", "reporting",
    }
    if not isinstance(config, dict) or set(config) != expected:
        raise ConfigError(f"top-level config keys must be exactly {sorted(expected)}")
    if type(config["version"]) is not int or config["version"] != 1:
        raise ConfigError("version must be integer 1")

    cohort = config["cohort"]
    cohort_keys = {"player_id", "player_name", "seasons", "pitch_types"}
    if not isinstance(cohort, dict) or set(cohort) != cohort_keys:
        raise ConfigError(f"cohort keys must be exactly {sorted(cohort_keys)}")
    _text_or_none(cohort["player_id"], "cohort.player_id")
    _text_or_none(cohort["player_name"], "cohort.player_name")
    for key, valid in (("seasons", lambda v: type(v) is int and 1900 <= v <= 2100),
                       ("pitch_types", lambda v: isinstance(v, str) and v == v.strip() and bool(v))):
        values = cohort[key]
        if values is not None and (not isinstance(values, list) or not values or any(not valid(v) for v in values)):
            raise ConfigError(f"cohort.{key} must be a non-empty list of valid values or null")
        if values is not None and len(set(values)) != len(values):
            raise ConfigError(f"cohort.{key} contains duplicates")
    if cohort["pitch_types"] is not None and any(v != v.upper() for v in cohort["pitch_types"]):
        raise ConfigError("cohort.pitch_types must use uppercase pitch codes")

    for key in ("preprocessing", "feature_bank", "rq1", "rq2", "rq3", "reporting"):
        if not isinstance(config[key], dict):
            raise ConfigError(f"{key} must be an object")
    preprocessing = config["preprocessing"]
    if set(preprocessing) != {"target_fps", "settings"}:
        raise ConfigError("preprocessing keys must be target_fps and settings")
    fps = preprocessing["target_fps"]
    if fps is not None and (isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0):
        raise ConfigError("preprocessing.target_fps must be positive or null")
    if not isinstance(preprocessing["settings"], dict):
        raise ConfigError("preprocessing.settings must be an object")

    split = config["split"]
    split_keys = {"train", "validation", "test", "seed"}
    if not isinstance(split, dict) or set(split) != split_keys:
        raise ConfigError(f"split keys must be exactly {sorted(split_keys)}")
    ratios = [split[k] for k in ("train", "validation", "test")]
    if any(value is None for value in ratios):
        if not all(value is None for value in ratios):
            raise ConfigError("set all train/validation/test ratios together, or leave all null until the cohort audit")
    else:
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 1 for v in ratios):
            raise ConfigError("split ratios must each be between 0 and 1")
        if abs(sum(ratios) - 1.0) > 1e-9:
            raise ConfigError("train, validation, and test split ratios must sum to 1")
    if split["seed"] is not None and (type(split["seed"]) is not int or split["seed"] < 0):
        raise ConfigError("split.seed must be a non-negative integer or null")

    evaluation = config["evaluation"]
    evaluation_keys = {"enabled", "protocol_frozen", "selection_frozen", "authorization_record"}
    if not isinstance(evaluation, dict) or set(evaluation) != evaluation_keys:
        raise ConfigError(f"evaluation keys must be exactly {sorted(evaluation_keys)}")
    for key in ("enabled", "protocol_frozen", "selection_frozen"):
        if type(evaluation[key]) is not bool:
            raise ConfigError(f"evaluation.{key} must be boolean")
    _text_or_none(evaluation["authorization_record"], "evaluation.authorization_record")

    adapter_keys = {"preprocessing", "feature_bank", "rq1", "rq2", "rq3_selection", "rq3_test_evaluation"}
    if not isinstance(config["adapters"], dict) or set(config["adapters"]) != adapter_keys:
        raise ConfigError(f"adapters keys must be exactly {sorted(adapter_keys)}")
    for name, ref in config["adapters"].items():
        if ref is not None and (not isinstance(ref, str) or ":" not in ref):
            raise ConfigError(f"adapters.{name} must be null or a Python reference like package.module:Adapter")

    return config, source


def stage_config(config: dict, stage: str) -> dict:
    """Return only the config fields that can affect one stage's outputs."""
    mapping = {
        "input_validation": ("cohort",),
        "preprocessing": ("cohort", "preprocessing"),
        "feature_bank": ("feature_bank",),
        "split_freeze": ("split",),
        "rq1": ("rq1",),
        "train_target_access": (),
        "rq2": ("rq2",),
        "validation_target_access": (),
        "rq3_selection": ("rq3",),
        "rq3_test_evaluation": ("rq3", "evaluation"),
        "integrated_report": ("reporting",),
    }
    return {key: config[key] for key in mapping[stage]}
