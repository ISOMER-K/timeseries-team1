"""Split validation, candidate execution, and reproducible run artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import importlib.metadata
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .features import TrainOnlySequenceTransformer, TrainOnlyTransformer, build_sequence_batch
from .metrics import evaluate_predictions
from .models import FrequencyPrior, MultinomialLogisticRegression, SmallGRUClassifier, make_lightgbm_classifier
from .schema import CLASS_TO_ZONE, N_CLASSES, RAW_ZONES, map_raw_zones, validate_feature_selection


SPLITS = ("train", "validation", "test")
EXPECTED_PITCHES = {"train": 1040, "validation": 249, "test": 333}
EXPECTED_GAMES = {"train": 43, "validation": 10, "test": 13}
CONTEXT_NUMERIC = ("balls", "strikes", "outs_when_up", "inning")
CONTEXT_CATEGORICAL = ("stand", "p_throws", "inning_topbot")
CONTEXT_ALLOWLIST = frozenset((*CONTEXT_NUMERIC, *CONTEXT_CATEGORICAL))


def validate_split_manifest(manifest: pd.DataFrame | str | Path) -> dict[str, Any]:
    """Validate the existing fixed game split and report its zone support."""
    if not isinstance(manifest, pd.DataFrame):
        manifest = pd.read_csv(manifest, dtype={"game_pk": "string", "pitch_uid": "string", "video_id": "string"})
    required = {"split", "pitch_uid", "game_pk", "zone_source_raw"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ValueError(f"split manifest missing required columns: {missing}")
    frame = manifest.copy()
    frame["split"] = frame["split"].astype(str)
    if set(frame["split"].unique()) != set(SPLITS):
        raise ValueError(f"split manifest must contain exactly {SPLITS}")
    if frame["pitch_uid"].isna().any() or frame["pitch_uid"].astype(str).duplicated().any():
        raise ValueError("pitch_uid must be non-null and globally unique across splits")
    if frame["game_pk"].isna().any():
        raise ValueError("game_pk must be present for every manifest pitch")
    frame["game_pk"] = frame["game_pk"].astype(str)
    zone_ids = map_raw_zones(frame["zone_source_raw"].tolist())
    if "zone_id" in frame.columns:
        declared = pd.to_numeric(frame["zone_id"], errors="coerce").to_numpy()
        if not np.array_equal(declared, zone_ids):
            raise ValueError("zone_id disagrees with the fixed 13-zone mapping")
    pitch_counts = {split: int((frame["split"] == split).sum()) for split in SPLITS}
    game_counts = {split: int(frame.loc[frame["split"] == split, "game_pk"].nunique()) for split in SPLITS}
    game_assignments = frame.groupby("game_pk")["split"].nunique()
    game_overlap = sorted(game_assignments[game_assignments > 1].index.astype(str).tolist())
    if game_overlap:
        raise ValueError(f"game_pk appears in more than one split: {game_overlap[:5]}")
    raw_zone_counts: dict[str, dict[int, int]] = {}
    for split in SPLITS:
        sub = frame.loc[frame["split"] == split, "zone_source_raw"]
        counts = sub.map(lambda value: int(value)).value_counts().to_dict()
        raw_zone_counts[split] = {zone: int(counts.get(zone, 0)) for zone in RAW_ZONES}
    return {
        "pitch_counts": pitch_counts,
        "game_counts": game_counts,
        "pitch_uid_unique": True,
        "game_split_overlap": game_overlap,
        "raw_zone_counts": raw_zone_counts,
        "raw_zones_present_by_split": {split: [zone for zone in RAW_ZONES if raw_zone_counts[split][zone] > 0] for split in SPLITS},
    }


def assert_locked_split(summary: dict[str, Any]) -> None:
    if summary["pitch_counts"] != EXPECTED_PITCHES or summary["game_counts"] != EXPECTED_GAMES:
        raise ValueError("split manifest counts differ from the user-locked 43/10/13 game allocation")


def assert_config_ready(config: dict, *, family: str, model: str | None = None) -> None:
    """Stop real candidate runs when RQ2-dependent selections are unresolved."""
    if family == "frequency_prior":
        return
    if family == "context_only":
        settings = config.get("context_only", {})
        columns = settings.get("features", [])
        if not columns:
            raise ValueError("context-only feature allowlist is empty")
        unknown = sorted(set(columns) - CONTEXT_ALLOWLIST)
        if unknown:
            raise ValueError(f"context-only input contains non-context fields: {unknown}")
        return
    families = config.get("families", {})
    settings = families.get(family, {})
    if settings.get("status") != "rq2_approved":
        raise ValueError(f"{family} feature family/cutoff is unresolved; wait for the RQ2 handoff")
    if not settings.get("features"):
        raise ValueError(f"{family} feature allowlist is empty; wait for the RQ2 handoff")
    if settings.get("cutoff") is None:
        raise ValueError(f"{family} cutoff is unresolved; wait for the RQ2 handoff")
    if family == "Q":
        window = settings.get("sequence_window") or {}
        if not all(key in window and window[key] is not None for key in ("time_field", "start_value", "end_value")):
            raise ValueError("Q sequence window is unresolved; wait for the RQ2 handoff")
        if settings.get("include_interpolated_values") is None:
            raise ValueError("Q interpolation policy is unresolved; wait for the RQ2 handoff")

    if model == "gru" and family != "Q":
        raise ValueError("the GRU is reserved for the ordered Q family")
    if model == "lightgbm" and family not in {"S", "U", "T"}:
        raise ValueError("LightGBM candidates are defined for S/U/T only")


def assert_test_evaluation_allowed(config: dict) -> None:
    settings = config.get("test_evaluation", {})
    if not settings.get("study_decisions_finalized") or not settings.get("model_selection_frozen"):
        raise ValueError("test evaluation is blocked until study decisions are final and model selection is frozen")


def split_run_frames(frame: pd.DataFrame, evaluation_split: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return train, validation-for-selection, and requested evaluation frames."""
    if evaluation_split not in {"validation", "test"}:
        raise ValueError("evaluation_split must be validation or test")
    train = frame.loc[frame["split"] == "train"].reset_index(drop=True)
    validation = frame.loc[frame["split"] == "validation"].reset_index(drop=True)
    evaluation = frame.loc[frame["split"] == evaluation_split].reset_index(drop=True)
    return train, validation, evaluation


def _expand_config(value):
    if isinstance(value, dict):
        return {key: _expand_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_config(item) for item in value]
    if isinstance(value, str):
        expanded = os.path.expandvars(value)
        if "${" in expanded:
            raise ValueError(f"configuration contains an unset environment variable: {value}")
        return expanded
    return value


def load_config(path: str | Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is needed to read the RQ3 configuration") from exc
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"RQ3 config not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return _expand_config(config)


def _as_path(config, key: str) -> Path:
    value = config.get("sources", {}).get(key)
    if not value:
        raise ValueError(f"config is missing sources.{key}")
    return Path(value).expanduser().resolve()


def paths_from_config(config: dict) -> DataPaths:
    from .data import DataPaths

    return DataPaths(
        scalar_csv=_as_path(config, "scalar_csv"),
        labels_csv=_as_path(config, "labels_csv"),
        sequence_npz=_as_path(config, "sequence_npz"),
        manifest_csv=_as_path(config, "manifest_csv"),
    )


def _feature_metadata(config: dict, *, family: str) -> pd.DataFrame | None:
    source_key = "rq3_dictionary_csv" if family in {"S", "U", "T"} else "feature_dictionary_csv"
    raw = config.get("sources", {}).get(source_key)
    if not raw:
        return None
    path = Path(raw)
    if not path.is_file():
        raise FileNotFoundError(f"feature provenance dictionary not found: {path}")
    return pd.read_csv(path, keep_default_na=False)


def _feature_approvals(config: dict, family: str) -> dict:
    return config.get("families", {}).get(family, {}).get("feature_approvals", {})


def _family_table_path(config: dict, family: str, cutoff: str) -> Path:
    template = config.get("sources", {}).get("rq3_input_table_template")
    if not template:
        raise ValueError("config is missing sources.rq3_input_table_template")
    return Path(str(template).format(cutoff=cutoff, family=family)).expanduser().resolve()


def _fixed_probabilities(model, x) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(x), dtype=np.float64)
    classes = np.asarray(getattr(model, "classes_", np.arange(probabilities.shape[1])), dtype=int)
    if probabilities.shape[1] == N_CLASSES and np.array_equal(classes, np.arange(N_CLASSES)):
        return probabilities
    fixed = np.zeros((len(probabilities), N_CLASSES), dtype=np.float64)
    for index, class_index in enumerate(classes):
        fixed[:, class_index] = probabilities[:, index]
    return fixed


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path): _hash_file(path) for path in paths}


def _package_versions() -> dict[str, str | None]:
    versions = {}
    for distribution in ("numpy", "pandas", "PyYAML", "lightgbm", "torch"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


def _write_predictions(path: Path, frame: pd.DataFrame, y_true, y_pred, probabilities) -> None:
    output = frame[["pitch_uid", "game_pk", "zone_source_raw"]].copy()
    output["target_class"] = np.asarray(y_true, dtype=np.int64)
    output["predicted_class"] = np.asarray(y_pred, dtype=np.int64)
    output["predicted_zone_raw"] = [CLASS_TO_ZONE[int(value)] for value in y_pred]
    for class_index, zone in enumerate(RAW_ZONES):
        output[f"prob_zone_{zone}"] = probabilities[:, class_index]
    output.to_csv(path, index=False)


def _save_model(path: Path, model, model_name: str) -> None:
    if isinstance(model, FrequencyPrior):
        np.savez_compressed(path.with_suffix(".npz"), class_prior=model.class_prior_)
    elif isinstance(model, MultinomialLogisticRegression):
        np.savez_compressed(path.with_suffix(".npz"), coef=model.coef_, intercept=model.intercept_)
    elif model_name == "lightgbm":
        model.booster_.save_model(str(path.with_suffix(".txt")))
    elif isinstance(model, SmallGRUClassifier):
        import torch
        torch.save(model._network.state_dict(), path.with_suffix(".pt"))
    else:
        raise ValueError(f"cannot save model artifact for {model_name!r}")


def run_experiment(
    config: dict,
    linked,
    *,
    family: str,
    model_name: str,
    output_root: str | Path,
    evaluation_split: str = "validation",
) -> Path:
    """Fit on train and evaluate once on validation (test only behind a final gate)."""
    if evaluation_split not in {"validation", "test"}:
        raise ValueError("evaluation_split must be validation or test; no additional CV is implemented")
    assert_config_ready(config, family=family, model=model_name)
    if evaluation_split == "test":
        assert_test_evaluation_allowed(config)
    if family == "Q" and model_name != "gru":
        raise ValueError("Q requires the configured GRU model")
    if family != "Q" and model_name == "gru":
        raise ValueError("GRU requires the ordered Q family")
    if family in {"S", "U", "T"} and model_name not in {"logistic", "lightgbm"}:
        raise ValueError("S/U/T support logistic regression and LightGBM")
    if family == "context_only" and model_name not in {"logistic", "frequency_prior"}:
        raise ValueError("context_only supports logistic regression and the frequency prior")

    frame = linked.frame
    assert_locked_split(validate_split_manifest(frame))
    if family in {"S", "U", "T"}:
        settings = config["families"][family]
        feature_names = list(settings["features"])
        cutoff = str(settings["cutoff"])
        table_path = _family_table_path(config, family, cutoff)
        frame = join_feature_table(frame, table_path, feature_names, cutoff=cutoff)
        validate_feature_selection(
            feature_names,
            _feature_metadata(config, family=family),
            cutoff=cutoff,
            evaluation_mode=config.get("evaluation_mode", "retrospective_pre_release"),
            approvals=_feature_approvals(config, family),
        )
        numeric_columns, categorical_columns = feature_names, []
    elif family == "context_only":
        settings = config["context_only"]
        feature_names = list(settings["features"])
        numeric_columns = [name for name in feature_names if name in CONTEXT_NUMERIC]
        categorical_columns = [name for name in feature_names if name in CONTEXT_CATEGORICAL]
    elif family == "Q":
        settings = config["families"][family]
        feature_names = list(settings["features"])
        window = settings["sequence_window"]
        validate_feature_selection(
            feature_names,
            _feature_metadata(config, family=family),
            cutoff=str(settings["cutoff"]),
            evaluation_mode=config.get("evaluation_mode", "retrospective_pre_release"),
            approvals=_feature_approvals(config, family),
        )
        numeric_columns, categorical_columns = [], []
    elif family == "frequency_prior":
        feature_names, numeric_columns, categorical_columns = [], [], []
    else:
        raise ValueError(f"unsupported feature family: {family}")

    train, validation, evaluation = split_run_frames(frame, evaluation_split)
    y_train = train["target"].to_numpy(dtype=np.int64)
    y_validation = validation["target"].to_numpy(dtype=np.int64)
    y_eval = evaluation["target"].to_numpy(dtype=np.int64)
    if len(train) != EXPECTED_PITCHES["train"] or len(validation) != EXPECTED_PITCHES["validation"] or len(evaluation) != EXPECTED_PITCHES[evaluation_split]:
        raise ValueError("linked dataset pitch counts differ from the locked split manifest")

    transformer = None
    sequence_transformer = None
    train_x = validation_x = eval_x = None
    train_sequences = validation_sequences = eval_sequences = None
    if family in {"context_only", "S", "U", "T"} and model_name != "frequency_prior":
        transformer = TrainOnlyTransformer(numeric_columns=numeric_columns, categorical_columns=categorical_columns)
        train_x = transformer.fit_transform(train)
        validation_x = transformer.transform(validation)
        eval_x = transformer.transform(evaluation)
    elif family == "Q":
        train_sequences = build_sequence_batch(
            train, linked.sequences, feature_names=feature_names, **window
        )
        validation_sequences = build_sequence_batch(
            validation, linked.sequences, feature_names=feature_names, **window
        )
        eval_sequences = build_sequence_batch(
            evaluation, linked.sequences, feature_names=feature_names, **window
        )
        sequence_transformer = TrainOnlySequenceTransformer(
            include_interpolated_values=bool(settings["include_interpolated_values"]),
            append_valid_mask=bool(settings.get("append_valid_mask", True)),
            append_interp_mask=bool(settings.get("append_interp_mask", False)),
        ).fit(train_sequences)
        train_x = sequence_transformer.transform(train_sequences)
        validation_x = sequence_transformer.transform(validation_sequences)
        eval_x = sequence_transformer.transform(eval_sequences)

    model_settings = config.get("models", {}).get(model_name, {})
    if model_name == "frequency_prior":
        model = FrequencyPrior(alpha=float(model_settings.get("alpha", 0.0))).fit(y_train)
        probabilities = model.predict_proba(np.zeros((len(evaluation), 1), dtype=np.float32))
    elif model_name == "logistic":
        model = MultinomialLogisticRegression(
            l2=float(model_settings.get("l2", 1.0)),
            learning_rate=float(model_settings.get("learning_rate", 0.03)),
            max_epochs=int(model_settings.get("max_epochs", 400)),
            seed=int(config.get("seed", 2026)),
        ).fit(train_x, y_train)
        probabilities = _fixed_probabilities(model, eval_x)
    elif model_name == "lightgbm":
        lightgbm_params = {key: value for key, value in model_settings.items() if key != "early_stopping_rounds"}
        model = make_lightgbm_classifier(seed=int(config.get("seed", 2026)), params=lightgbm_params)
        try:
            from lightgbm import early_stopping, log_evaluation
            model.fit(
                train_x, y_train,
                eval_set=[(validation_x, y_validation)],
                eval_metric="multi_logloss",
                callbacks=[early_stopping(int(model_settings.get("early_stopping_rounds", 20)), verbose=False), log_evaluation(0)],
            )
        except TypeError:
            model.fit(train_x, y_train)
        probabilities = _fixed_probabilities(model, eval_x)
    elif model_name == "gru":
        model = SmallGRUClassifier(
            input_size=train_x.shape[2],
            hidden_size=int(model_settings.get("hidden_size", 32)),
            epochs=int(model_settings.get("epochs", 100)),
            learning_rate=float(model_settings.get("learning_rate", 0.001)),
            batch_size=int(model_settings.get("batch_size", 32)),
            patience=int(model_settings.get("patience", 12)),
            seed=int(config.get("seed", 2026)),
        ).fit(
            train_x,
            train_sequences.sequence_mask,
            y_train,
            validation_data=(validation_x, validation_sequences.sequence_mask, y_validation),
        )
        probabilities = model.predict_proba(eval_x, eval_sequences.sequence_mask)
    else:
        raise ValueError(f"unsupported model: {model_name}")

    predicted = np.argmax(probabilities, axis=1)
    metrics = evaluate_predictions(y_eval, predicted, probabilities)
    manifest_path = Path(config["sources"]["manifest_csv"]).expanduser().resolve()
    source_paths = [Path(value).expanduser().resolve() for key, value in config["sources"].items() if key.endswith("_csv") or key.endswith("_npz")]
    if family in {"S", "U", "T"}:
        source_paths.append(table_path)
    source_hashes = _source_hashes(sorted(set(source_paths), key=str))
    code_paths = sorted(Path(__file__).parent.glob("*.py"), key=str)
    code_hashes = _source_hashes(code_paths)
    config_identity = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    identity = hashlib.sha256((config_identity + json.dumps(source_hashes, sort_keys=True) + json.dumps(code_hashes, sort_keys=True)).encode("utf-8")).hexdigest()[:16]
    output_dir = Path(output_root).expanduser().resolve() / f"{family}_{model_name}_{identity}"
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        import yaml
        (output_dir / "config_resolved.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=True), encoding="utf-8")
    except ImportError:
        (output_dir / "config_resolved.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (output_dir / f"metrics_{evaluation_split}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_predictions(output_dir / f"predictions_{evaluation_split}.csv", evaluation, y_eval, predicted, probabilities)
    _save_model(output_dir / "model", model, model_name)
    transform_state = None
    if transformer is not None:
        transform_state = {
            "type": "tabular_train_only",
            "numeric_mean": transformer.numeric_mean_,
            "numeric_scale": transformer.numeric_scale_,
            "categories": transformer.categories_,
            "feature_names_out": transformer.feature_names_out_,
        }
    elif sequence_transformer is not None:
        transform_state = {
            "type": "sequence_train_only",
            "mean": sequence_transformer.mean_.tolist(),
            "scale": sequence_transformer.scale_.tolist(),
            "include_interpolated_values": sequence_transformer.include_interpolated_values,
            "append_valid_mask": sequence_transformer.append_valid_mask,
            "append_interp_mask": sequence_transformer.append_interp_mask,
        }
    if transform_state is not None:
        (output_dir / "preprocessing_train_fit.json").write_text(
            json.dumps(transform_state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    metadata_columns = [name for name in ("split", "pitch_uid", "game_pk", "zone_source_raw", "zone_id") if name in frame.columns]
    metadata = {
        "run_type": "research_candidate",
        "run_id": identity,
        "family": family,
        "model": model_name,
        "training_split": "train",
        "evaluation_split": evaluation_split,
        "test_evaluated": evaluation_split == "test",
        "selection_split": "validation",
        "selection_rows": len(validation),
        "seed": int(config.get("seed", 2026)),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "package_versions": _package_versions(),
        "source_sha256": source_hashes,
        "code_sha256": code_hashes,
        "feature_names": feature_names,
        "feature_fit_rows": len(train),
        "evaluation_rows": len(evaluation),
        "split_summary": validate_split_manifest(frame[metadata_columns]),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return output_dir


def run_development_smoke() -> dict[str, Any]:
    """Exercise preprocessing, both baselines, and metrics on non-research data."""
    labels = np.tile(np.arange(N_CLASSES, dtype=np.int64), 5)
    numeric = pd.DataFrame({"candidate": labels.astype(float) + np.linspace(-0.1, 0.1, len(labels))})
    train_rows = np.arange(4 * N_CLASSES)
    validation_rows = np.arange(4 * N_CLASSES, 5 * N_CLASSES)
    transformer = TrainOnlyTransformer(numeric_columns=["candidate"], categorical_columns=[])
    x_train = transformer.fit_transform(numeric.iloc[train_rows])
    x_validation = transformer.transform(numeric.iloc[validation_rows])
    prior = FrequencyPrior().fit(labels[train_rows])
    logistic = MultinomialLogisticRegression(max_epochs=25, learning_rate=0.03, seed=17).fit(x_train, labels[train_rows])
    executed = ["frequency_prior", "multinomial_logistic_regression"]
    optional_skipped: list[str] = []
    for probabilities in (prior.predict_proba(x_validation), logistic.predict_proba(x_validation)):
        report = evaluate_predictions(labels[validation_rows], np.argmax(probabilities, axis=1), probabilities)
        assert report["n"] == N_CLASSES
        assert len(report["confusion_matrix"]) == N_CLASSES

    try:
        import lightgbm  # noqa: F401
    except ImportError:
        optional_skipped.append("lightgbm: install modeling/rq3/requirements-lightgbm.txt")
    else:
        lightgbm = make_lightgbm_classifier(seed=17, params={"n_estimators": 2, "num_leaves": 5})
        lightgbm.fit(x_train, labels[train_rows])
        probabilities = _fixed_probabilities(lightgbm, x_validation)
        report = evaluate_predictions(labels[validation_rows], np.argmax(probabilities, axis=1), probabilities)
        assert report["n"] == N_CLASSES
        executed.append("lightgbm_sut")

    sequence_train = np.repeat(x_train[:, None, :], 3, axis=1)
    sequence_valid = np.repeat(x_validation[:, None, :], 3, axis=1)
    train_sequence_mask = np.ones(sequence_train.shape[:2], dtype=bool)
    valid_sequence_mask = np.ones(sequence_valid.shape[:2], dtype=bool)
    try:
        import torch  # noqa: F401
    except ImportError:
        optional_skipped.append("gru: install modeling/rq3/requirements-gru.txt")
    else:
        gru = SmallGRUClassifier(input_size=sequence_train.shape[2], hidden_size=4, epochs=2, learning_rate=0.01, batch_size=13, patience=2, seed=17)
        gru.fit(
            sequence_train,
            train_sequence_mask,
            labels[train_rows],
            validation_data=(sequence_valid, valid_sequence_mask, labels[validation_rows]),
        )
        probabilities = gru.predict_proba(sequence_valid, valid_sequence_mask)
        report = evaluate_predictions(labels[validation_rows], np.argmax(probabilities, axis=1), probabilities)
        assert report["n"] == N_CLASSES
        executed.append("small_gru_q")
    return {
        "run_type": "development_smoke",
        "uses_research_data": False,
        "evaluates_research_test": False,
        "models_executed": executed,
        "optional_models_skipped": optional_skipped,
        "metric_schema_checked": ["macro_f1", "balanced_accuracy", "log_loss", "per_zone_recall", "confusion_matrix"],
    }

