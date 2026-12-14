"""E6-only Validation pairing and game-cluster bootstrap utilities."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np

from baselines import classification_metrics


TARGET_LABELS = {"zone_id": tuple(range(13)), "outside": (0, 1)}


def normalize_prediction(row: Mapping, *, stage: str, split: str = "validation") -> dict:
    """Normalize stage-specific prediction CSV field names without reading labels."""
    if split != "validation":
        raise ValueError("E6 accepts Validation predictions only")
    target = str(row.get("target", ""))
    if target not in TARGET_LABELS:
        raise ValueError(f"E6 prediction target is unsupported: {target!r}")
    pitch_uid = str(row.get("pitch_uid", ""))
    game_pk = str(row.get("game_pk", ""))
    if not pitch_uid or not game_pk:
        raise ValueError("E6 predictions require nonempty pitch_uid and game_pk")
    y_true = row.get("y_true", row.get("true_label"))
    y_pred = row.get("y_pred", row.get("predicted_label"))
    if y_true in (None, "") or y_pred in (None, ""):
        raise ValueError("E6 prediction row is missing true or predicted class")
    labels = TARGET_LABELS[target]
    probabilities = None
    available_flag = row.get("probabilities_available")
    if available_flag is None:
        available = all(row.get(f"probability_{index}") not in (None, "") for index in range(len(labels)))
    else:
        available = str(available_flag).strip().lower() in {"true", "1", "yes"}
    if available:
        probabilities = np.asarray([float(row[f"probability_{index}"]) for index in range(len(labels))], dtype=np.float64)
        if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0, atol=1e-6):
            raise ValueError("E6 prediction probabilities are malformed")
    return {
        "stage": stage,
        "model_id": str(row.get("model_id", "")),
        "input_code": str(row.get("input_code", "")),
        "target": target,
        "split": split,
        "pitch_uid": pitch_uid,
        "game_pk": game_pk,
        "y_true": int(y_true),
        "y_pred": int(y_pred),
        "probabilities": probabilities,
        "probabilities_available": probabilities is not None,
    }


def validate_unique_conditions(rows: Sequence[Mapping]) -> None:
    keys = [(row["stage"], row["model_id"], row["input_code"], row["target"], row["pitch_uid"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("E6 prediction inputs contain duplicate condition/pitch rows")


def common_pitch_ids(rows: Sequence[Mapping], *, target: str) -> set[str]:
    """Return the pitch intersection across every available condition for a target."""
    condition_ids: dict[tuple, set[str]] = defaultdict(set)
    for row in rows:
        if row["target"] != target:
            continue
        condition = (row["stage"], row["model_id"], row["input_code"])
        condition_ids[condition].add(row["pitch_uid"])
    if not condition_ids:
        raise ValueError(f"E6 has no Validation prediction conditions for target {target}")
    return set.intersection(*condition_ids.values())


def select_condition_rows(
    rows: Sequence[Mapping], *, stage: str, model_id: str, input_code: str, target: str,
) -> list[dict]:
    selected = [dict(row) for row in rows if (
        row["stage"], row["model_id"], row["input_code"], row["target"], row["split"]
    ) == (stage, model_id, input_code, target, "validation")]
    if not selected:
        raise KeyError(f"E6 condition not found: {stage}/{model_id}/{input_code}/{target}")
    ids = [row["pitch_uid"] for row in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("E6 condition has duplicate pitch IDs")
    return selected


def align_pair(left_rows: Sequence[Mapping], right_rows: Sequence[Mapping]) -> tuple[list[dict], list[dict]]:
    left_by_id = {str(row["pitch_uid"]): dict(row) for row in left_rows}
    right_by_id = {str(row["pitch_uid"]): dict(row) for row in right_rows}
    if len(left_by_id) != len(left_rows) or len(right_by_id) != len(right_rows):
        raise ValueError("E6 pair rows must have unique pitch IDs")
    common = sorted(set(left_by_id) & set(right_by_id))
    if not common:
        raise ValueError("E6 paired comparison has no common Validation pitches")
    left = [left_by_id[pitch] for pitch in common]
    right = [right_by_id[pitch] for pitch in common]
    for lrow, rrow in zip(left, right):
        if lrow["target"] != rrow["target"] or lrow["y_true"] != rrow["y_true"]:
            raise ValueError("E6 paired labels differ for the same pitch")
        if lrow["game_pk"] != rrow["game_pk"]:
            raise ValueError("E6 paired game_pk differs for the same pitch")
    return left, right


def _confusion(rows: Sequence[Mapping], labels: Sequence[int]) -> np.ndarray:
    index = {int(label): position for position, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for row in rows:
        truth, predicted = int(row["y_true"]), int(row["y_pred"])
        if truth not in index or predicted not in index:
            raise ValueError("E6 fixed labels do not cover a prediction")
        matrix[index[truth], index[predicted]] += 1
    return matrix


def _macro_f1_from_confusion(matrices: np.ndarray) -> np.ndarray:
    values = np.asarray(matrices, dtype=np.float64)
    true_positive = np.diagonal(values, axis1=-2, axis2=-1)
    false_positive = values.sum(axis=-2) - true_positive
    false_negative = values.sum(axis=-1) - true_positive
    denominator = 2.0 * true_positive + false_positive + false_negative
    f1 = np.divide(2.0 * true_positive, denominator, out=np.zeros_like(true_positive), where=denominator > 0)
    return f1.mean(axis=-1)


def _logloss(rows: Sequence[Mapping], labels: Sequence[int]) -> float | None:
    if not rows or not all(row.get("probabilities_available") for row in rows):
        return None
    index = {int(label): column for column, label in enumerate(labels)}
    losses = []
    for row in rows:
        probs = np.asarray(row["probabilities"], dtype=np.float64)
        losses.append(-np.log(max(float(probs[index[int(row["y_true"])] ]), 1e-15)))
    return float(np.mean(losses))


def paired_game_bootstrap(
    left_rows: Sequence[Mapping],
    right_rows: Sequence[Mapping],
    *,
    target: str,
    replicates: int = 10_000,
    seed: int = 20261110,
) -> dict:
    """Pair predictions and resample whole Validation games with replacement."""
    if target not in TARGET_LABELS:
        raise ValueError(f"unknown E6 target: {target!r}")
    if replicates < 100:
        raise ValueError("E6 game bootstrap requires at least 100 replicates")
    left, right = align_pair(left_rows, right_rows)
    labels = TARGET_LABELS[target]
    games = sorted({str(row["game_pk"]) for row in left})
    if len(games) < 2:
        raise ValueError("E6 game-cluster bootstrap requires at least two games")
    paired_probabilities_available = all(
        row.get("probabilities_available") for row in (*left, *right)
    )
    left_confusions = []
    right_confusions = []
    left_loss_sum, right_loss_sum, pitch_count = [], [], []
    for game in games:
        left_game = [row for row in left if str(row["game_pk"]) == game]
        right_game = [row for row in right if str(row["game_pk"]) == game]
        if len(left_game) != len(right_game):
            raise ValueError("E6 paired rows within a game have different pitch counts")
        left_confusions.append(_confusion(left_game, labels))
        right_confusions.append(_confusion(right_game, labels))
        pitch_count.append(len(left_game))
        if paired_probabilities_available:
            left_loss_sum.append(sum(-np.log(max(float(row["probabilities"][labels.index(row["y_true"])]), 1e-15)) for row in left_game))
            right_loss_sum.append(sum(-np.log(max(float(row["probabilities"][labels.index(row["y_true"])]), 1e-15)) for row in right_game))

    left_confusions_array = np.asarray(left_confusions, dtype=np.int64)
    right_confusions_array = np.asarray(right_confusions, dtype=np.int64)
    counts_by_game = np.asarray(pitch_count, dtype=np.float64)
    rng = np.random.default_rng(seed)
    multiplicities = rng.multinomial(len(games), np.full(len(games), 1.0 / len(games)), size=replicates)
    left_boot_cm = (multiplicities @ left_confusions_array.reshape(len(games), -1)).reshape(replicates, len(labels), len(labels))
    right_boot_cm = (multiplicities @ right_confusions_array.reshape(len(games), -1)).reshape(replicates, len(labels), len(labels))
    left_macro, right_macro = _macro_f1_from_confusion(left_boot_cm), _macro_f1_from_confusion(right_boot_cm)
    macro_delta = right_macro - left_macro
    left_metric = classification_metrics(
        np.asarray([row["y_true"] for row in left]), np.asarray([row["y_pred"] for row in left]),
        np.asarray([row["probabilities"] for row in left]) if all(row.get("probabilities_available") for row in left) else None,
        labels=labels, probabilities_available=all(row.get("probabilities_available") for row in left),
    )
    right_metric = classification_metrics(
        np.asarray([row["y_true"] for row in right]), np.asarray([row["y_pred"] for row in right]),
        np.asarray([row["probabilities"] for row in right]) if all(row.get("probabilities_available") for row in right) else None,
        labels=labels, probabilities_available=all(row.get("probabilities_available") for row in right),
    )
    result = {
        "n_common_pitches": len(left), "n_validation_games": len(games),
        "left_macro_f1": left_metric["macro_f1"], "right_macro_f1": right_metric["macro_f1"],
        "delta_macro_f1_right_minus_left": right_metric["macro_f1"] - left_metric["macro_f1"],
        "bootstrap_macro_f1_ci_low": float(np.quantile(macro_delta, 0.025)),
        "bootstrap_macro_f1_ci_high": float(np.quantile(macro_delta, 0.975)),
        "bootstrap_macro_f1_fraction_positive": float(np.mean(macro_delta > 0)),
        "left_log_loss": left_metric["log_loss"], "right_log_loss": right_metric["log_loss"],
        "delta_log_loss_right_minus_left": (
            None if left_metric["log_loss"] is None or right_metric["log_loss"] is None
            else right_metric["log_loss"] - left_metric["log_loss"]
        ),
        "probabilities_available_both": bool(left_metric["log_loss"] is not None and right_metric["log_loss"] is not None),
        "bootstrap_replicates": int(replicates), "bootstrap_seed": int(seed),
        "inference_claim": "descriptive exploratory game-cluster bootstrap; Validation reused for E1-E6 selection; no multiplicity adjustment",
    }
    if left_loss_sum and right_loss_sum:
        left_losses = np.asarray(left_loss_sum, dtype=np.float64)
        right_losses = np.asarray(right_loss_sum, dtype=np.float64)
        boot_counts = multiplicities @ counts_by_game
        delta_logloss = (multiplicities @ right_losses) / boot_counts - (multiplicities @ left_losses) / boot_counts
        result.update({
            "bootstrap_log_loss_ci_low": float(np.quantile(delta_logloss, 0.025)),
            "bootstrap_log_loss_ci_high": float(np.quantile(delta_logloss, 0.975)),
        })
    else:
        result.update({"bootstrap_log_loss_ci_low": None, "bootstrap_log_loss_ci_high": None})
    return result


def per_game_macro_f1_differences(left_rows: Sequence[Mapping], right_rows: Sequence[Mapping], *, target: str) -> list[dict]:
    left, right = align_pair(left_rows, right_rows)
    labels = TARGET_LABELS[target]
    grouped_left: dict[str, list[dict]] = defaultdict(list)
    grouped_right: dict[str, list[dict]] = defaultdict(list)
    for lrow, rrow in zip(left, right):
        grouped_left[str(lrow["game_pk"])].append(lrow)
        grouped_right[str(rrow["game_pk"])].append(rrow)
    output = []
    for game in sorted(grouped_left):
        lmetric = classification_metrics(
            np.asarray([row["y_true"] for row in grouped_left[game]]),
            np.asarray([row["y_pred"] for row in grouped_left[game]]), None,
            labels=labels, probabilities_available=False,
        )
        rmetric = classification_metrics(
            np.asarray([row["y_true"] for row in grouped_right[game]]),
            np.asarray([row["y_pred"] for row in grouped_right[game]]), None,
            labels=labels, probabilities_available=False,
        )
        output.append({
            "game_pk": game, "support": len(grouped_left[game]),
            "left_macro_f1": lmetric["macro_f1"], "right_macro_f1": rmetric["macro_f1"],
            "delta_macro_f1_right_minus_left": rmetric["macro_f1"] - lmetric["macro_f1"],
        })
    return output
