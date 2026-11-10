"""Leakage-conscious helpers for the E1 frequency and logistic baselines.

The multinomial logistic solver is implemented with NumPy so the E1 notebook can
run in the project's light-weight kernel without adding an environment package.
Its objective and regularization settings are recorded by the experiment runner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np


FORBIDDEN_FEATURES = {
    "pitch_uid", "video_id", "game_pk", "zone_source_raw", "zone_id", "outside",
    "pitch_result_source", "release_speed", "plate_x", "plate_z",
}
PRE_PITCH_CONTEXT_ALLOWLIST = (
    "balls", "strikes", "outs_when_up", "stand", "p_throws", "inning", "inning_topbot",
    "on_1b", "on_2b", "on_3b", "home_score", "away_score", "bat_score", "fld_score",
)


def _numeric_value(value) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if np.isfinite(result) else float("nan")


def validate_feature_names(feature_names: Iterable[str]) -> None:
    forbidden = FORBIDDEN_FEATURES.intersection(str(name) for name in feature_names)
    if forbidden:
        raise ValueError("forbidden model feature(s): " + ", ".join(sorted(forbidden)))


def validate_context_allowlist(feature_names: Iterable[str]) -> None:
    names = tuple(str(name) for name in feature_names)
    if len(names) != len(set(names)):
        raise ValueError("context feature names contain duplicates")
    unexpected = set(names) - set(PRE_PITCH_CONTEXT_ALLOWLIST)
    if unexpected:
        raise ValueError("context feature(s) outside the pre-pitch allowlist: " + ", ".join(sorted(unexpected)))
    validate_feature_names(names)


@dataclass(frozen=True)
class MixedFeatureEncoder:
    """Train-fitted scaling and one-hot encoding for small tabular baselines."""

    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    numeric_means: Mapping[str, float]
    numeric_scales: Mapping[str, float]
    categorical_levels: Mapping[str, tuple[str, ...]]

    @classmethod
    def fit(
        cls,
        train_rows: Sequence[Mapping[str, object]],
        *,
        numeric_features: Sequence[str],
        categorical_features: Sequence[str],
    ) -> "MixedFeatureEncoder":
        if not train_rows:
            raise ValueError("cannot fit feature encoder on an empty training set")
        numeric = tuple(str(name) for name in numeric_features)
        categorical = tuple(str(name) for name in categorical_features)
        validate_feature_names((*numeric, *categorical))
        if set(numeric) & set(categorical):
            raise ValueError("a feature cannot be both numeric and categorical")
        means: dict[str, float] = {}
        scales: dict[str, float] = {}
        for name in numeric:
            values = np.asarray([_numeric_value(row.get(name)) for row in train_rows], dtype=float)
            finite = values[np.isfinite(values)]
            if not len(finite):
                means[name] = 0.0
                scales[name] = 1.0
                continue
            means[name] = float(finite.mean())
            scale = float(finite.std())
            scales[name] = scale if scale > 1e-12 else 1.0
        levels: dict[str, tuple[str, ...]] = {}
        for name in categorical:
            observed = {
                str(row.get(name)).strip()
                for row in train_rows
                if row.get(name) is not None and str(row.get(name)).strip()
            }
            levels[name] = tuple(sorted(observed))
        return cls(numeric, categorical, means, scales, levels)

    @property
    def n_features_out(self) -> int:
        return len(self.numeric_features) + sum(
            len(self.categorical_levels[name]) + 2 for name in self.categorical_features
        )

    @property
    def feature_names_out(self) -> tuple[str, ...]:
        names = list(self.numeric_features)
        for name in self.categorical_features:
            names.extend(f"{name}={level}" for level in self.categorical_levels[name])
            names.extend((f"{name}=__MISSING__", f"{name}=__UNKNOWN__"))
        return tuple(names)

    def transform(self, rows: Sequence[Mapping[str, object]]) -> np.ndarray:
        matrix = np.zeros((len(rows), self.n_features_out), dtype=np.float64)
        column = 0
        for name in self.numeric_features:
            values = np.asarray([_numeric_value(row.get(name)) for row in rows], dtype=float)
            values[~np.isfinite(values)] = self.numeric_means[name]
            matrix[:, column] = (values - self.numeric_means[name]) / self.numeric_scales[name]
            column += 1
        for name in self.categorical_features:
            levels = self.categorical_levels[name]
            lookup = {level: index for index, level in enumerate(levels)}
            missing_column = len(levels)
            unknown_column = len(levels) + 1
            for row_index, row in enumerate(rows):
                raw = row.get(name)
                value = "" if raw is None else str(raw).strip()
                if not value:
                    matrix[row_index, column + missing_column] = 1.0
                else:
                    matrix[row_index, column + lookup.get(value, unknown_column)] = 1.0
            column += len(levels) + 2
        if not np.isfinite(matrix).all():
            raise ValueError("encoded features contain a non-finite value")
        return matrix


def majority_class(y: np.ndarray) -> int:
    labels = np.asarray(y, dtype=np.int64)
    if labels.ndim != 1 or not len(labels) or np.any(labels < 0):
        raise ValueError("y must be a non-empty vector of non-negative integer class IDs")
    counts = np.bincount(labels)
    return int(np.flatnonzero(counts == counts.max())[0])


def frequency_prior(y: np.ndarray, n_classes: int) -> np.ndarray:
    labels = np.asarray(y, dtype=np.int64)
    if labels.ndim != 1 or not len(labels) or n_classes <= 1:
        raise ValueError("y must be non-empty and n_classes must exceed one")
    if np.any(labels < 0) or np.any(labels >= n_classes):
        raise ValueError("y contains a class outside the fixed label order")
    return np.bincount(labels, minlength=n_classes).astype(np.float64) / len(labels)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class MultinomialLogisticModel:
    weights: np.ndarray
    n_features: int
    n_classes: int
    n_iter: int
    converged: bool
    final_gradient_norm: float

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        features = np.asarray(x, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != self.n_features:
            raise ValueError("predict features do not match the fitted feature dimension")
        design = np.column_stack((np.ones(len(features)), features))
        probabilities = _softmax(design @ self.weights)
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("logistic probabilities are not finite")
        return probabilities

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)


def multinomial_objective_gradient_hessian(
    x: np.ndarray,
    y: np.ndarray,
    weights_reduced: np.ndarray,
    *,
    n_classes: int,
    l2: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return objective, gradient and Hessian for the reference-class solver."""
    features = np.asarray(x, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    weights = np.asarray(weights_reduced, dtype=np.float64)
    if features.ndim != 2 or labels.shape != (len(features),) or not len(features):
        raise ValueError("x and y must have compatible non-empty row dimensions")
    if weights.shape != (features.shape[1] + 1, n_classes - 1):
        raise ValueError("weights do not match the reference-class parameterization")
    if not np.isfinite(features).all() or not np.isfinite(weights).all():
        raise ValueError("x and weights must be finite")
    if np.any(labels < 0) or np.any(labels >= n_classes) or not np.isfinite(l2) or l2 < 0:
        raise ValueError("y or l2 falls outside the supported range")
    n_rows = len(features)
    design = np.column_stack((np.ones(n_rows), features))
    partial_logits = design @ weights
    logits = np.column_stack((partial_logits, np.zeros(n_rows, dtype=np.float64)))
    probabilities = _softmax(logits)
    one_hot = np.eye(n_classes, dtype=np.float64)[labels]
    log_norm = np.logaddexp.reduce(logits, axis=1)
    data_loss = float(np.mean(log_norm - logits[np.arange(n_rows), labels]))
    penalty_mask = np.ones((features.shape[1] + 1, 1), dtype=np.float64)
    penalty_mask[0, 0] = 0.0
    penalty = 0.5 * l2 * float(np.sum((weights * penalty_mask) ** 2))
    objective = data_loss + penalty
    gradient = design.T @ (probabilities[:, :-1] - one_hot[:, :-1]) / n_rows
    gradient += l2 * weights * penalty_mask
    reduced_probabilities = probabilities[:, :-1]
    covariance = -reduced_probabilities[:, :, None] * reduced_probabilities[:, None, :]
    diagonal = np.arange(n_classes - 1)
    covariance[:, diagonal, diagonal] += reduced_probabilities
    hessian_blocks = np.einsum("ij,il,ikm->jklm", design, design, covariance, optimize=True) / n_rows
    hessian = hessian_blocks.reshape(weights.size, weights.size)
    regularizer = np.repeat(penalty_mask[:, 0], n_classes - 1)
    hessian.flat[::weights.size + 1] += l2 * regularizer
    return objective, gradient, hessian


def fit_multinomial_logistic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_classes: int,
    l2: float = 1e-3,
    max_iter: int = 2000,
    tolerance: float = 1e-7,
) -> MultinomialLogisticModel:
    """Fit deterministic L2 multinomial logistic regression by batch descent.

    The objective is mean cross entropy + ``l2/2 * ||W||²``; only feature
    coefficients are penalized, not the intercept. A reference-class
    parameterization and damped Newton steps provide a deterministic convex
    multinomial fit without an external optimizer dependency.
    """
    features = np.asarray(x, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    if features.ndim != 2 or not len(features) or len(features) != len(labels):
        raise ValueError("x and y must have compatible non-empty row dimensions")
    if not np.isfinite(features).all() or n_classes <= 1:
        raise ValueError("x must be finite and n_classes must exceed one")
    if np.any(labels < 0) or np.any(labels >= n_classes):
        raise ValueError("y contains a class outside the fixed label order")
    if not np.isfinite(l2) or l2 < 0 or max_iter < 1 or tolerance <= 0:
        raise ValueError("invalid logistic solver settings")
    n_rows, n_features = features.shape
    design = np.column_stack((np.ones(n_rows), features))
    weights_reduced = np.zeros((n_features + 1, n_classes - 1), dtype=np.float64)
    value, _, _ = multinomial_objective_gradient_hessian(
        features, labels, weights_reduced, n_classes=n_classes, l2=l2
    )
    gradient_norm = float("inf")
    converged = False
    iteration = 0
    for iteration in range(1, max_iter + 1):
        value, gradient_matrix, hessian = multinomial_objective_gradient_hessian(
            features, labels, weights_reduced, n_classes=n_classes, l2=l2
        )
        gradient = gradient_matrix.ravel()
        gradient_norm = float(np.linalg.norm(gradient))
        if gradient_norm <= tolerance:
            converged = True
            break
        # The reference class removes the softmax common-offset singularity.
        hessian.flat[::gradient.size + 1] += 1e-10
        try:
            direction = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            direction = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        directional = float(gradient @ direction)
        if directional <= 0 or not np.isfinite(directional):
            break
        step = 1.0
        accepted = False
        while step >= 1e-12:
            candidate = weights_reduced - step * direction.reshape(weights_reduced.shape)
            candidate_value, _, _ = multinomial_objective_gradient_hessian(
                features, labels, candidate, n_classes=n_classes, l2=l2
            )
            if candidate_value <= value - 1e-4 * step * directional:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            converged = gradient_norm <= max(tolerance * 10, 1e-7)
            break
        weights_reduced = candidate
        value = candidate_value
    weights = np.column_stack((weights_reduced, np.zeros(n_features + 1, dtype=np.float64)))
    return MultinomialLogisticModel(
        weights=weights,
        n_features=n_features,
        n_classes=n_classes,
        n_iter=iteration,
        converged=converged,
        final_gradient_norm=gradient_norm,
    )


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray | None,
    *,
    labels: Sequence[int],
    probabilities_available: bool,
) -> dict:
    truth = np.asarray(y_true, dtype=np.int64)
    predicted = np.asarray(y_pred, dtype=np.int64)
    fixed_labels = tuple(int(value) for value in labels)
    if truth.ndim != 1 or predicted.shape != truth.shape or not len(truth):
        raise ValueError("truth and predicted labels must be compatible non-empty vectors")
    if len(set(fixed_labels)) != len(fixed_labels) or not fixed_labels:
        raise ValueError("fixed labels must be non-empty and unique")
    if not set(truth).issubset(fixed_labels) or not set(predicted).issubset(fixed_labels):
        raise ValueError("truth or predictions fall outside the fixed label order")
    index = {label: position for position, label in enumerate(fixed_labels)}
    confusion = np.zeros((len(fixed_labels), len(fixed_labels)), dtype=np.int64)
    for actual, estimate in zip(truth, predicted):
        confusion[index[int(actual)], index[int(estimate)]] += 1
    per_class = []
    recalls = []
    f1_values = []
    for position, label in enumerate(fixed_labels):
        support = int(confusion[position].sum())
        predicted_count = int(confusion[:, position].sum())
        true_positive = int(confusion[position, position])
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({
            "class_id": label,
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
        f1_values.append(f1)
        if support:
            recalls.append(recall)
    loss = None
    if probabilities_available:
        probs = np.asarray(probabilities, dtype=np.float64)
        if probs.shape != (len(truth), len(fixed_labels)) or not np.isfinite(probs).all():
            raise ValueError("probability matrix does not match rows and fixed labels")
        if np.any(probs < 0) or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-8):
            raise ValueError("probabilities must be non-negative and sum to one per row")
        losses = [
            -np.log(max(float(probs[row, index[int(label)]]), 1e-15))
            for row, label in enumerate(truth)
        ]
        loss = float(np.mean(losses))
    return {
        "accuracy": float(np.trace(confusion) / len(truth)),
        "macro_f1": float(np.mean(f1_values)),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
        "log_loss": loss,
        "support": int(len(truth)),
        "per_class": per_class,
        "confusion": confusion,
    }
