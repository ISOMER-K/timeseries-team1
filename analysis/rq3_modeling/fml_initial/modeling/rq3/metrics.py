"""Shared fixed-order 13-zone evaluation functions and JSON-safe artifacts."""

from __future__ import annotations

import numpy as np

from .schema import CLASS_TO_ZONE, N_CLASSES, RAW_ZONES


def evaluate_predictions(y_true, y_pred, probabilities) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if y_true.ndim != 1 or y_pred.shape != y_true.shape:
        raise ValueError("y_true and y_pred must be equal-length one-dimensional arrays")
    if probabilities.shape != (len(y_true), N_CLASSES):
        raise ValueError(f"probabilities must have shape (n, {N_CLASSES})")
    if not len(y_true):
        raise ValueError("cannot evaluate an empty split")
    if np.any((y_true < 0) | (y_true >= N_CLASSES)) or np.any((y_pred < 0) | (y_pred >= N_CLASSES)):
        raise ValueError("class indices must lie in 0..12")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("probabilities must be finite and non-negative")
    sums = probabilities.sum(axis=1)
    if np.any(sums <= 0):
        raise ValueError("each probability row must have positive sum")
    probabilities = probabilities / sums[:, None]

    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)
    support = confusion.sum(axis=1)
    true_positive = np.diag(confusion)
    predicted_count = confusion.sum(axis=0)
    recall = np.divide(true_positive, support, out=np.full(N_CLASSES, np.nan), where=support > 0)
    precision = np.divide(true_positive, predicted_count, out=np.zeros(N_CLASSES, dtype=float), where=predicted_count > 0)
    f1 = np.divide(2 * precision * np.nan_to_num(recall), precision + np.nan_to_num(recall), out=np.zeros(N_CLASSES), where=(precision + np.nan_to_num(recall)) > 0)
    eps = np.finfo(np.float64).eps
    log_loss = float(-np.mean(np.log(np.clip(probabilities[np.arange(len(y_true)), y_true], eps, 1.0))))
    observed = support > 0
    return {
        "n": int(len(y_true)),
        "macro_f1": float(np.mean(f1)),
        "balanced_accuracy": float(np.mean(recall[observed])),
        "log_loss": log_loss,
        "per_zone_recall": {str(CLASS_TO_ZONE[i]): (float(recall[i]) if support[i] else None) for i in range(N_CLASSES)},
        "per_zone_support": {str(CLASS_TO_ZONE[i]): int(support[i]) for i in range(N_CLASSES)},
        "confusion_matrix": confusion.tolist(),
        "confusion_matrix_class_order": list(RAW_ZONES),
    }

