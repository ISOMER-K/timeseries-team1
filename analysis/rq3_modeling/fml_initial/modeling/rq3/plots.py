"""Research-facing plots for locked split support and RQ3 evaluation artifacts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import RAW_ZONES


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install matplotlib to render RQ3 plots") from exc
    return plt


def plot_split_distribution(manifest: pd.DataFrame):
    """Show per-zone pitch counts and within-split proportions side by side."""
    plt = _pyplot()
    splits = ["train", "validation", "test"]
    colors = {"train": "#2563eb", "validation": "#f59e0b", "test": "#16a34a"}
    counts = pd.crosstab(manifest["zone_source_raw"].astype(int), manifest["split"]).reindex(index=RAW_ZONES, columns=splits, fill_value=0)
    proportions = counts.div(counts.sum(axis=0), axis=1)
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    x = np.arange(len(RAW_ZONES))
    width = 0.25
    for index, split in enumerate(splits):
        offset = (index - 1) * width
        axes[0].bar(x + offset, counts[split].to_numpy(), width, label=split.title(), color=colors[split])
        axes[1].bar(x + offset, proportions[split].to_numpy(), width, label=split.title(), color=colors[split])
    axes[0].set_title("Pitch support by raw zone")
    axes[0].set_ylabel("Pitches")
    axes[1].set_title("Zone share within each split")
    axes[1].set_ylabel("Share of split")
    for axis in axes:
        axis.set_xlabel("Statcast raw zone")
        axis.set_xticks(x, [str(zone) for zone in RAW_ZONES])
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    axes[0].legend(frameon=False, ncols=3)
    figure.suptitle("Locked Gerrit Cole FF split: 43 / 10 / 13 games", fontsize=14)
    return figure, axes


def plot_zone_support_heatmap(summary: dict):
    """Show pitch counts for all raw zone labels in each split."""
    plt = _pyplot()
    splits = ["train", "validation", "test"]
    matrix = np.asarray([[summary["raw_zone_counts"][split][zone] for zone in RAW_ZONES] for split in splits])
    figure, axis = plt.subplots(figsize=(13, 3.3), constrained_layout=True)
    image = axis.imshow(matrix, aspect="auto", cmap="Blues")
    axis.set_yticks(np.arange(len(splits)), [split.title() for split in splits])
    axis.set_xticks(np.arange(len(RAW_ZONES)), [str(zone) for zone in RAW_ZONES])
    axis.set_xlabel("Statcast raw zone")
    axis.set_title("Pitch support across fixed 13-zone target")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(int(matrix[row, column])), ha="center", va="center", color="black")
    figure.colorbar(image, ax=axis, label="Pitches")
    return figure, axis


def plot_confusion_matrix(metrics: dict, *, normalize: bool = True):
    """Plot a shared 13-zone confusion matrix in raw Statcast label order."""
    plt = _pyplot()
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.float64)
    if matrix.shape != (len(RAW_ZONES), len(RAW_ZONES)):
        raise ValueError("confusion matrix must have fixed 13x13 shape")
    if normalize:
        row_totals = matrix.sum(axis=1, keepdims=True)
        shown = np.divide(matrix, row_totals, out=np.zeros_like(matrix), where=row_totals > 0)
        title, colorbar = "Confusion matrix (row normalized)", "Recall share"
    else:
        shown = matrix
        title, colorbar = "Confusion matrix (counts)", "Pitches"
    figure, axis = plt.subplots(figsize=(9, 8), constrained_layout=True)
    image = axis.imshow(shown, cmap="Blues", vmin=0)
    axis.set_xticks(np.arange(13), [str(zone) for zone in RAW_ZONES], rotation=45)
    axis.set_yticks(np.arange(13), [str(zone) for zone in RAW_ZONES])
    axis.set_xlabel("Predicted raw zone")
    axis.set_ylabel("True raw zone")
    axis.set_title(title)
    threshold = float(np.nanmax(shown)) * 0.55 if shown.size else 0.0
    for row in range(13):
        for column in range(13):
            value = shown[row, column]
            label = f"{value:.2f}" if normalize else f"{int(value)}"
            axis.text(column, row, label, ha="center", va="center", fontsize=8, color="white" if value > threshold else "black")
    figure.colorbar(image, ax=axis, label=colorbar)
    return figure, axis


def plot_per_zone_recall(metrics: dict):
    """Show raw-zone recall with support and an explicit marker for absent classes."""
    plt = _pyplot()
    recalls = metrics["per_zone_recall"]
    support = metrics["per_zone_support"]
    values = [recalls[str(zone)] for zone in RAW_ZONES]
    heights = [float(value) if value is not None else 0.0 for value in values]
    labels = [str(zone) for zone in RAW_ZONES]
    y = np.arange(len(RAW_ZONES))
    figure, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    bars = axis.barh(y, heights, color="#2563eb")
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.set_xlim(0, 1.05)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Statcast raw zone")
    axis.set_title("Per-zone recall and evaluation support")
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    for index, (bar, value, zone) in enumerate(zip(bars, values, RAW_ZONES)):
        text = f"n/a (n=0)" if value is None else f"{float(value):.2f} (n={support[str(zone)]})"
        axis.text(max(bar.get_width(), 0.0) + 0.02, index, text, va="center")
    return figure, axis


def plot_metric_comparison(metrics_by_model: dict[str, dict]):
    """Compare validation macro F1, balanced accuracy, and log loss."""
    plt = _pyplot()
    models = list(metrics_by_model)
    if not models:
        raise ValueError("provide at least one model metric artifact")
    metrics = ["macro_f1", "balanced_accuracy", "log_loss"]
    labels = ["Macro F1", "Balanced accuracy", "Log loss"]
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for axis, metric, label in zip(axes, metrics, labels):
        values = [float(metrics_by_model[model][metric]) for model in models]
        axis.bar(models, values, color="#2563eb")
        axis.set_title(label)
        axis.tick_params(axis="x", rotation=30)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.set_ylabel("Lower is better" if metric == "log_loss" else "Higher is better")
    figure.suptitle("RQ3 validation metrics (same pitches and 13-zone evaluation)", fontsize=14)
    return figure, axes

