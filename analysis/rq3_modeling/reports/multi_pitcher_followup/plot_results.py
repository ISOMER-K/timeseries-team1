#!/usr/bin/env python3
"""Plot saved follow-up metrics; does not load pitch-level labels or refit models."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
CONDITIONS = (
    ("B1", "NONE"), ("B2", "C"), ("T05", "C+U+T_geometry"),
    ("Q06", "D"), ("Q06", "D+"), ("Q06", "R_time"), ("Q07", "K_time"),
)
COLORS = {
    ("B1", "NONE"): "#68707d", ("B2", "C"): "#4c78a8",
    ("T05", "C+U+T_geometry"): "#f58518", ("Q06", "D"): "#54a24b",
    ("Q06", "D+"): "#e45756", ("Q06", "R_time"): "#72b7b2",
    ("Q07", "K_time"): "#b279a2",
}
DISPLAY_NAMES = {
    ("B1", "NONE"): "Training class-frequency baseline",
    ("B2", "C"): "Pre-pitch context logistic regression",
    ("T05", "C+U+T_geometry"): "Context + pose-summary Naive Bayes",
    ("Q06", "D"): "DTW-aligned geometry TCN",
    ("Q06", "D+"): "DTW geometry + time TCN",
    ("Q06", "R_time"): "Original-time geometry TCN",
    ("Q07", "K_time"): "Joint-coordinate sequence GRU",
}


def read_csv(name: str) -> list[dict[str, str]]:
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    (ROOT / "figures").mkdir(exist_ok=True)
    metrics = read_csv("test_metrics.csv")
    readable = [DISPLAY_NAMES[condition] for condition in CONDITIONS]
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "figure.dpi": 150})

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    for row, player in enumerate(("Ohtani", "Darvish")):
        for col, target in enumerate(("zone_id", "outside")):
            ax = axes[row, col]
            by_condition = {(r["model_id"], r["input_code"]): r for r in metrics
                            if r["player"] == player and r["target"] == target}
            values = [float(by_condition[c]["macro_f1"]) for c in CONDITIONS]
            low = [float(by_condition[c]["macro_f1_ci_low"]) for c in CONDITIONS]
            high = [float(by_condition[c]["macro_f1_ci_high"]) for c in CONDITIONS]
            y = np.arange(len(CONDITIONS))
            ax.errorbar(values, y, xerr=np.array([[v - lo for v, lo in zip(values, low)],
                                                  [hi - v for v, hi in zip(values, high)]]),
                        fmt="none", ecolor="#444444", capsize=3, zorder=1)
            for i, condition in enumerate(CONDITIONS):
                ax.scatter(values[i], y[i], color=COLORS[condition], s=48, edgecolor="white", zorder=2)
            ax.set_yticks(y, readable)
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.set_xlabel("Macro F1 (95% game-cluster bootstrap interval)")
            ax.set_title(f"{player} · {'13-zone' if target == 'zone_id' else 'Inside/Outside'}")
            ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Exploratory Test results by pitcher and target", fontsize=15)
    fig.savefig(ROOT / "figures" / "test_macro_f1_game_bootstrap.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    for row, player in enumerate(("Ohtani", "Darvish")):
        for col, target in enumerate(("zone_id", "outside")):
            ax = axes[row, col]
            subset = {(r["model_id"], r["input_code"]): r for r in metrics
                      if r["player"] == player and r["target"] == target}
            y = np.arange(len(CONDITIONS))
            for i, condition in enumerate(CONDITIONS):
                result = subset[condition]
                accuracy = float(result["accuracy"])
                macro_f1 = float(result["macro_f1"])
                ax.plot([macro_f1, accuracy], [i, i], color="#c7c7c7", linewidth=1, zorder=1)
                ax.scatter(macro_f1, i, color=COLORS[condition], marker="o", s=44, zorder=2)
                ax.scatter(accuracy, i, color="#30343b", marker="|", s=105, linewidth=2, zorder=3)
            ax.set_yticks(y, readable)
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.set_xlabel("Score")
            ax.set_title(f"{player} · {'13-zone' if target == 'zone_id' else 'Inside/Outside'}")
            ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Accuracy and Macro F1 on identical Test pitches (● Macro F1, | Accuracy)", fontsize=14)
    fig.savefig(ROOT / "figures" / "test_accuracy_vs_macro_f1.png", bbox_inches="tight")
    plt.close(fig)

    confusion = read_csv("confusion_matrices.csv")
    for player in ("Ohtani", "Darvish"):
        fig, axes = plt.subplots(4, 2, figsize=(12, 18), constrained_layout=True)
        for index, condition in enumerate(CONDITIONS):
            ax = axes.flat[index]
            matrix = np.zeros((13, 13), dtype=float)
            for result in confusion:
                if (result["player"] == player and result["target"] == "zone_id"
                        and (result["model_id"], result["input_code"]) == condition):
                    matrix[int(result["true_class_id"]), int(result["predicted_class_id"])] = int(result["count"])
            support = matrix.sum(axis=1)
            recall = np.divide(matrix, support[:, None], out=np.zeros_like(matrix), where=support[:, None] > 0)
            im = ax.imshow(recall, vmin=0, vmax=1, cmap="Blues", aspect="auto")
            ax.set_title(DISPLAY_NAMES[condition])
            ax.set_xlabel("Predicted class")
            ax.set_ylabel("True class")
            ax.set_xticks(range(13), range(13), fontsize=7)
            ax.set_yticks(range(13), [f"{i} (n={int(n)})" for i, n in enumerate(support)], fontsize=7)
        axes.flat[-1].axis("off")
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.72, label="Recall within each true class")
        fig.suptitle(f"{player} 13-zone Test confusion matrices (class order 0–12)", fontsize=14)
        fig.savefig(ROOT / "figures" / f"{player.lower()}_zone_confusions.png", bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 7, figsize=(19, 6), constrained_layout=True)
    for row, player in enumerate(("Ohtani", "Darvish")):
        for col, condition in enumerate(CONDITIONS):
            ax = axes[row, col]
            matrix = np.zeros((2, 2), dtype=int)
            for result in confusion:
                if (result["player"] == player and result["target"] == "outside"
                        and (result["model_id"], result["input_code"]) == condition):
                    matrix[int(result["true_class_id"]), int(result["predicted_class_id"])] = int(result["count"])
            ax.imshow(matrix, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=9)
            ax.set_title(f"{player}\n{DISPLAY_NAMES[condition]}", fontsize=8)
            ax.set_xticks([0, 1], ["inside", "outside"], rotation=45, ha="right", fontsize=7)
            ax.set_yticks([0, 1], ["inside", "outside"], fontsize=7)
            if row == 1:
                ax.set_xlabel("Predicted")
            if col == 0:
                ax.set_ylabel("True")
    fig.suptitle("Inside/Outside Test confusion matrices (counts)", fontsize=14)
    fig.savefig(ROOT / "figures" / "inside_outside_confusions.png", bbox_inches="tight")
    plt.close(fig)

    losses = read_csv("training_loss.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for row, player in enumerate(("Ohtani", "Darvish")):
        for col, target in enumerate(("zone_id", "outside")):
            ax = axes[row, col]
            subset = [result for result in losses
                      if result["player"] == player and result["target"] == target]
            grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
            for result in subset:
                grouped.setdefault((result["model_id"], result["input_code"]), []).append(result)
            for condition, series in grouped.items():
                series.sort(key=lambda result: int(result["epoch"]))
                ax.plot([int(result["epoch"]) for result in series],
                        [float(result["train_loss"]) for result in series],
                        color=COLORS[condition], label=DISPLAY_NAMES[condition])
            ax.set_title(f"{player} · {'13-zone' if target == 'zone_id' else 'Inside/Outside'}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Weighted Train cross-entropy")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
    fig.suptitle("Train loss curves (fixed 20 epochs; no Test-based selection)", fontsize=14)
    fig.savefig(ROOT / "figures" / "training_loss_curves.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
