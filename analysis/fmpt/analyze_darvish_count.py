"""Summarize Darvish's fastball–slider selection by the pre-pitch count."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import NamedTuple

from run_darvish import N_RESAMPLES, is_true, read_rows, write_rows

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


FS_EXCLUSIONS = {"fs_ankle_high", "fs_missing", "fs_early", "fs_late"}


class Pitch(NamedTuple):
    game: str
    balls: int
    strikes: int
    slider: bool
    video_id: str


def load_pitches(input_path, split_file):
    pair = input_path / "ff_vs_sl"
    pitches = read_rows(pair / "pitch_table.csv")
    train_games = {row["game_pk"] for row in read_rows(split_file) if row["split"] == "train"}
    context_rows = read_rows(pair / "features/pitch_context_M0b.csv")
    context = {row["video_id"]: row for row in context_rows}
    if len(context) != len(context_rows) or len({row["video_id"] for row in pitches}) != len(pitches):
        raise ValueError("Pitch and context IDs must be unique")

    main, excluded = [], []
    for row in pitches:
        if row["split"] != "train" or int(row["season"]) not in range(2019, 2024):
            continue
        is_main = is_true(row["include_main_same_season"])
        if not is_main and row["final_stage"] not in FS_EXCLUSIONS:
            continue
        meta = context[row["video_id"]]
        game = row["game_pk"]
        if game not in train_games or meta["game_pk"] != game:
            raise ValueError(f"Unexpected game for {row['video_id']}")
        balls, strikes = float(meta["balls"]), float(meta["strikes"])
        if balls not in range(4) or strikes not in range(3) or row["pitch_type_raw"] not in {"FF", "SL"}:
            raise ValueError(f"Invalid count or pitch class for {row['video_id']}")
        selected = main if is_main else excluded
        selected.append(Pitch(game, int(balls), int(strikes), row["pitch_type_raw"] == "SL", row["video_id"]))
    return main, main + excluded


def matched_effects(pitches):
    grouped = defaultdict(lambda: ([], []))
    for pitch in pitches:
        grouped[pitch.game, pitch.strikes][pitch.balls >= 2].append(pitch.slider)

    by_strikes = defaultdict(dict)
    by_game = defaultdict(list)
    for (game, strikes), (low, high) in grouped.items():
        if low and high:
            difference = mean(high) - mean(low)
            by_strikes[strikes][game] = difference
            by_game[game].append(difference)
    return {"all": {game: mean(effects) for game, effects in by_game.items()}, **by_strikes}


def summarize(cohort, pitches):
    rows = []
    rng = np.random.default_rng(20261212)
    for strikes, effects in matched_effects(pitches).items():
        values = np.array([effects[game] for game in sorted(effects)]) * 100
        indices = rng.integers(len(values), size=(N_RESAMPLES, len(values)))
        lo, hi = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
        rows.append(dict(cohort=cohort, strikes=strikes, pitches=len(pitches),
                         games=len({pitch.game for pitch in pitches}), matched_games=len(values),
                         difference_pp=values.mean(), ci_low_pp=lo, ci_high_pp=hi))
    return rows


def plot_heatmap(pitches, effect, output):
    totals = np.zeros((3, 4), dtype=int)
    sliders = np.zeros_like(totals)
    for pitch in pitches:
        totals[pitch.strikes, pitch.balls] += 1
        sliders[pitch.strikes, pitch.balls] += pitch.slider
    rates = np.divide(sliders, totals, out=np.full_like(totals, np.nan, dtype=float), where=totals > 0)
    figure, axis = plt.subplots(figsize=(9.5, 5.4))
    figure.subplots_adjust(left=.12, right=.91, top=.75, bottom=.24)
    navy = "#15293c"
    figure.text(.12, .91, "Darvish’s slider share by ball–strike count",
                fontsize=20, fontweight="bold", color=navy)
    figure.text(.12, .83, f"2019–2023 training games  |  {effect['games']} games  |  "
                f"{totals.sum() - sliders.sum()} four-seam fastballs and {sliders.sum()} sliders",
                fontsize=11, color="#485e72")
    heatmap = axis.imshow(rates, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    axis.set(xticks=range(4), yticks=range(3), xlabel="Balls", ylabel="Strikes")
    axis.tick_params(length=0, labelsize=11)
    axis.set_xticks(np.arange(5) - .5, minor=True)
    axis.set_yticks(np.arange(4) - .5, minor=True)
    axis.grid(which="minor", color="white", linewidth=2.5)
    axis.tick_params(which="minor", length=0)
    axis.spines[:].set_visible(False)
    for strikes, balls in np.ndindex(rates.shape):
        rate = rates[strikes, balls]
        color = "white" if rate >= .58 else navy
        label = f"{rate:.1%}" if totals[strikes, balls] else "—"
        axis.text(balls, strikes - .11, label, ha="center", va="center",
                  fontsize=20, fontweight="bold", color=color)
        axis.text(balls, strikes + .21, f"{sliders[strikes, balls]}/{totals[strikes, balls]}",
                  ha="center", va="center", fontsize=10, color=color)
    legend = figure.colorbar(heatmap, ax=axis, shrink=.98, pad=.035, ticks=np.linspace(0, 1, 5),
                            format=PercentFormatter(xmax=1))
    legend.outline.set_visible(False)
    legend.ax.tick_params(length=0)
    figure.text(.12, .09, f"Within the same game and strike count, slider share was "
                f"{effect['difference_pp']:.1f} pp higher at 2–3 balls",
                fontsize=11, fontweight="bold", color=navy)
    figure.text(.12, .047, f"Compared with 0–1 balls across {effect['matched_games']} eligible games. "
                "Each cell shows sliders / (fastballs + sliders).", fontsize=9, color="#485e72")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, facecolor="white")
    plt.close(figure)
    return [dict(balls=b, strikes=s, sliders=sliders[s, b], pitches=totals[s, b], slider_share=rates[s, b])
            for s, b in np.ndindex(rates.shape)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline, expanded = load_pitches(args.input, args.split_file)
    main_rows = summarize("main", baseline)
    qc_rows = summarize("with_fs_exclusions", expanded)
    estimate = next(row for row in main_rows if row["strikes"] == "all")
    cells = plot_heatmap(baseline, estimate, args.output / "figures/ff_vs_sl_slider_rate_by_count.png")
    write_rows(args.output / "tables/ff_vs_sl_count_cells.csv", cells)
    write_rows(args.output / "tables/ff_vs_sl_count_within_game.csv", main_rows + qc_rows)


if __name__ == "__main__":
    main()
