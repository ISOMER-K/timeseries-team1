"""Estimate within-game associations with Darvish's fastball–slider selection."""

import argparse
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import stats

from analyze_darvish_count import load_pitches
from prepare_final_inputs import zip_rows
from run_darvish import write_rows

import matplotlib.pyplot as plt


CONTRASTS = {
    "batter_side": ("right_vs_left",),
    "runners": ("on_vs_empty",),
    "outs": ("one_vs_zero", "two_vs_zero"),
    "inning": ("four_to_six_vs_one_to_three", "seven_plus_vs_one_to_three"),
    "score": ("behind_vs_tied", "ahead_vs_tied"),
}
COUNT_LEVELS = tuple((balls, strikes) for strikes in range(3) for balls in range(4)
                     if (balls, strikes) != (0, 0))
FEATURE_LABELS = {
    "batter_side": "Batter handedness",
    "runners": "Runners on base",
    "outs": "Outs",
    "inning": "Inning",
    "score": "Score differential",
    "count": "Ball–strike count",
}


def design(pitches, context, count_mode):
    cells = defaultdict(list)
    for pitch in pitches:
        row = context[pitch.video_id]
        balls, strikes = float(row["balls"]), float(row["strikes"])
        if (balls, strikes) != (pitch.balls, pitch.strikes):
            raise ValueError(f"Count differs across context files for {pitch.video_id}")
        side = row["batter_side"]
        outs = float(row["outs_pre"])
        inning = float(row["inning_num"])
        runners = float(row["runners_on"])
        score = float(row["score_diff_pitcher_team"])
        if side not in {"R", "L"} or outs not in range(3) or not np.isfinite([inning, runners, score]).all():
            raise ValueError(f"Invalid pre-pitch context for {pitch.video_id}")
        values = [
            pitch.slider, side == "R", runners > 0, outs == 1, outs == 2,
            4 <= inning <= 6, inning >= 7, score < 0, score > 0,
        ]
        if count_mode == "predictor":
            values.extend((balls, strikes) == level for level in COUNT_LEVELS)
        cell = (pitch.game, pitch.balls, pitch.strikes) if count_mode == "matched" else (pitch.game,)
        cells[cell].append(values)
    cells = {key: np.asarray(rows, dtype=float) for key, rows in cells.items() if len(rows) > 1}
    centered = np.concatenate([rows - rows.mean(axis=0) for rows in cells.values()])
    games = np.repeat([key[0] for key in cells], [len(rows) for rows in cells.values()])
    return centered[:, 1:], centered[:, 0], games


def analyze(cohort, pitches, context, count_mode):
    contrasts_by_feature = dict(CONTRASTS)
    if count_mode == "predictor":
        contrasts_by_feature["count"] = tuple(f"{b}b_{s}s_vs_0b_0s" for b, s in COUNT_LEVELS)
    x, y, games = design(pitches, context, count_mode)
    n, k = x.shape
    unique_games = np.unique(games)
    g = len(unique_games)
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != k or g < 2:
        raise ValueError("The adjusted context model needs sufficient variation across games")

    # The fixed effects are nested in the game clusters.
    residual = y - x @ beta
    bread = np.linalg.inv(x.T @ x)
    score = np.array([x[games == game].T @ residual[games == game] for game in unique_games])
    covariance = (g / (g - 1)) * ((n - 1) / (n - k)) * (bread @ score.T @ score @ bread)
    margin = stats.t.ppf(.975, g - 1) * np.sqrt(np.diag(covariance))

    rows = []
    p_values = []
    offset = 0
    for feature, contrasts in contrasts_by_feature.items():
        indices = np.arange(offset, offset + len(contrasts))
        estimate = beta[indices]
        cov = covariance[np.ix_(indices, indices)]
        f_stat = estimate @ np.linalg.solve(cov, estimate) / len(indices)
        p_value = float(stats.f.sf(f_stat, len(indices), g - 1))
        p_values.append(p_value)
        for contrast, i in zip(contrasts, indices):
            rows.append(dict(cohort=cohort, input_pitches=len(pitches), compared_pitches=n,
                             compared_games=g, feature=feature, contrast=contrast,
                             difference_pp=100 * beta[i], ci_low_pp=100 * (beta[i] - margin[i]),
                             ci_high_pp=100 * (beta[i] + margin[i]), p_feature=p_value))
        offset += len(contrasts)

    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(np.asarray(p_values)[order] * np.arange(len(order), 0, -1)))
    p_by_feature = dict(zip(contrasts_by_feature, adjusted))
    for row in rows:
        row["p_feature_holm"] = p_by_feature[row["feature"]]
    return rows


def plot_context_tests(rows, output):
    p_values = {row["feature"]: row["p_feature_holm"] for row in rows}
    features = sorted(p_values, key=p_values.get)
    values = [p_values[feature] for feature in features]
    positions = np.arange(len(features))
    threshold = .05
    navy = "#15293c"
    blue = "#176c97"

    figure, axis = plt.subplots(figsize=(9.5, 5.4))
    figure.subplots_adjust(left=.28, right=.89, top=.68, bottom=.24)
    includes_count = "count" in features
    title = ("Count stood out among six game situations" if includes_count
             else "Other game situations after accounting for count")
    figure.text(.12, .92, title,
                fontsize=19, fontweight="bold", color=navy)
    figure.text(.12, .83, "Darvish  |  Four-seam fastball vs. slider",
                fontsize=11, color="#485e72")

    axis.axvspan(0, threshold, color="#e0eef5", zorder=0)
    axis.axvline(threshold, linestyle="--", color=blue, linewidth=1.25)
    axis.text(threshold, 1.03, "0.05 threshold", transform=axis.get_xaxis_transform(),
              ha="center", va="bottom", fontsize=10, color=blue)
    axis.hlines(positions, 0, 1, color="#e1e7ee", linewidth=1)
    colors = ["#b65619" if feature == "count" else blue for feature in features]
    axis.scatter(values, positions, c=colors, s=60, zorder=3)
    for value, position in zip(values, positions):
        label = "<0.001" if value < .001 else f"{value:.3f}"
        label_x = max(value, threshold)
        axis.annotate(label, (label_x, position), xytext=(9, 0),
                      textcoords="offset points", va="center", fontsize=11, color=navy)
    axis.set(xlim=(-.015, 1.12), ylim=(len(features) - .5, -.5),
             xticks=[0, .25, .5, .75, 1.0], yticks=positions,
             yticklabels=[FEATURE_LABELS[feature] for feature in features],
             xlabel="Holm-adjusted p-value")
    axis.tick_params(length=0, labelsize=11, colors=navy)
    axis.xaxis.label.set_color(navy)
    axis.spines[["left", "top", "right"]].set_visible(False)
    axis.spines["bottom"].set_color("#c7d4df")

    eligible = rows[0]
    significant = sum(p < threshold for p in values)
    figure.text(.12, .095, f"{significant} of {len(features)} variables passed the 0.05 threshold.",
                fontsize=12, fontweight="bold", color=navy)
    comparison = "Within-game comparisons" if includes_count else "Same-game, same-count comparisons"
    figure.text(.12, .048, f"{comparison}  |  {eligible['compared_pitches']} pitches "
                f"from {eligible['compared_games']} training games", fontsize=9, color="#485e72")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline, expanded = load_pitches(args.input, args.split_file)
    with ZipFile(args.archive) as archive:
        rows = zip_rows(archive, "ff_vs_sl/features/pitch_context_M0b_full.csv")
    context = {row["video_id"]: row for row in rows}
    if len(context) != len(rows):
        raise ValueError("Full context IDs must be unique")
    main_effects = analyze("main", baseline, context, "matched")
    effects = main_effects + analyze("with_fs_exclusions", expanded, context, "matched")
    write_rows(args.output / "tables/ff_vs_sl_other_context.csv", effects)
    plot_context_tests(main_effects, args.output / "figures/ff_vs_sl_other_context_adjusted.png")
    specifications = []
    for count_mode in ("predictor", "omitted"):
        for cohort, pitches in (("main", baseline), ("with_fs_exclusions", expanded)):
            rows = analyze(cohort, pitches, context, count_mode)
            specifications.extend(dict(count_mode=count_mode, **row) for row in rows)
            if count_mode == "predictor" and cohort == "main":
                plot_context_tests(rows, args.output / "figures/ff_vs_sl_context_all_adjusted.png")
    write_rows(args.output / "tables/ff_vs_sl_context_specifications.csv", specifications)


if __name__ == "__main__":
    main()
