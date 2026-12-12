"""Compare Darvish's joint angles in training games with all three pitch types."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from prepare_final_inputs import zip_entry
from run_darvish import (
    MIN_PITCHES, N_RESAMPLES, PAIRS, divide, game_profiles, load_pair, phase_endpoints,
    plt, read_rows, write_rows,
)


FEATURES = ("throw_elbow_angle", "throw_shoulder_angle")
TITLES = ("Throwing elbow angle", "Throwing shoulder angle")
TYPES = ("FF", "ST", "SL")
LABELS = ("Four-seam fastball", "Sweeper", "Slider")
COLORS = ("#2B5682", "#B54B20", "#117768")
LINESTYLES = ("-", "--", "-.")
CONTRASTS = ((1, 0, "ST − FF"), (2, 0, "SL − FF"), (1, 2, "ST − SL"))


def matched_cohort(input_dir):
    train_games = {
        row["game_pk"] for row in read_rows(input_dir / "split/split_manifest_v2.csv")
        if row["split"] == "train"
    }
    by_type = {}
    fastballs = {}
    common_fastballs = {}
    phase_grid = None
    for pair, (change_type, _, selector) in PAIRS.items():
        rows, names, phase, x, *_ = load_pair(input_dir / pair, selector, change_type, train_games)
        if phase_grid is not None and not np.array_equal(phase, phase_grid):
            raise ValueError("Expected the same phase grid in both feature banks")
        phase_grid = phase
        angles = x[:, :, [names.index(name) for name in FEATURES]]
        changing = []
        for row, values in zip(rows, angles):
            if not 2019 <= int(row["season"]) <= 2023:
                continue
            if row["pitch_type_raw"] == change_type:
                changing.append((row, values))
                continue
            uid = row["pitch_uid"]
            if change_type == "ST":
                fastballs[uid] = (row, values)
            elif uid in fastballs:
                existing, values_st = fastballs[uid]
                if (row["game_pk"], row["video_id"]) != (existing["game_pk"], existing["video_id"]):
                    raise ValueError(f"Fastball identifiers differ between banks for {uid}")
                if not np.array_equal(values, values_st, equal_nan=True):
                    raise ValueError(f"Fastball angles differ between banks for {uid}")
                common_fastballs[uid] = (row, values)
        by_type[change_type] = changing
    candidates = list(common_fastballs.values()) + by_type["ST"] + by_type["SL"]
    support = defaultdict(Counter)
    for row, _ in candidates:
        support[row["game_pk"]][row["pitch_type_raw"]] += 1
    games = sorted(g for g, counts in support.items() if min(counts[t] for t in TYPES) >= MIN_PITCHES)
    game_set = set(games)
    selected = [(row, angles) for row, angles in candidates if row["game_pk"] in game_set]
    if not selected:
        raise ValueError("No training game has enough common pitches")
    if len({r["pitch_uid"] for r, _ in selected}) != len(selected):
        raise ValueError("A pitch appears more than once in the matched cohort")
    recordings = np.stack([angles for _, angles in selected])
    pitch_games = np.array([r["game_pk"] for r, _ in selected])
    pitch_types = np.array([r["pitch_type_raw"] for r, _ in selected])
    return games, phase_grid, recordings, pitch_games, pitch_types


def matched_cohort_from_archive(archive_path):
    files = ["split/split_manifest_v2.csv"]
    for pair in PAIRS:
        files.extend((f"{pair}/pitch_table.csv", f"{pair}/features/fmpt_c9_shape.npz",
                      f"{pair}/features/fmpt_c9_scalar.csv"))
    with TemporaryDirectory(prefix="fmpt_matched_") as folder, ZipFile(archive_path) as archive:
        root = Path(folder)
        for name in files:
            output = root / name
            output.parent.mkdir(parents=True, exist_ok=True)
            suffix = "split_manifest_v2.csv" if name.startswith("split/") else name
            with archive.open(zip_entry(archive, suffix)) as source, output.open("wb") as target:
                copyfileobj(source, target)
        return matched_cohort(root)


def mean_curves(games, x, pitch_games, pitch_types):
    game_means, counts = [], []
    for pitch_type in TYPES:
        by_game = game_profiles(x, pitch_games, pitch_types, pitch_type)
        game_means.append(np.stack([by_game[g][0] for g in games]))
        counts.append(np.stack([by_game[g][2] for g in games]))
    game_means = np.stack(game_means, axis=-1)
    use_game = (np.stack(counts, axis=-1) >= MIN_PITCHES).all(axis=-1)
    means = divide(np.where(use_game[..., None], game_means, 0).sum(axis=0),
                   use_game.sum(axis=0)[..., None])
    return means, use_game.sum(axis=0)


def middle_contrasts(games, phase, x, pitch_games, pitch_types):
    endpoints, summaries = phase_endpoints(x, FEATURES, phase, np.full(len(x), np.nan))
    rng = np.random.default_rng(20261201)
    output = []
    for feature in FEATURES:
        y = summaries[:, endpoints.index((feature, "middle"))]
        per_game = []
        for g in games:
            groups = [y[(pitch_games == g) & (pitch_types == t) & np.isfinite(y)] for t in TYPES]
            if min(map(len, groups)) >= MIN_PITCHES:
                per_game.append([group.mean() for group in groups])
        if not per_game:
            raise ValueError(f"No matched game with sufficient middle-third coverage for {feature}")
        means = np.array(per_game)
        sample = rng.integers(len(means), size=(N_RESAMPLES, len(means)))
        contrast_rows = []
        for a, b, label in CONTRASTS:
            differences = means[:, a] - means[:, b]
            lower, upper = np.quantile(differences[sample].mean(axis=1), [0.025, 0.975])
            contrast_rows.append((label, differences.mean(), lower, upper))
        output.append((len(means), contrast_rows))
    return output


def draw(output, games, phase, pitch_types, curves, contrasts):
    figure = plt.figure(figsize=(11.7, 6.1), facecolor="white")
    layout = figure.add_gridspec(2, 2, height_ratios=[3.15, 1.15], hspace=0.53, wspace=0.25)
    figure.subplots_adjust(left=0.085, right=0.966, top=0.743, bottom=0.104)
    figure.suptitle("Darvish | Joint angles across three pitch types",
                    x=0.085, y=0.955, ha="left", fontsize=20, fontweight="bold", color="#182330")
    figure.text(0.085, 0.885,
                f"2019–2023  ·  {len(games)} matched training games  ·  ≥2 pitches per type in each game",
                fontsize=10.5, color="#455160")
    handles = []
    for j, title in enumerate(TITLES):
        axis = figure.add_subplot(layout[0, j])
        axis.axvspan(100 / 3, 200 / 3, color="#EFE9D6", zorder=0)
        for k, (pitch_type, label, color, style) in enumerate(zip(TYPES, LABELS, COLORS, LINESTYLES)):
            n = np.count_nonzero(pitch_types == pitch_type)
            line, = axis.plot(phase * 100, curves[:, j, k], color=color, linestyle=style,
                              lw=2.6, label=f"{label} (n={n})")
            if j == 0:
                handles.append(line)
        axis.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=10, color="#182330")
        axis.set(xlim=(0, 100), ylabel="Mean 2D angle (°)",
                 xticks=(0, 25, 50, 75, 100), xticklabels=("PKH", "25%", "50%", "75%", "FS"))
        axis.margins(y=0.11)
        axis.grid(axis="y", color="#E4E9EE", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#9AA6B4")
        axis.tick_params(colors="#354354")

        table = figure.add_subplot(layout[1, j])
        table.set_axis_off()
        n_games, comparisons = contrasts[j]
        table.text(0, 0.91, f"Middle third · {n_games} games", transform=table.transAxes,
                   fontsize=11, fontweight="bold", color="#182330")
        table.text(1, 0.91, "Contrast (95% CI)", transform=table.transAxes, ha="right",
                   fontsize=10.2, color="#455160")
        for i, (label, effect, lower, upper) in enumerate(comparisons):
            top = 0.66 - i * 0.26
            color = "#182330" if i == 2 else "#455160"
            weight = "bold" if i == 2 else "normal"
            table.text(0, top, label, transform=table.transAxes, fontsize=10.5,
                       fontweight=weight, color=color)
            table.text(1, top, f"{effect:+.2f}° ({lower:+.2f}, {upper:+.2f})",
                       transform=table.transAxes, ha="right", fontsize=10.5,
                       fontweight=weight, color=color)
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.083, 0.852),
                  ncols=3, frameon=False, fontsize=10.5, borderaxespad=0, handlelength=2.8,
                  columnspacing=1.9)
    figure.text(0.085, 0.037,
                "Linear PKH–FS phase (32 points)  ·  Equal weight per game  ·  Paired game bootstrap intervals",
                color="#455160", fontsize=9.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Unpacked inputs using the original v9 split")
    source.add_argument("--archive", type=Path, help="Original Darvish ZIP with FF–ST and FF–SL")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cohort = matched_cohort_from_archive(args.archive) if args.archive else matched_cohort(args.input)
    games, phase, x, pitch_games, pitch_types = cohort
    curves, curve_support = mean_curves(games, x, pitch_games, pitch_types)
    contrasts = middle_contrasts(games, phase, x, pitch_games, pitch_types)
    draw(args.output, games, phase, pitch_types, curves, contrasts)
    write_rows(args.output.with_suffix(".csv"), [
        dict(feature=feature, comparison=label, n_games=n_games, effect_deg=effect,
             ci95_low=lower, ci95_high=upper)
        for feature, (n_games, estimates) in zip(FEATURES, contrasts)
        for label, effect, lower, upper in estimates
    ])
    print(f"{len(games)} games | {dict(Counter(pitch_types.tolist()))}")
    print(f"Matched game support across trajectory points: {curve_support.min()}-{curve_support.max()}")
    for feature, (n_games, estimates) in zip(FEATURES, contrasts):
        print(feature, f"({n_games} matched games)")
        for label, effect, lower, upper in estimates:
            print(f"  {label.replace('−', '-')}: {effect:+.4f} [{lower:+.4f}, {upper:+.4f}]")


if __name__ == "__main__":
    main()
