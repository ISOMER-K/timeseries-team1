"""Analyze FMPT training games using the protocol in README.md."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PAIRS = {
    "ff_vs_st": ("ST", "Sweeper", "include_main"),
    "ff_vs_sl": ("SL", "Slider", "include_main_same_season"),
}
PAIR_OPTIONS = {**PAIRS, "st_vs_sl": ("SL", "Slider", "include_main_same_season")}
CUETO_PAIRS = {
    "ff_vs_sl": ("SL", "Slider", "include_main"),
    "ff_vs_si": ("SI", "Sinker", "include_main"),
    "sl_vs_si": ("SI", "Sinker", "include_main"),
}
PITCH_LABELS = {"FF": "Four-seam fastball", "ST": "Sweeper", "SL": "Slider", "SI": "Sinker"}
FEATURE_LABELS = {
    "throw_elbow_angle": "Throwing elbow",
    "glove_elbow_angle": "Glove-side elbow",
    "throw_shoulder_angle": "Throwing shoulder",
    "glove_shoulder_angle": "Glove-side shoulder",
    "back_hip_angle": "Back hip",
    "lead_hip_angle": "Lead hip",
    "back_knee_angle": "Back knee",
    "lead_knee_angle": "Lead knee",
    "throw_wrist_pelvis_dist": "Throwing wrist to pelvis",
}
PHASES = ("early", "middle", "late")
COLORS = ("#176c97", "#be5825")
N_RESAMPLES = 4999
MIN_PITCHES = 2
MIN_GAMES_FOR_INFERENCE = 10


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def is_true(value):
    return str(value).lower() in {"1", "1.0", "true"}


def unit(feature):
    if feature == "timing_pkh_to_fs":
        return "ms"
    return "torso lengths" if feature.endswith("_dist") else "deg"


def unique_by_video(rows):
    by_video = {row["video_id"]: row for row in rows}
    if len(by_video) != len(rows):
        raise ValueError("Duplicate video IDs in the analysis input")
    return by_video


def load_pair(folder, selector, change_type, train_games, baseline_type="FF", seasons=None):
    rows = [
        row for row in read_rows(folder / "pitch_table.csv")
        if row["split"] == "train" and is_true(row[selector])
        and (seasons is None or row["season"] in seasons)
    ]
    if any(row["game_pk"] not in train_games for row in rows):
        raise ValueError("Selected game is outside the locked training split")
    if len({row["pitch_uid"] for row in rows}) != len(rows):
        raise ValueError("A pitch appears more than once in the selected sample")
    if {row["pitch_type_raw"] for row in rows} != {baseline_type, change_type}:
        raise ValueError("Unexpected raw pitch type in the selected sample")
    features = folder / "features"
    scalars = unique_by_video(read_rows(features / "fmpt_c9_scalar.csv"))
    context_path = features / "pitch_context_M0b.csv"
    context = unique_by_video(read_rows(context_path)) if context_path.exists() else {}
    with np.load(features / "fmpt_c9_shape.npz", allow_pickle=False) as bank:
        indices = {key: i for i, key in enumerate(bank["video_id"])}
        if len(indices) != len(bank["video_id"]):
            raise ValueError("Duplicate video IDs in the trajectory bank")
        selected = [indices[row["video_id"]] for row in rows]
        names = bank["feature_names"].tolist()
        phase = bank["phase_grid"]
        if set(names) != set(FEATURE_LABELS) or not np.allclose(phase, np.linspace(0, 1, 32)):
            raise ValueError("Expected the C9 bank on its 32-point linear phase grid")
        if bank["variant"].item() != "nosmooth":
            raise ValueError("Expected the bank built from unsmoothed keypoints")
        x = bank["X"][selected].astype(float)
        x[~bank["valid"][selected] | ~np.isfinite(x)] = np.nan
    durations = []
    styles = []
    for row in rows:
        key = row["video_id"]
        scalar = scalars[key]
        if scalar["pitch_uid"] != row["pitch_uid"] or scalar["game_pk"] != row["game_pk"]:
            raise ValueError(f"Scalar and pitch table identifiers differ for {key}")
        durations.append(float(scalar["timing_pkh_to_fs_sec"]) * 1000)
        styles.append(context.get(key, {}).get("delivery_style_proxy", "unknown"))
    return (
        rows, names, phase, x, np.array(durations), np.array(styles),
        np.array([row["game_pk"] for row in rows]),
        np.array([row["pitch_type_raw"] for row in rows]),
        np.array([is_true(row["include_sens_plant"]) for row in rows]),
    )


def divide(total, count):
    return np.divide(total, count, out=np.full(np.shape(total), np.nan), where=count > 0)


def game_profiles(x, games, labels, pitch_type):
    profiles = {}
    for game in np.unique(games[labels == pitch_type]):
        selected = x[(games == game) & (labels == pitch_type)]
        n = np.isfinite(selected).sum(axis=0)
        mean = divide(np.nansum(selected, axis=0), n)
        squares = np.nansum((selected - mean) ** 2, axis=0)
        profiles[game] = (mean, squares, n)
    return profiles


def overall_profile(profiles):
    means, squares, counts = (np.array(parts) for parts in zip(*profiles.values()))
    n_games = (counts > 0).sum(axis=0)
    avg = divide(np.nansum(means, axis=0), n_games)
    second_moment = divide(squares, counts) + (means - avg) ** 2
    spread = np.sqrt(divide(np.nansum(second_moment, axis=0), n_games))
    n_pitches = counts.sum(axis=0)
    pitch_mean = divide(np.nansum(means * counts, axis=0), n_pitches)
    pitch_spread = np.sqrt(divide(np.nansum(squares + counts * (means - pitch_mean) ** 2, axis=0),
                                  n_pitches))
    return avg, spread, n_pitches, n_games, pitch_mean, pitch_spread


def export_rq1(output, pair, change_type, change_label, names, phase, x, games, labels,
               baseline_type="FF", pitcher="Darvish"):
    pitch_types = (baseline_type, change_type)
    profiles = {p: game_profiles(x, games, labels, p) for p in pitch_types}
    summaries = {p: overall_profile(profile) for p, profile in profiles.items()}
    records = []
    differences = []
    figure, axes = plt.subplots(3, 3, figsize=(12, 8.4), sharex=True)
    common_games = sorted(profiles[baseline_type].keys() & profiles[change_type].keys())
    baseline = np.asarray([profiles[baseline_type][g] for g in common_games]).reshape(-1, 3, *x.shape[1:])
    change = np.asarray([profiles[change_type][g] for g in common_games]).reshape(-1, 3, *x.shape[1:])
    base_mean, base_sq, base_n = baseline.transpose(1, 0, 2, 3)
    change_mean, change_sq, change_n = change.transpose(1, 0, 2, 3)
    paired = (base_n >= MIN_PITCHES) & (change_n >= MIN_PITCHES)
    diff = np.where(paired, change_mean - base_mean, np.nan)
    pooled_variance = np.where(paired, divide(base_sq + change_sq, base_n + change_n - 2), np.nan)
    n_paired = paired.sum(axis=0)
    average_diff = divide(np.nansum(diff, axis=0), n_paired)
    scale = np.sqrt(divide(np.nansum(pooled_variance, axis=0), n_paired))
    std_diff = divide(average_diff, np.where(scale > 1e-10, scale, 0))
    for j, feature in enumerate(names):
        axis = axes.flat[j]
        for i, pitch_type in enumerate(pitch_types):
            mean, sd, n_pitch, n_game, pitch_mean, pitch_sd = summaries[pitch_type]
            label = PITCH_LABELS[baseline_type] if i == 0 else change_label
            axis.plot(phase * 100, mean[:, j], color=COLORS[i], label=label, linewidth=1.8)
            axis.fill_between(phase * 100, mean[:, j] - sd[:, j], mean[:, j] + sd[:, j],
                              color=COLORS[i], alpha=0.17, linewidth=0)
            for k, t in enumerate(phase):
                records.append(dict(pair=pair, feature=feature, phase=t, pitch_type=pitch_type,
                                    mean=mean[k, j], sd=sd[k, j], valid_pitches=n_pitch[k, j],
                                    valid_games=n_game[k, j], unit=unit(feature),
                                    pitch_weighted_mean=pitch_mean[k, j], pitch_weighted_sd=pitch_sd[k, j]))
        for k, t in enumerate(phase):
            differences.append(dict(pair=pair, feature=feature, phase=t, effect=average_diff[k, j],
                                    standardized_effect=std_diff[k, j], paired_games=n_paired[k, j],
                                    unit=unit(feature)))
        axis.set(title=FEATURE_LABELS[feature], ylabel=unit(feature),
                 xticks=[0, 25, 50, 75, 100], xlim=(0, 100))
        axis.grid(alpha=0.18)
    for axis in axes[-1, :]:
        axis.set_xlabel("PKH to foot strike (% of phase)")
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.94),
                  ncols=2, frameon=False)
    figure.suptitle(f"{pitcher} | {PITCH_LABELS[baseline_type]} vs {change_label.lower()}",
                    y=0.982, fontsize=17)
    figure.text(0.5, 0.012, "Training games | Equal game weights | Bands show ±1 SD across pitches",
                ha="center", fontsize=10)
    figure.tight_layout(rect=(0, 0.042, 1, 0.885))
    figure.savefig(output / "figures" / f"rq1_trajectories_{pair}.png", dpi=180)
    plt.close(figure)
    return records, differences


def duration_panel(axis, games, labels, durations, change_type, name, baseline_type="FF"):
    baseline_label = PITCH_LABELS[baseline_type]
    for i, pitch_type in enumerate((baseline_type, change_type)):
        group_durations = durations[labels == pitch_type]
        group_games = games[labels == pitch_type]
        _, codes, game_counts = np.unique(group_games, return_inverse=True, return_counts=True)
        weights = 1 / (len(game_counts) * game_counts[codes])
        ordered = np.argsort(group_durations)
        axis.step(group_durations[ordered], np.cumsum(weights[ordered]), where="post",
                  color=COLORS[i], label=baseline_label if i == 0 else name)
    axis.set(xlabel="Actual PKH to foot strike duration (ms)", title=f"{baseline_label} vs {name.lower()}")
    axis.legend(loc="lower right", frameon=False)
    axis.grid(alpha=0.2)


def phase_endpoints(x, names, phase, durations):
    values = []
    endpoints = []
    indices = np.minimum(np.floor(phase * 3).astype(int), 2)
    for j, feature in enumerate(names):
        for k, name in enumerate(PHASES):
            block = x[:, indices == k, j]
            n = np.isfinite(block).sum(axis=1)
            n_required = np.ceil(block.shape[1] * 0.8)
            values.append(divide(np.nansum(block, axis=1), np.where(n >= n_required, n, 0)))
            endpoints.append((feature, name))
    values.append(durations)
    endpoints.append(("timing_pkh_to_fs", "whole"))
    return endpoints, np.column_stack(values)


def eligible_games(values, games, is_change, selected, styles=None):
    selected = selected & np.isfinite(values)
    result = []
    for game in np.unique(games[selected]):
        in_game = selected & (games == game)
        strata = (in_game,) if styles is None else (in_game & (styles == s) for s in ("quick", "slow"))
        for in_stratum in strata:
            y = values[in_stratum]
            group = is_change[in_stratum]
            if min(group.sum(), (~group).sum()) >= MIN_PITCHES:
                result.append((game, y, group))
    return result


def summarize_effect(groups, seed, permutation=True, baseline_type="FF"):
    differences = []
    pooled = []
    per_game = []
    baseline_count = f"n_{baseline_type.lower()}"
    for game, values, is_change in groups:
        change, baseline = values[is_change], values[~is_change]
        delta = change.mean() - baseline.mean()
        differences.append(delta)
        within_variance = ((len(baseline) - 1) * baseline.var(ddof=1)
                           + (len(change) - 1) * change.var(ddof=1))
        pooled.append(within_variance / (len(values) - 2))
        per_game.append({"game_pk": game, baseline_count: len(baseline),
                         "n_change": len(change), "effect": delta})
    differences = np.array(differences)
    rng = np.random.default_rng(seed)
    n = len(differences)
    effect = differences.mean() if n else np.nan
    spread = np.sqrt(np.mean(pooled)) if n else np.nan
    ci = [np.nan, np.nan]
    pvalue = np.nan
    if n >= MIN_GAMES_FOR_INFERENCE:
        bootstrap = rng.integers(n, size=(N_RESAMPLES, n))
        ci = np.quantile(differences[bootstrap].mean(axis=1), [0.025, 0.975])
        if permutation:
            permuted = np.zeros(N_RESAMPLES)
            for _, values, is_change in groups:
                n_change = is_change.sum()
                assignments = rng.permuted(np.broadcast_to(is_change, (N_RESAMPLES, len(values))), axis=1)
                change_sum = np.einsum("ij,j->i", assignments, values)
                permuted += change_sum / n_change - (values.sum() - change_sum) / (len(values) - n_change)
            extreme = np.count_nonzero(np.abs(permuted / n) >= abs(effect) - 1e-12)
            pvalue = (extreme + 1) / (N_RESAMPLES + 1)
    agreement = np.mean(np.sign(differences) == np.sign(effect)) if n and effect != 0 else np.nan
    return dict(effect=effect, ci_low=ci[0], ci_high=ci[1], p_value=pvalue,
                standardized_effect=effect / spread if spread > 1e-10 else np.nan,
                same_direction_fraction=agreement,
                n_games=n, **{baseline_count: sum(r[baseline_count] for r in per_game)},
                n_change=sum(r["n_change"] for r in per_game)), per_game


def bh_adjust(values, family_size):
    values = np.asarray(values)
    order = np.flatnonzero(np.isfinite(values))
    order = order[np.argsort(values[order])]
    q = np.full(len(values), np.nan)
    scaled = values[order] * family_size / np.arange(1, len(order) + 1)
    q[order] = np.minimum(1, np.minimum.accumulate(scaled[::-1])[::-1])
    return q


def delivery_effect(strata):
    by_game = {}
    for game, values, change in strata:
        by_game.setdefault(game, []).append(values[change].mean() - values[~change].mean())
    if not by_game:
        return np.nan, 0, 0
    return np.mean([np.mean(v) for v in by_game.values()]), len(by_game), len(strata)


def export_rq2(pair, endpoints, values, games, labels, change_type, plant, styles, baseline_type="FF"):
    all_pitches = np.ones(len(games), dtype=bool)
    is_change = labels == change_type
    primary, sensitivity, game_table = [], [], []
    for i, (feature, phase) in enumerate(endpoints):
        key = dict(pair=pair, feature=feature, phase=phase, unit=unit(feature))
        y = values[:, i]
        main_groups = eligible_games(y, games, is_change, all_pitches)
        effect, per_game = summarize_effect(main_groups, 20261128 + i, baseline_type=baseline_type)
        primary.append({**key, **effect})
        game_table.extend({**key, **row} for row in per_game)
        plant_groups = eligible_games(y, games, is_change, plant)
        strict, _ = summarize_effect(plant_groups, 20262128 + i, permutation=False,
                                     baseline_type=baseline_type)
        plant_games = {g for g, _, _ in plant_groups}
        matched, _ = summarize_effect([row for row in main_groups if row[0] in plant_games],
                                      20263128 + i, permutation=False, baseline_type=baseline_type)
        strata = eligible_games(y, games, is_change, all_pitches, styles=styles)
        adjusted, adjusted_games, n_strata = delivery_effect(strata)
        adjusted_game_ids = {g for g, _, _ in strata}
        adjusted_matched, _ = summarize_effect([r for r in main_groups if r[0] in adjusted_game_ids],
                                               20264128 + i, permutation=False, baseline_type=baseline_type)
        sensitivity.append({**key, **{f"plant_{k}": v for k, v in strict.items() if k != "p_value"},
                            "main_effect_on_plant_games": matched["effect"],
                            "delivery_matched_effect": adjusted, "delivery_matched_games": adjusted_games,
                            "delivery_matched_strata": n_strata,
                            "main_effect_on_delivery_games": adjusted_matched["effect"]})
    for row, q in zip(primary, bh_adjust([r["p_value"] for r in primary], len(endpoints))):
        row["q_bh"] = q
    return primary, sensitivity, game_table


def summarize_support(rows, pair, games, labels, plant, styles, change_type, baseline_type="FF"):
    records = []
    for cohort, eligible in (("main", np.ones(len(rows), dtype=bool)), ("plant", plant)):
        for pitch_type in (baseline_type, change_type):
            group = eligible & (labels == pitch_type)
            records.append(dict(pair=pair, cohort=cohort, pitch_type=pitch_type,
                                season="all", native_fps="all", delivery_style="all",
                                pitches=group.sum(), games=len(np.unique(games[group]))))
            combinations = sorted({(row["season"], row["fps_class"], style)
                                   for row, style, keep in zip(rows, styles, group) if keep})
            for season, fps, style in combinations:
                sub = group & np.array([(r["season"], r["fps_class"], s) == (season, fps, style)
                                        for r, s in zip(rows, styles)])
                records.append(dict(pair=pair, cohort=cohort, pitch_type=pitch_type,
                                    season=season, native_fps=fps, delivery_style=style,
                                    pitches=sub.sum(), games=len(np.unique(games[sub]))))
    return records


def summarize_season_fps(rows, per_game, baseline_type="FF"):
    baseline_count = f"n_{baseline_type.lower()}"
    metadata = {}
    for row in rows:
        metadata.setdefault(row["game_pk"], set()).add((row["season"], row["fps_class"]))
    grouped = {}
    for row in per_game:
        source = metadata[row["game_pk"]]
        seasons = {season for season, _ in source}
        rates = {rate for _, rate in source}
        if len(seasons) != 1:
            raise ValueError("A game appears in multiple seasons")
        season = next(iter(seasons))
        fps = next(iter(rates)) if len(rates) == 1 else "mixed"
        for factor, level in (("season", season), ("native_fps", fps)):
            key = (row["pair"], row["feature"], row["phase"], row["unit"], factor, level)
            grouped.setdefault(key, []).append(row)
    return [
        dict(pair=pair, feature=feature, phase=phase, unit=measurement, factor=factor, level=level,
             effect=np.mean([r["effect"] for r in records]), n_games=len(records),
             **{baseline_count: sum(r[baseline_count] for r in records)},
             n_change=sum(r["n_change"] for r in records))
        for (pair, feature, phase, measurement, factor, level), records in sorted(grouped.items())
    ]


def quality_sensitivities(folder, pair, train_games, per_game, baseline_type, change_type,
                          checks, seasons=None):
    rows = []
    main_games = {}
    for row in per_game:
        main_games.setdefault((row["feature"], row["phase"]), set()).add(row["game_pk"])
    for name, selector in checks:
        _, names, phase, x, durations, _, games, labels, _ = load_pair(
            folder, selector, change_type, train_games, baseline_type=baseline_type, seasons=seasons)
        endpoints, values = phase_endpoints(x, names, phase, durations)
        for i, (feature, period) in enumerate(endpoints):
            groups = eligible_games(values[:, i], games, labels == change_type,
                                    np.ones(len(games), dtype=bool))
            effect, _ = summarize_effect(groups, 20265128 + i, permutation=False,
                                         baseline_type=baseline_type)
            common = [group for group in groups if group[0] in main_games.get((feature, period), ())]
            on_main_games, _ = summarize_effect(common, 20266128 + i, permutation=False,
                                                 baseline_type=baseline_type)
            effect.pop("p_value")
            rows.append(dict(pair=pair, cohort=name, feature=feature, phase=period,
                             unit=unit(feature), **effect,
                             effect_on_main_games=on_main_games["effect"],
                             ci_low_on_main_games=on_main_games["ci_low"],
                             ci_high_on_main_games=on_main_games["ci_high"],
                             n_main_games=on_main_games["n_games"]))
    return rows


def plot_st_sl_sensitivity(output, main, sensitivity, extra):
    feature, period = "lead_hip_angle", "middle"
    target = next(row for row in main if (row["feature"], row["phase"]) == (feature, period))
    strict = next(row for row in sensitivity if (row["feature"], row["phase"]) == (feature, period))
    no_height = next(row for row in extra if (row["cohort"], row["feature"], row["phase"])
                     == ("no_height", feature, period))
    checks = [
        ("Main cohort", target),
        ("Ankle-height filter off", no_height),
        ("Clear foot strike only", {k: strict[f"plant_{k}"] for k in ("effect", "ci_low", "ci_high", "n_games")}),
    ]

    figure, axis = plt.subplots(figsize=(8.1, 3.6))
    figure.subplots_adjust(left=0.27, right=0.79, bottom=0.25, top=0.72)
    figure.suptitle("Darvish | Sweeper vs slider", fontsize=16, x=0.1, ha="left")
    feature_name = FEATURE_LABELS.get(feature, "Actual PKH to foot strike duration")
    figure.text(0.1, 0.84, f"{feature_name} ({period}) | Main-analysis adjusted q = {target['q_bh']:.3f}",
                fontsize=10.5)
    axis.axvline(0, color="#8997a3", linewidth=1)
    axis.set_yticks([2, 1, 0], [name for name, _ in checks])
    axis.set_ylim(-0.5, 2.5)
    axis.tick_params(axis="y", length=0, pad=7)
    axis.set_xlabel(f"Slider minus sweeper ({target['unit']})")
    axis.spines[["top", "right", "left"]].set_visible(False)
    for y, (_, row) in zip([2, 1, 0], checks):
        color = COLORS[0] if y == 2 else "#667f93"
        axis.hlines(y, row["ci_low"], row["ci_high"], color=color, linewidth=1.7)
        axis.plot(row["effect"], y, "o", color=color)
        axis.text(1.03, y, f"{row['effect']:+.2f} | {row['n_games']} games",
                  transform=axis.get_yaxis_transform(), va="center", fontsize=9)
    figure.text(0.1, 0.07, "2019–2023 training games | Lines are game-bootstrap 95% intervals", fontsize=9)
    figure.savefig(output / "figures" / "rq2_sensitivity_st_vs_sl.png", dpi=180)
    plt.close(figure)


def plot_cueto_lead_hip(output, outcomes):
    rows = [row for row in outcomes if row["feature"] == "lead_hip_angle"
            and row["phase"] == "middle" and row["pair"] in CUETO_PAIRS]
    labels = {"ff_vs_sl": "Slider − four-seam", "ff_vs_si": "Sinker − four-seam",
              "sl_vs_si": "Sinker − slider"}
    figure, axis = plt.subplots(figsize=(8.4, 3.7))
    figure.subplots_adjust(left=.27, right=.77, bottom=.24, top=.72)
    figure.text(.09, .90, "Cueto | Mid-motion lead hip angle", fontsize=16)
    figure.text(.09, .81, "Within-game differences from training pitches", fontsize=10.5)
    positions = range(len(rows) - 1, -1, -1)
    axis.axvline(0, color="#8997a3", linewidth=1)
    axis.set_yticks(list(positions), [labels[row["pair"]] for row in rows])
    axis.set_ylim(-.5, len(rows) - .5)
    axis.tick_params(axis="y", length=0, pad=8)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.set_xlabel("Angle difference (°)")
    for y, row in zip(positions, rows):
        tested = np.isfinite(row["q_bh"])
        color = COLORS[0] if tested else "#697784"
        if tested:
            axis.hlines(y, row["ci_low"], row["ci_high"], color=color, linewidth=2)
        axis.plot(row["effect"], y, "o", color=color,
                  markerfacecolor=color if tested else "white")
        axis.text(1.04, y, f"{row['effect']:+.2f}°  ·  {row['n_games']} games",
                  transform=axis.get_yaxis_transform(), va="center", fontsize=9)
    figure.text(.09, .07, "Lines show game-bootstrap 95% intervals. Open point shows a descriptive estimate.",
                fontsize=9)
    figure.savefig(output / "figures" / "rq2_lead_hip_cueto.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pitcher", choices=("darvish", "cueto"), default="darvish")
    parser.add_argument("--split-file", type=Path, help="선택한 표본에 적용한 경기 분할표")
    parser.add_argument("--pair", choices=sorted(set(PAIR_OPTIONS) | set(CUETO_PAIRS)),
                        help="비교 하나만 실행합니다. 생략하면 선수별 기본 비교를 실행합니다.")
    args = parser.parse_args()
    pitcher = args.pitcher.capitalize()
    options = CUETO_PAIRS if args.pitcher == "cueto" else PAIR_OPTIONS
    if args.pair and args.pair not in options:
        parser.error(f"{args.pair} is not configured for {pitcher}")
    split_file = args.split_file or args.input / "split/split_manifest_v2.csv"
    (args.output / "figures").mkdir(parents=True, exist_ok=True)
    train_games = {r["game_pk"] for r in read_rows(split_file) if r["split"] == "train"}
    pairs = (args.pair,) if args.pair else tuple(CUETO_PAIRS if args.pitcher == "cueto" else PAIRS)
    figure, axes = plt.subplots(1, len(pairs), figsize=(5.5 * len(pairs), 4.2), squeeze=False,
                               sharex=True, sharey=True, layout="constrained")
    axes = axes[0]
    axes[0].set_ylabel("Cumulative share of pitches")
    figure.suptitle(f"{pitcher} | Actual duration, training games (equal game weights)", fontsize=14)
    outcomes = {}
    for axis, pair in zip(axes, pairs):
        change_type, name, selector = options[pair]
        baseline_type = pair.split("_vs_")[0].upper()
        rows, names, phase, x, durations, styles, games, labels, plant = load_pair(
            args.input / pair, selector, change_type, train_games, baseline_type=baseline_type)
        profiles, contrasts = export_rq1(args.output, pair, change_type, name, names, phase, x, games, labels,
                                         baseline_type=baseline_type, pitcher=pitcher)
        duration_panel(axis, games, labels, durations, change_type, name, baseline_type=baseline_type)
        endpoints, values = phase_endpoints(x, names, phase, durations)
        primary, sensitivity, per_game = export_rq2(pair, endpoints, values, games, labels,
                                                   change_type, plant, styles, baseline_type=baseline_type)
        for key, data in {
            "sample_counts": summarize_support(rows, pair, games, labels, plant, styles, change_type,
                                                baseline_type=baseline_type),
            "rq1_profiles": profiles,
            "rq1_within_game_phase_differences": contrasts,
            "rq2_effects": primary,
            "rq2_per_game": per_game,
            "rq2_sensitivity": sensitivity,
            "rq2_by_season_fps": summarize_season_fps(rows, per_game, baseline_type=baseline_type),
        }.items():
            outcomes.setdefault(key, []).extend(data)
        duration = primary[-1]
        passing = sum(r["q_bh"] < 0.05 for r in primary)
        tested = sum(np.isfinite(r["q_bh"]) for r in primary)
        print(f"{pair}: {len(rows)} pitches, {len(np.unique(games))} games, "
              f"{passing} significant of {tested} tested ({len(primary)} endpoints); "
              f"duration {duration['effect']:.2f} ms")
        if pair == "st_vs_sl":
            checks = (("same_game", "include_main_same_game"), ("no_height", "include_sens_no_height"))
            extra = quality_sensitivities(args.input / pair, pair, train_games, per_game, baseline_type,
                                          change_type, checks, {str(y) for y in range(2019, 2024)})
            outcomes["rq2_st_sl_sensitivity"] = extra
            plot_st_sl_sensitivity(args.output, primary, sensitivity, extra)
        if args.pitcher == "cueto":
            checks = (("no_height", "include_sens_no_height"),)
            extra = quality_sensitivities(args.input / pair, pair, train_games, per_game, baseline_type,
                                          change_type, checks)
            outcomes.setdefault("rq2_no_height", []).extend(extra)
    figure.savefig(args.output / "figures" / "rq1_actual_duration.png", dpi=180)
    plt.close(figure)
    if args.pitcher == "cueto" and args.pair is None:
        plot_cueto_lead_hip(args.output, outcomes["rq2_effects"])
    for name, data in outcomes.items():
        write_rows(args.output / "tables" / (name + ".csv"), data)


if __name__ == "__main__":
    main()
