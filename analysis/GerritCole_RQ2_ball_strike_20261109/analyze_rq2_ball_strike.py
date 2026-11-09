"""같은 경기에서 Cole의 볼과 콜드 스트라이크 투구를 비교한다."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ANGLES = [('throw_elbow_angle', 'Right elbow'), ('lead_knee_angle', 'Left knee')]
TEMPO = 'duration_ms__pkh_to_fs'
KEYS = ('video_id', 'pitch_uid', 'game_pk')
PERMUTATIONS = 9999
BOOTSTRAPS = 4000
COLORS = ('#00788b', '#b34710')


def read_index(path, key, include=lambda row: True):
    index = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if include(row):
                if not row[key] or row[key] in index:
                    raise ValueError(f'비어 있거나 중복된 {key}: {path}')
                index[row[key]] = row
    return index


def load_inputs(project):
    analysis = project / 'analysis'
    rq1 = analysis / 'GerritCole_RQ1_results_20261109'
    train = read_index(project / 'data/splits/Gerrit_Cole_FF_split_v1/train_manifest_v1.csv', 'video_id')
    candidate = read_index(analysis / 'GerritCole_RQ2_followup_20261109/tables/pitch_eligibility.csv',
                           'video_id', lambda row: row['eligible'] == 'True')
    timing = read_index(rq1 / 'timing_comparison/tables/rq2_motion_timing_handoff.csv', 'video_id')
    labels = read_index(project / 'data/preprocessed/GerritCole_v2_no_affine/data/labels/labels_context.csv',
                        'video_id', lambda row: row['video_id'] in candidate)

    with np.load(rq1 / 'rq1_arrays.npz', allow_pickle=False) as arrays:
        axis = arrays['phase_axis']
        points = (axis >= 1) & (axis < 2)
        if not np.allclose(axis[points], 1 + np.arange(30) / 30):
            raise ValueError('기존 PKH→FS 30점 격자와 일치하지 않습니다.')
        names = arrays['feature_names'].tolist()
        columns = [names.index(name) for name, _ in ANGLES]
        if not np.all(arrays['units'][columns] == 'deg'):
            raise ValueError('각도 단위는 degree여야 합니다.')
        angles = arrays['DBA_X'][:, points, :][:, :, columns].transpose(0, 2, 1)
        videos, games = arrays['video_id'], arrays['game_id']

    if len(set(videos)) != len(videos) or set(videos) != set(candidate):
        raise ValueError('기존 RQ1 배열과 RQ2 공통 표본의 영상 ID가 일치하지 않습니다.')

    called = np.empty(len(videos), dtype=bool)
    tempo = np.empty(len(videos))
    for i, (video, game) in enumerate(zip(videos, games)):
        manifest = train[video]
        if manifest['split'] != 'train' or manifest['pitch_type'] != 'FF' or manifest['game_pk'] != game:
            raise ValueError(f'train 포심 투구와 배열의 경기 ID를 확인하세요: {video}')
        for row in (candidate[video], timing[video], labels[video]):
            if any(row[key] != manifest[key] for key in KEYS):
                raise ValueError(f'투구 연결 키가 일치하지 않습니다: {video}')
        outcome = labels[video]['pitch_result_source']
        if outcome not in ('Ball', 'Called Strike'):
            raise ValueError(f'예상 범위 밖의 판정: {video}, {outcome}')
        called[i] = outcome == 'Called Strike'
        tempo[i] = float(timing[video][TEMPO] or 'nan')

    valid = np.isfinite(angles).all(axis=(1, 2)) & np.isfinite(tempo) & (tempo > 0)
    excluded = []
    for i in np.flatnonzero(~valid):
        missing = [name for angle, (name, _) in zip(angles[i], ANGLES) if not np.isfinite(angle).all()]
        if not np.isfinite(tempo[i]) or tempo[i] <= 0:
            missing.append(TEMPO)
        excluded.append((videos[i], games[i], 'Called Strike' if called[i] else 'Ball', ', '.join(missing)))

    values = np.column_stack([angles[valid].reshape(valid.sum(), -1), tempo[valid]])
    return 100 * (axis[points] - 1), games[valid], called[valid], values, excluded


def rms(array):
    return np.sqrt(np.mean(array**2, axis=-1))


def compare(games, called, values):
    rng = np.random.default_rng(20261109)
    game_ids = np.unique(games)
    means, counts = [], []
    permuted_mean = np.zeros((PERMUTATIONS, values.shape[1]))
    for game in game_ids:
        subset = games == game
        strike = called[subset]
        game_values = values[subset]
        n_strike = int(strike.sum())
        n_ball = len(strike) - n_strike
        if not n_strike or not n_ball:
            raise ValueError(f'두 판정이 모두 있는 경기만 비교할 수 있습니다: {game}')
        means.append([game_values[~strike].mean(axis=0), game_values[strike].mean(axis=0)])
        counts.append((n_ball, n_strike))
        shuffled = rng.permuted(np.broadcast_to(strike, (PERMUTATIONS, len(strike))), axis=1)
        weights = np.where(shuffled, 1 / n_strike, -1 / n_ball)
        permuted_mean += weights @ game_values

    game_means = np.asarray(means)
    game_effects = game_means[:, 1] - game_means[:, 0]
    effect = game_effects.mean(axis=0)
    resamples = rng.multinomial(len(game_ids), np.full(len(game_ids), 1 / len(game_ids)), size=BOOTSTRAPS)
    bootstrap = resamples @ game_effects / len(game_ids)
    null = permuted_mean / len(game_ids)
    return game_ids, counts, game_means, effect, bootstrap, null


def write_table(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def plot_angle(path, title, phase, means, effect, intervals, counts, n_games):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.1, 6.4), sharex=True,
                                      layout='constrained', height_ratios=(1, 0.9))
    for values, label, n, color, line in zip(means, ('Ball', 'Called strike'), counts, COLORS, ('-', '--')):
        top.plot(phase, values, label=f'{label} (n={n})', color=color, ls=line, lw=2.4)
    top.set_ylabel('Observed 2D angle (°)')
    top.legend(frameon=False, loc='best')
    bottom.axhline(0, color='#606060', lw=0.9)
    bottom.fill_between(phase, *intervals, color='#aecbd7', alpha=0.65, label='Pointwise 95% game bootstrap CI')
    bottom.plot(phase, effect, color='#164c67', lw=2.0, label='Mean difference')
    bottom.set_ylabel('Called strike − Ball (°)')
    bottom.set_xlabel('DBA reference phase progress (not elapsed time)')
    bottom.set_xticks([0, 25, 50, 75, 100], ['PKH', '25%', '50%', '75%', 'FS'])
    bottom.legend(frameon=False, fontsize=9)
    for axis in (top, bottom):
        axis.set_xlim(0, 100)
        axis.grid(axis='y', alpha=0.22)
    fig.suptitle(f'{title} angle | PKH to just before foot strike\nCole four-seam fastballs · {n_games} games, equally weighted')
    fig.savefig(path, dpi=175)
    plt.close(fig)


def plot_tempo(path, tempo, called, game_effects, effect, interval):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.1, 4.1), layout='constrained')
    groups = [tempo[~called], tempo[called]]
    boxes = left.boxplot(groups, patch_artist=True, flierprops={'marker': '.', 'markersize': 3, 'alpha': 0.35})
    for box, color in zip(boxes['boxes'], COLORS):
        box.set(facecolor=color, alpha=0.30)
    left.set_xticks([1, 2], [f'Ball\n(n={len(groups[0])})', f'Called strike\n(n={len(groups[1])})'])
    left.set_ylabel('Duration from original timestamps (ms)')
    left.set_title('Pitch-level distributions')
    left.grid(axis='y', alpha=0.22)
    right.axvline(0, color='#606060', lw=1)
    right.scatter(game_effects, np.zeros(len(game_effects)), color='#164c67', alpha=0.42, s=19)
    right.hlines(1, *interval, color='#164c67', lw=2.4)
    right.scatter([effect], [1], marker='D', color='#164c67', s=38, zorder=3)
    right.set_yticks([0, 1], [f'Each game (n={len(game_effects)})', 'Equal-game mean\nwith 95% CI'])
    right.set_ylim(-0.55, 1.55)
    right.set_xlabel('Called strike − Ball (ms)')
    right.set_title('Within-game differences')
    fig.suptitle('PKH to foot strike duration | Cole four-seam fastballs')
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    if out.exists():
        parser.error('새 출력 폴더를 지정하세요.')

    phase, games, called, values, excluded = load_inputs(args.project_dir)
    ids, counts, game_means, effect, bootstrap, null = compare(games, called, values)
    n_ball, n_strike = np.sum(counts, axis=0)
    means = game_means.mean(axis=0)
    results = []
    for i, (feature, _) in enumerate(ANGLES):
        ix = slice(i * len(phase), (i + 1) * len(phase))
        observed = rms(effect[ix])
        p_value = (1 + np.count_nonzero(rms(null[:, ix]) >= observed)) / (1 + PERMUTATIONS)
        # 평균 차이 궤적의 bootstrap RMS 오차로 만든 구를 RMS 효과의 범위로 투영한다.
        radius = np.quantile(rms(bootstrap[:, ix] - effect[ix]), 0.95)
        results.append((feature, 'RMS of game-averaged differences', 'deg', observed,
                        max(0, observed - radius), observed + radius, p_value, '', ''))

    tempo_interval = np.quantile(bootstrap[:, -1], [0.025, 0.975])
    tempo_p = (1 + np.count_nonzero(np.abs(null[:, -1]) >= abs(effect[-1]))) / (1 + PERMUTATIONS)
    results.append((TEMPO, 'Called strike minus Ball', 'ms', effect[-1], *tempo_interval,
                    tempo_p, means[0, -1], means[1, -1]))
    p_values = np.array([row[6] for row in results])
    order = np.argsort(p_values)
    holm = np.empty_like(p_values)
    holm[order] = np.minimum(1, np.maximum.accumulate(p_values[order] * np.arange(len(order), 0, -1)))

    (out / 'tables').mkdir(parents=True)
    (out / 'figures').mkdir()
    write_table(out / 'tables/summary.csv',
                ['feature', 'effect_type', 'unit', 'effect', 'ci95_low', 'ci95_high', 'p_permutation',
                 'ball_game_equal_mean', 'called_strike_game_equal_mean', 'p_holm', 'ball_n', 'called_strike_n', 'games'],
                [(*row, p, n_ball, n_strike, len(ids)) for row, p in zip(results, holm)])
    write_table(out / 'tables/by_game.csv', ['game_pk', 'ball_n', 'called_strike_n',
                                           'ball_mean_ms', 'called_strike_mean_ms', 'tempo_difference_ms'],
                [(game, *count, *game_mean[:, -1], game_mean[1, -1] - game_mean[0, -1])
                 for game, count, game_mean in zip(ids, counts, game_means)])
    for i, (feature, title) in enumerate(ANGLES):
        ix = slice(i * len(phase), (i + 1) * len(phase))
        intervals = np.quantile(bootstrap[:, ix], [0.025, 0.975], axis=0)
        plot_angle(out / f'figures/{feature}_ball_vs_strike.png', title, phase, means[:, ix],
                   effect[ix], intervals, (n_ball, n_strike), len(ids))
    plot_tempo(out / 'figures/tempo_ball_vs_strike.png', values[:, -1], called,
               game_means[:, 1, -1] - game_means[:, 0, -1], effect[-1], tempo_interval)

    print(f'{len(called)} pitches | Ball {n_ball} | Called Strike {n_strike} | {len(ids)} games')
    for row in excluded:
        print('Excluded:', *row)
    for row, adjusted in zip(results, holm):
        print(f'{row[0]}: {row[3]:.4f} {row[2]}, CI [{row[4]:.4f}, {row[5]:.4f}], '
              f'p={row[6]:.4f}, Holm p={adjusted:.4f}')


if __name__ == '__main__':
    main()
