"""Cole RQ2. 같은 경기 안에서 zone 일치 여부별 궤적과 시간의 차이를 비교한다."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TEMPO = 'duration_ms__pkh_to_fs'
EXTENDED = [
    ('throw_elbow_angle', 'deg', 'Right elbow angle'),
    ('throw_wrist_pelvis_dist', 'torso_len', 'Wrist–pelvis distance'),
    ('pkh_fs_duration', 'ms', 'Detected event duration'),
]


def compare_elbow_zones(train, handoff_path, labels_path, output_dir):
    """경기와 타석 조건을 맞춘 13개 zone의 팔꿈치 평균 편차 전체 검정."""
    keys = ['video_id', 'pitch_uid', 'game_pk']
    feature = 'throw_elbow_angle__pkh_to_fs'
    value_column = f'signed_mean_deviation__{feature}'
    points_column = f'valid_points__{feature}'
    handoff = pd.read_csv(handoff_path, usecols=keys+[value_column, points_column], dtype=dict.fromkeys(keys, str))
    context = pd.read_csv(labels_path, usecols=keys+['stand'], dtype=dict.fromkeys(keys, str))
    frame = handoff.merge(train, on=keys, how='left', validate='one_to_one')
    frame = frame.merge(context, on=keys, how='left', validate='one_to_one')
    if not frame['split'].eq('train').all() or not frame['stand'].isin(['L', 'R']).all():
        raise ValueError('전달 표의 train ID 및 타석 방향을 확인하세요.')
    frame['eligible'] = (frame['field_status'].eq('observed') & np.isfinite(frame[value_column])
                         & frame[points_column].eq(30))
    frame['used'] = False
    for _, group in frame.loc[frame['eligible']].groupby(['game_pk', 'stand']):
        if group['zone_id'].nunique() >= 2:
            frame.loc[group.index, 'used'] = True
    sample = frame.loc[frame['used']].reset_index(drop=True)
    zones = sample['zone_id'].to_numpy(dtype=int)
    y = sample[value_column].to_numpy(dtype=float, copy=True)
    # zone 0을 기준으로 적합한 뒤 13개 효과의 산술평균을 빼서 표시한다.
    design = np.eye(13)[zones, 1:]
    groups = list(sample.groupby(['game_pk', 'stand'], sort=True).indices.values())
    game_groups = list(sample.groupby('game_pk', sort=True).indices.values())
    if len(game_groups) < 2:
        raise ValueError('비교 가능한 경기가 부족합니다.')
    for index in groups:
        y[index] -= y[index].mean()
        design[index] -= design[index].mean(axis=0)
    weights = 1 / np.sqrt(sample.groupby('game_pk')['video_id'].transform('size').to_numpy())
    y *= weights
    design *= weights[:, None]
    if np.linalg.matrix_rank(design) != 12:
        raise ValueError('경기·타석을 고려한 뒤 13개 zone 효과를 모두 추정할 수 없습니다.')
    basis, _ = np.linalg.qr(design, mode='reduced')
    reduced_sse = float(y @ y)
    if reduced_sse <= 0:
        raise ValueError('팔꿈치 편차의 경기·타석 내 변동이 없습니다.')
    observed_r2 = float(np.sum((basis.T @ y)**2)/reduced_sse)
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    zone_effects = np.r_[0., beta]
    zone_effects -= zone_effects.mean()

    rng = np.random.default_rng(20261109)
    repetitions = 9999
    null = np.empty(repetitions)
    for start in range(0, repetitions, 256):
        stop = min(repetitions, start+256)
        permuted = np.empty((stop-start, len(sample)))
        for index in groups:
            permuted[:, index] = rng.permuted(np.broadcast_to(y[index], (stop-start, len(index))), axis=1)
        null[start:stop] = np.sum((permuted @ basis)**2, axis=1)/reduced_sse
    p_value = (1+np.count_nonzero(null >= observed_r2))/(1+repetitions)

    game_cross = np.stack([design[ix].T @ design[ix] for ix in game_groups])
    game_response = np.stack([design[ix].T @ y[ix] for ix in game_groups])
    bootstrap = []
    counts = rng.multinomial(len(game_groups), np.full(len(game_groups), 1/len(game_groups)), size=4000)
    for count in counts:
        matrix = np.einsum('g,gij->ij', count, game_cross)
        if np.linalg.matrix_rank(matrix) == 12:
            effects = np.r_[0., np.linalg.solve(matrix, count @ game_response)]
            bootstrap.append(effects-effects.mean())
    if len(bootstrap) < 2:
        raise ValueError('전체 zone 효과를 다시 추정할 수 있는 bootstrap 표본이 부족합니다.')
    lo, hi = np.quantile(bootstrap, [.025, .975], axis=0)
    raw = [*range(1, 10), *range(11, 15)]
    by_zone = pd.DataFrame({'zone_id': np.arange(13), 'zone_source_raw': raw,
                            'pitches': np.bincount(zones, minlength=13),
                            'adjusted_deviation_deg': zone_effects, 'ci95_low_deg': lo, 'ci95_high_deg': hi})
    summary = pd.DataFrame([dict(eligible_pitches=int(frame['eligible'].sum()), analyzed_pitches=len(sample),
                                 games=len(game_groups), game_stand_groups=len(groups), zones=13,
                                 partial_r2=observed_r2, p_permutation=p_value, permutations=repetitions,
                                 bootstrap_requested=4000, bootstrap_estimable=len(bootstrap))])
    (output_dir / 'tables').mkdir(parents=True)
    (output_dir / 'figures').mkdir()
    summary.to_csv(output_dir / 'tables/summary.csv', index=False)
    by_zone.to_csv(output_dir / 'tables/by_zone.csv', index=False)
    frame[keys+['stand', 'zone_source_raw', 'zone_id', value_column, points_column, 'eligible', 'used']].to_csv(
        output_dir / 'tables/pitch_support.csv', index=False)
    fig, ax = plt.subplots(figsize=(9, 6), layout='constrained')
    ax.axvline(0, color='#777777', lw=1)
    for row in by_zone.itertuples():
        ax.plot([row.ci95_low_deg, row.ci95_high_deg], [row.zone_id]*2, color='#246a8d')
        ax.scatter(row.adjusted_deviation_deg, row.zone_id, color='#246a8d', zorder=3)
    ax.set_yticks(by_zone['zone_id'], [f'Savant {r.zone_source_raw}  |  n={r.pitches}' for r in by_zone.itertuples()])
    ax.invert_yaxis()
    ax.set_xlabel('Adjusted elbow-angle deviation from the mean of 13 zone effects (degrees)')
    fig.suptitle(f'PKH to FS | Right elbow angle | {len(sample)} pitches, {len(game_groups)} games\n'
                 f'Game and batter stance adjusted | Omnibus permutation p = {p_value:.4f}\n'
                 'Individual 95% game-bootstrap intervals', fontsize=12)
    fig.savefig(output_dir / 'figures/elbow_zone_means.png', dpi=160)
    plt.close(fig)
    print(summary.to_string(index=False))


def compare_secondary(train, handoff_path, labels_path, output_dir):
    """대표 동작과의 거리 및 부호 있는 편차에 대한 RQ2 보조 분석."""
    keys = ['video_id', 'pitch_uid', 'game_pk']
    specs = [
        ('concentration', 'lead_knee_angle', None, 'Left knee'),
        ('concentration', 'throw_elbow_angle', None, 'Right elbow'),
        ('concentration', 'throw_wrist_pelvis_dist', None, 'Wrist–pelvis distance'),
        ('direction', 'throw_elbow_angle', 'zone_y_center', 'Elbow angle vs. zone height'),
        ('direction', 'bc_throw_wrist_x', 'zone_x_center', 'Wrist x vs. zone horizontal'),
    ]
    handoff_columns = set(keys)
    for kind, feature, _, _ in specs:
        metric = 'RMSE_to_game_equal_mean' if kind == 'concentration' else 'signed_mean_deviation'
        handoff_columns.update([f'{metric}__{feature}__pkh_to_fs', f'valid_points__{feature}__pkh_to_fs'])
    handoff = pd.read_csv(handoff_path, usecols=sorted(handoff_columns), dtype=dict.fromkeys(keys, str))
    context = pd.read_csv(labels_path, usecols=keys+['stand', 'zone_x_center', 'zone_y_center'],
                          dtype=dict.fromkeys(keys, str))
    frame = handoff.merge(train, on=keys, how='left', validate='one_to_one')
    frame = frame.merge(context, on=keys, how='left', validate='one_to_one')
    if not frame['split'].eq('train').all() or not frame['stand'].isin(['L', 'R']).all():
        raise ValueError('전달 표의 train ID 및 타석 방향을 확인하세요.')
    inner = frame['zone_id'].between(0, 8) & frame['field_status'].eq('observed')
    zone = frame.loc[inner, 'zone_id'].to_numpy(dtype=int)
    if (not np.allclose(frame.loc[inner, 'zone_x_center'], (zone % 3 - 1)*2/3)
            or not np.allclose(frame.loc[inner, 'zone_y_center'], (1 - zone // 3)*2/3)):
        raise ValueError('안쪽 zone의 대표 중앙점이 팀 정의와 다릅니다.')

    repetitions = 9999
    rng = np.random.default_rng(20261109)
    summaries, game_records, sample_records = [], [], []
    for kind, feature, axis, label in specs:
        metric = 'RMSE_to_game_equal_mean' if kind == 'concentration' else 'signed_mean_deviation'
        column = f'{metric}__{feature}__pkh_to_fs'
        eligible = (frame['field_status'].eq('observed') & np.isfinite(frame[column])
                    & frame[f'valid_points__{feature}__pkh_to_fs'].eq(30))
        if kind == 'direction':
            eligible &= inner
        cells = []
        for (game, stand), cell in frame.loc[eligible].groupby(['game_pk', 'stand'], sort=True):
            values = cell[column].to_numpy(dtype=float)
            z = cell['zone_id'].to_numpy(dtype=int)
            if kind == 'concentration':
                near = np.flatnonzero(values < np.median(values))
                far = np.flatnonzero(values >= np.median(values))
                if min(len(near), len(far)) < 2:
                    continue
                # 표본 크기가 달라도 같은 zone 쌍의 비율로 비교한다.
                ni, nj = np.triu_indices(len(near), k=1)
                fi, fj = np.triu_indices(len(far), k=1)
                near_left, near_right = near[ni], near[nj]
                far_left, far_right = far[fi], far[fj]
                near_rate = np.mean(z[near_left] == z[near_right])
                far_rate = np.mean(z[far_left] == z[far_right])
                effect = 100*(near_rate-far_rate)
                permuted = rng.permuted(np.broadcast_to(z, (repetitions, len(z))), axis=1)
                permuted_effect = 100*(np.mean(permuted[:, near_left] == permuted[:, near_right], axis=1)
                                       - np.mean(permuted[:, far_left] == permuted[:, far_right], axis=1))
                weight = 1.0
                group_label = np.where(values < np.median(values), 'near', 'far')
            else:
                # 대표 중앙점 간 한 칸을 단위로 쓰고 경기·타석별 평균을 제거한다.
                x = cell[axis].to_numpy(dtype=float)*1.5
                x -= x.mean()
                y = values-values.mean()
                weight = float(x @ x)
                if weight == 0:
                    continue
                effect = float(x @ y)/weight
                permuted = rng.permuted(np.broadcast_to(x, (repetitions, len(x))), axis=1)
                permuted_effect = (permuted @ y)/weight
                near_rate = far_rate = np.nan
                group_label = np.full(len(cell), 'inner_zone')
            cells.append(dict(game_pk=game, pitches=len(cell), effect=effect, weight=weight,
                              near_rate=near_rate, far_rate=far_rate, null=permuted_effect))
            sample_records.extend(dict(analysis=kind, feature=feature, video_id=vid, game_pk=game,
                                       stand=stand, zone_id=int(zi), group=group)
                                  for vid, zi, group in zip(cell['video_id'], z, group_label))

        if not cells:
            raise ValueError(f'{kind} / {feature}의 비교 가능한 조건이 부족합니다.')
        by_game, game_null = [], []
        for game, game_cells in pd.DataFrame(cells).groupby('game_pk', sort=True):
            weights = game_cells['weight'].to_numpy(dtype=float)
            by_game.append(dict(game_pk=game, pitches=int(game_cells['pitches'].sum()), cells=len(game_cells),
                                effect=float(np.average(game_cells['effect'], weights=weights)),
                                near_rate=float(game_cells['near_rate'].mean()), far_rate=float(game_cells['far_rate'].mean())))
            game_null.append(np.average(np.stack(game_cells['null']), weights=weights, axis=0))
        games = pd.DataFrame(by_game)
        if len(games) < 2:
            raise ValueError(f'{kind} / {feature}의 비교 가능한 경기가 부족합니다.')
        effects = games['effect'].to_numpy()
        effect = float(effects.mean())
        null = np.mean(game_null, axis=0)
        ci = np.quantile(rng.choice(effects, size=(4000, len(games)), replace=True).mean(axis=1), [.025, .975])
        unit = 'percentage points' if kind == 'concentration' else ('deg per row' if feature == 'throw_elbow_angle' else 'torso lengths per column')
        summaries.append(dict(analysis=kind, feature=feature, axis=axis, label=label, unit=unit,
                              eligible_pitches=int(eligible.sum()), analyzed_pitches=int(games['pitches'].sum()),
                              games=len(games), cells=int(games['cells'].sum()),
                              near_same_zone_pct=100*games['near_rate'].mean(), far_same_zone_pct=100*games['far_rate'].mean(),
                              effect=effect, ci95_low=ci[0], ci95_high=ci[1],
                              p_two_sided=(1+np.count_nonzero(np.abs(null) >= abs(effect)))/(1+repetitions)))
        game_records.append(games.assign(analysis=kind, feature=feature))

    summary = pd.DataFrame(summaries)
    p_values = summary['p_two_sided'].to_numpy()
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p_values[order] * np.arange(len(order), 0, -1)))
    summary['p_holm'] = adjusted
    (output_dir / 'tables').mkdir(parents=True)
    (output_dir / 'figures').mkdir()
    summary.to_csv(output_dir / 'tables/summary.csv', index=False)
    pd.concat(game_records, ignore_index=True).to_csv(output_dir / 'tables/by_game.csv', index=False)
    pd.DataFrame(sample_records).to_csv(output_dir / 'tables/pitch_support.csv', index=False)

    fig, axes = plt.subplot_mosaic([['concentration', 'concentration'], ['elbow', 'wrist']], figsize=(11, 6), layout='constrained')
    for name, rows in [('concentration', summary.iloc[:3]), ('elbow', summary.iloc[3:4]), ('wrist', summary.iloc[4:5])]:
        ax = axes[name]
        y = np.arange(len(rows))
        ax.axvline(0, color='#777777', lw=1)
        for i, row in enumerate(rows.itertuples()):
            ax.plot([row.ci95_low, row.ci95_high], [i, i], color='#246a8d', lw=2)
            ax.scatter(row.effect, i, color='#246a8d', zorder=3)
        ax.set_yticks(y, [f'{row.label} | {row.analyzed_pitches} pitches, {row.games} games' for row in rows.itertuples()] if name == 'concentration' else [])
        ax.set_ylim(-.6, len(rows)-.4)
        ax.invert_yaxis()
        if name == 'concentration':
            ax.set(xlabel='Near minus far same-zone rate (percentage points)', title='Zone concentration')
        else:
            ax.set(xlabel=rows['unit'].iat[0], title=rows['label'].iat[0])
    fig.suptitle('RQ2 secondary analyses | PKH to FS | individual 95% game-bootstrap intervals')
    fig.savefig(output_dir / 'figures/rq2_secondary.png', dpi=160)
    plt.close(fig)
    print(summary.drop(columns='label').to_string(index=False))


def tempo_context_cells(frame, factors):
    """같은 경기와 지정한 타석 조건에서 두 종류의 zone 쌍이 있는 그룹을 반환한다."""
    cells = []
    for _, group in frame.groupby(['game_pk', *factors], sort=True):
        zone = group['zone_id'].to_numpy(dtype=int)
        if len(set(zone)) > 1 and len(set(zone)) < len(zone):
            cells.append((group['game_pk'].iat[0], group))
    return cells


def tempo_context_estimate(frame, factors, rng):
    """조건별 차이 → 경기별 평균 → 경기 균등 평균 순서로 요약한다."""
    records = []
    for game, group in tempo_context_cells(frame, factors):
        z = group['zone_id'].to_numpy(dtype=int)
        t = group[TEMPO].to_numpy(dtype=float)
        left, right = np.triu_indices(len(t), k=1)
        distances = np.abs(t[left] - t[right])
        same = z[left] == z[right]
        n_same = int(same.sum())
        n_other = len(same) - n_same
        same_mean = float(distances[same].mean())
        other_mean = float(distances[~same].mean())
        records.append(dict(game_pk=game, pitches=len(group), same_pairs=n_same, different_pairs=n_other,
                            same_mean_ms=same_mean, different_mean_ms=other_mean,
                            difference_ms=other_mean-same_mean))
    by_cell = pd.DataFrame(records)
    if not records or by_cell['game_pk'].nunique() < 2:
        raise ValueError(f'조건 {factors}에서 비교 가능한 경기가 부족합니다.')
    games = by_cell.groupby('game_pk', sort=True)
    by_game = games[['same_mean_ms', 'different_mean_ms', 'difference_ms']].mean()
    by_game = by_game.join(games[['pitches', 'same_pairs', 'different_pairs']].sum())
    by_game['cells'] = games.size()
    values = by_game['difference_ms'].to_numpy()
    effect = values.mean()
    ci = np.quantile(rng.choice(values, size=(4000, len(values)), replace=True).mean(axis=1), [.025, .975])
    summary = dict(input_pitches=len(frame), analyzed_pitches=int(by_game['pitches'].sum()), games=len(by_game), cells=len(by_cell),
                   same_pairs=int(by_game['same_pairs'].sum()), different_pairs=int(by_game['different_pairs'].sum()),
                   same_mean_ms=by_game['same_mean_ms'].mean(), different_mean_ms=by_game['different_mean_ms'].mean(),
                   difference_ms=effect, ci95_low_ms=ci[0], ci95_high_ms=ci[1])
    return summary, by_game.reset_index()


def compare_tempo_context(joined, labels_path, output_dir):
    """템포 결과에서 표본 제한과 경기 내 타석 조건의 영향을 구분한다."""
    keys = ['video_id', 'pitch_uid', 'game_pk']
    labels = pd.read_csv(labels_path, usecols=keys + ['stand', 'balls', 'strikes'], dtype=dict.fromkeys(keys, str))
    frame = joined.merge(labels, on=keys, how='left', validate='one_to_one')
    if not frame['stand'].isin(['L', 'R']).all() or not frame['field_status'].eq('observed').all():
        raise ValueError('타자 좌우 정보와 관측 zone을 확인하세요.')
    if not np.isfinite(frame[TEMPO]).all() or not frame[TEMPO].gt(0).all():
        raise ValueError('PKH→FS 소요 시간을 확인하세요.')
    count = frame.loc[frame['balls'].isin(range(4)) & frame['strikes'].isin(range(3))]
    exact_factors = ['stand', 'balls', 'strikes']
    stand_ids = {vid for _, group in tempo_context_cells(frame, ['stand']) for vid in group['video_id']}
    exact_ids = {vid for _, group in tempo_context_cells(count, exact_factors) for vid in group['video_id']}
    stand_sample = frame.loc[frame['video_id'].isin(stand_ids)]
    exact_sample = count.loc[count['video_id'].isin(exact_ids)]
    cases = [
        ('all_game', frame, []),
        ('stand_sample_game', stand_sample, []),
        ('stand_sample_stand', stand_sample, ['stand']),
        ('count_available_game', count, []),
        ('exact_sample_game', exact_sample, []),
        ('exact_sample_stand', exact_sample, ['stand']),
        ('exact_sample_stand_count', exact_sample, exact_factors),
    ]
    summaries, games = [], []
    rng = np.random.default_rng(20261109)
    for name, sample, factors in cases:
        result, by_game = tempo_context_estimate(sample, factors, rng)
        summaries.append(dict(comparison=name, **result))
        games.append(by_game.assign(comparison=name))
    summary = pd.DataFrame(summaries)
    (output_dir / 'tables').mkdir(parents=True)
    (output_dir / 'figures').mkdir()
    summary.to_csv(output_dir / 'tables/summary.csv', index=False)
    pd.concat(games, ignore_index=True).to_csv(output_dir / 'tables/by_game.csv', index=False)
    frame[keys + ['stand', 'balls', 'strikes']].assign(
        count_available=frame['video_id'].isin(count['video_id']),
        stand_sample=frame['video_id'].isin(stand_ids),
        exact_sample=frame['video_id'].isin(exact_ids),
    ).to_csv(output_dir / 'tables/pitch_support.csv', index=False)
    labels = ['All: game', 'Stand sample: game', 'Stand sample: game + stand',
              'Known count: game', 'Exact sample: game', 'Exact sample: game + stand',
              'Exact sample: game + stand + count']
    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    y = np.arange(len(summary))
    ax.axvline(0, color='#777777', lw=1)
    ax.errorbar(summary['difference_ms'], y,
                xerr=[summary['difference_ms']-summary['ci95_low_ms'], summary['ci95_high_ms']-summary['difference_ms']],
                fmt='o', color='#246a8d', capsize=4)
    ax.set_yticks(y, [f'{label} ({n} pitches, {g} games)' for label, n, g in
                      zip(labels, summary['analyzed_pitches'], summary['games'])])
    ax.invert_yaxis()
    ax.set_xlabel('Different-zone minus same-zone timing distance (ms)')
    fig.suptitle('PKH to FS tempo | context sensitivity\nIndividual 95% game-bootstrap intervals', fontsize=13)
    fig.savefig(output_dir / 'figures/tempo_context.png', dpi=160)
    plt.close(fig)
    print(summary.to_string(index=False))


def compare_extended(joined, values, output_dir):
    """공통 투구 쌍으로 추가 세 항목을 비교하고 세 p값을 Holm 보정한다."""
    repetitions = 9999
    rng = np.random.default_rng(20261109)
    null_sum = np.zeros((repetitions, len(EXTENDED)))
    records = []
    joined['eligible'] = np.column_stack([np.isfinite(x).all(axis=1) for x in values]).all(axis=1)
    joined['eligible'] &= joined['field_status'].eq('observed') & joined[TEMPO].gt(0)
    joined['comparable_game'] = False
    for game, subset in joined.loc[joined['eligible']].groupby('game_pk', sort=True):
        index = subset.index.to_numpy()
        zone = subset['zone_id'].to_numpy(dtype=int)
        left, right = np.triu_indices(len(index), k=1)
        same = zone[left] == zone[right]
        if not same.any() or same.all():
            continue
        joined.loc[index, 'comparable_game'] = True
        distances = np.column_stack([
            np.sqrt(np.mean((x[index[left]] - x[index[right]]) ** 2, axis=1)) for x in values
        ])
        same_count = int(same.sum())
        different_count = len(same) - same_count
        same_mean = distances[same].mean(axis=0)
        different_mean = distances[~same].mean(axis=0)
        for j, (feature, unit, _) in enumerate(EXTENDED):
            records.append(dict(game_pk=game, feature=feature, unit=unit, pitches=len(index),
                                same_pairs=same_count, different_pairs=different_count,
                                same_mean=same_mean[j], different_mean=different_mean[j],
                                difference=different_mean[j]-same_mean[j]))
        # 모든 항목에 같은 투구별 zone 셔플을 적용한다.
        shuffled = np.stack([rng.permutation(zone) for _ in range(repetitions)])
        for start in range(0, repetitions, 256):
            stop = min(start + 256, repetitions)
            labels = shuffled[start:stop]
            same_mask = labels[:, left] == labels[:, right]
            same_sum = same_mask @ distances
            null_sum[start:stop] += (distances.sum(axis=0)-same_sum)/different_count - same_sum/same_count

    by_game = pd.DataFrame(records)
    n_games = int(joined.loc[joined['comparable_game'], 'game_pk'].nunique())
    if n_games < 2:
        raise ValueError('두 종류의 투구 쌍을 모두 가진 경기가 부족합니다.')
    null = null_sum / n_games
    bootstrap_indices = rng.integers(n_games, size=(4000, n_games))
    rows = []
    for j, (feature, unit, _) in enumerate(EXTENDED):
        group = by_game.loc[by_game['feature'].eq(feature)]
        effects = group['difference'].to_numpy()
        effect = effects.mean()
        ci = np.quantile(effects[bootstrap_indices].mean(axis=1), [.025, .975])
        rows.append(dict(feature=feature, unit=unit, rq1_pitches=len(joined),
                         analyzed_pitches=int(group['pitches'].sum()), games=n_games,
                         zones=joined.loc[joined['comparable_game'], 'zone_id'].nunique(),
                         same_pairs=int(group['same_pairs'].sum()), different_pairs=int(group['different_pairs'].sum()),
                         same_mean=group['same_mean'].mean(), different_mean=group['different_mean'].mean(),
                         difference=effect, ci95_low=ci[0], ci95_high=ci[1],
                         p_two_sided=(1+np.count_nonzero(np.abs(null[:, j]) >= abs(effect)))/(1+repetitions),
                         permutations=repetitions, bootstrap_replicates=len(bootstrap_indices)))
    summary = pd.DataFrame(rows)
    p_values = summary['p_two_sided'].to_numpy()
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p_values[order] * np.arange(len(order), 0, -1)))
    summary['p_holm'] = adjusted

    (output_dir / 'tables').mkdir(parents=True)
    (output_dir / 'figures').mkdir()
    summary.to_csv(output_dir / 'tables/summary.csv', index=False)
    by_game.to_csv(output_dir / 'tables/by_game.csv', index=False)
    joined[['video_id', 'pitch_uid', 'game_pk', 'zone_source_raw', 'zone_id', 'eligible', 'comparable_game']].to_csv(
        output_dir / 'tables/pitch_eligibility.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout='constrained')
    for j, (ax, (_, unit, label)) in enumerate(zip(axes, EXTENDED)):
        row = summary.iloc[j]
        ax.axvline(0, color='#666666', linewidth=1)
        ax.errorbar(row.difference, 0, xerr=[[row.difference-row.ci95_low], [row.ci95_high-row.difference]],
                    fmt='o', color='#246a8d', capsize=4)
        ax.set_yticks([])
        ax.set(xlabel=f'Different-zone minus same-zone ({unit})',
               title=f'{label}\nHolm p = {row.p_holm:.3f}')
    fig.suptitle(f'RQ2 follow-up | PKH to FS | {int(summary.analyzed_pitches.iloc[0])} pitches, {n_games} games\n'
                 'Equal-game mean differences and individual 95% game-bootstrap intervals')
    fig.savefig(output_dir / 'figures/rq2_three_comparisons.png', dpi=160)
    plt.close(fig)
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-manifest', type=Path, required=True)
    parser.add_argument('--rq1-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--extended', action='store_true', help='팔꿈치·손목–골반 거리·원래 소요 시간의 추가 비교')
    mode.add_argument('--context-labels', type=Path, help='템포 민감도에 사용할 labels_context.csv')
    mode.add_argument('--secondary-labels', type=Path, help='RQ2 보조 분석에 사용할 labels_context.csv')
    mode.add_argument('--elbow-zone-labels', type=Path, help='팔꿈치 zone별 평균 분석에 사용할 labels_context.csv')
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('새 출력 폴더를 지정하세요.')

    ids = ['video_id', 'pitch_uid', 'game_pk']
    train = pd.read_csv(args.train_manifest, dtype=dict.fromkeys(ids, str))
    if not train['split'].eq('train').all() or not train['pitch_type'].eq('FF').all():
        raise ValueError('train 포심 manifest만 사용하세요.')
    if train[ids].isna().any().any() or not train['pitch_uid'].is_unique or not train['video_id'].is_unique:
        raise ValueError('train의 투구·영상·경기 ID를 확인하세요.')
    observed = train['field_status'].eq('observed')
    zone_map = {raw: index for index, raw in enumerate([*range(1, 10), *range(11, 15)])}
    expected = train.loc[observed, 'zone_source_raw'].map(zone_map)
    if expected.isna().any() or not expected.eq(train.loc[observed, 'zone_id']).all():
        raise ValueError('관측 zone의 원본 번호와 변환 번호가 일치하지 않습니다.')

    handoff_path = args.rq1_dir / 'timing_comparison/tables/rq2_motion_timing_handoff.csv'
    if args.elbow_zone_labels:
        return compare_elbow_zones(train, handoff_path, args.elbow_zone_labels, args.output_dir)
    if args.secondary_labels:
        return compare_secondary(train, handoff_path, args.secondary_labels, args.output_dir)
    handoff = pd.read_csv(handoff_path,
                          usecols=ids + ([TEMPO] if args.extended or args.context_labels else []), dtype=dict.fromkeys(ids, str))
    with np.load(args.rq1_dir / 'rq1_arrays.npz', allow_pickle=False) as arrays:
        features = arrays['feature_names'].tolist()
        knee = features.index('lead_knee_angle')
        if arrays['units'][knee] != 'deg':
            raise ValueError('왼무릎 각도 단위를 확인하세요.')
        axis = arrays['phase_axis']
        points = (axis >= 1) & (axis < 2)
        if points.sum() != 30:
            raise ValueError('PKH→FS 구간의 기존 30점 표시 격자가 필요합니다.')
        dba = arrays['DBA_X'][:, points, knee]
        event = arrays['Event_X'][:, points, knee]
        if args.extended:
            trajectories = []
            for feature, unit, _ in EXTENDED[:2]:
                column = features.index(feature)
                if arrays['units'][column] != unit:
                    raise ValueError(f'{feature} 단위를 확인하세요.')
                trajectories.append(arrays['DBA_X'][:, points, column])
        array_ids = pd.DataFrame({'video_id': arrays['video_id'], 'game_pk': arrays['game_id']})
    joined = array_ids.merge(handoff, on=['video_id', 'game_pk'], how='left', validate='one_to_one')
    joined = joined.merge(train, on=ids, how='left', validate='one_to_one')
    if len(handoff) != len(joined) or not joined['split'].eq('train').all():
        raise ValueError('RQ1 배열, 편차 표와 train manifest의 투구가 일치하지 않습니다.')
    if args.context_labels:
        return compare_tempo_context(joined, args.context_labels, args.output_dir)
    if args.extended:
        return compare_extended(joined, trajectories + [joined[[TEMPO]].to_numpy(dtype=float)], args.output_dir)
    complete = np.isfinite(dba).all(axis=1) & np.isfinite(event).all(axis=1)
    joined['eligible'] = complete & joined['field_status'].eq('observed')
    joined['comparable_game'] = False

    repetitions = 9999
    rng = np.random.default_rng(20261109)
    permutation_statistics = []
    game_rows = []
    for game, subset in joined.loc[joined['eligible']].groupby('game_pk', sort=True):
        index = subset.index.to_numpy()
        zone = subset['zone_id'].to_numpy(dtype=int)
        left, right = np.triu_indices(len(zone), k=1)
        same = zone[left] == zone[right]
        if not same.any() or same.all():
            continue
        joined.loc[index, 'comparable_game'] = True
        distances = np.sqrt(np.mean((dba[index[left]] - dba[index[right]]) ** 2, axis=1))
        event_distances = np.sqrt(np.mean((event[index[left]] - event[index[right]]) ** 2, axis=1))
        # 투구 단위 permutation은 경기별 zone 빈도와 같은 zone 쌍의 수를 보존한다.
        shuffled = np.stack([rng.permutation(zone) for _ in range(repetitions)])
        perm_same = shuffled[:, left] == shuffled[:, right]
        same_sum = np.sum(perm_same * distances, axis=1)
        permutation_statistics.append((distances.sum() - same_sum) / (~same).sum() - same_sum / same.sum())
        game_rows.append({'game_pk': game, 'pitches': len(index), 'zones': len(set(zone)),
                          'same_pairs': int(same.sum()), 'different_pairs': int((~same).sum()),
                          'same_mean_deg': distances[same].mean(), 'different_mean_deg': distances[~same].mean(),
                          'difference_deg': distances[~same].mean() - distances[same].mean(),
                          'event_difference_deg': event_distances[~same].mean() - event_distances[same].mean()})

    games = pd.DataFrame(game_rows)
    if len(games) < 2:
        raise ValueError('같은 zone 쌍과 다른 zone 쌍을 모두 가진 경기가 부족합니다.')
    effects = games['difference_deg'].to_numpy()
    estimate = effects.mean()
    null = np.mean(permutation_statistics, axis=0)
    p_value = (1 + np.sum(np.abs(null) >= abs(estimate))) / (1 + repetitions)
    bootstrap = rng.choice(effects, size=(4000, len(effects)), replace=True).mean(axis=1)
    lo, hi = np.quantile(bootstrap, [.025, .975])
    summary = pd.DataFrame([{
        'train_pitches': len(train), 'rq1_pitches': len(joined), 'complete_observed_pitches': int(joined['eligible'].sum()),
        'analyzed_pitches': int(games['pitches'].sum()), 'games': len(games),
        'zones': joined.loc[joined['comparable_game'], 'zone_id'].nunique(),
        'same_pairs': int(games['same_pairs'].sum()), 'different_pairs': int(games['different_pairs'].sum()),
        'same_mean_deg': games['same_mean_deg'].mean(), 'different_mean_deg': games['different_mean_deg'].mean(),
        'difference_deg': estimate, 'ci95_low_deg': lo, 'ci95_high_deg': hi,
        'p_two_sided': p_value, 'permutations': repetitions, 'bootstrap_games': 4000,
        'event_difference_deg_descriptive': games['event_difference_deg'].mean(),
    }])

    out = args.output_dir
    (out / 'tables').mkdir(parents=True)
    (out / 'figures').mkdir()
    summary.to_csv(out / 'tables/summary.csv', index=False)
    games.to_csv(out / 'tables/by_game.csv', index=False)
    joined[ids + ['zone_source_raw', 'zone_id', 'eligible', 'comparable_game']].to_csv(out / 'tables/pitch_eligibility.csv', index=False)
    fig, (ax, null_ax) = plt.subplots(1, 2, figsize=(11, 4.8), layout='constrained')
    ax.scatter(np.arange(1, len(games) + 1), np.sort(effects), s=16, color='#246a8d')
    ax.axhline(0, color='#666666', linewidth=1)
    ax.axhline(estimate, color='#ba542d', label='Equal-game mean')
    ax.set(xlabel='Games ordered by observed difference', ylabel='Different-zone minus same-zone RMSE (degrees)',
           title='Within-game differences')
    ax.legend(frameon=False)
    null_ax.hist(null, bins=35, color='#86a9bc')
    null_ax.axvline(estimate, color='#ba542d', label='Observed difference')
    null_ax.set(xlabel='Equal-game mean difference (degrees)', ylabel='Permutations', title='Zones shuffled within games')
    null_ax.legend(frameon=False)
    fig.suptitle(f'RQ2 pilot | Left knee angle, PKH to FS | {int(games.pitches.sum())} train pitches in {len(games)} games')
    fig.savefig(out / 'figures/left_knee_zone_comparison.png', dpi=160)
    plt.close(fig)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
