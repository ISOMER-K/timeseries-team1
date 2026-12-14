"""Cole RQ2 후속 분석. train 표본의 FS 대응, 템포 안정성, 위치 안/밖을 점검한다."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


FEATURES = ('throw_elbow_angle', 'lead_knee_angle', 'throw_wrist_pelvis_dist', 'bc_throw_wrist_x')
METRICS = ('pkh_fs_ms', 'elbow_change_deg', 'knee_change_deg', 'wrist_pelvis_change_torso')
ZONE_MAP = {z: i for i, z in enumerate((*range(1, 10), *range(11, 15)))}
N_PERM = 9999
N_BOOT = 4000
N_JITTER = 2000


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def indexed(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows) or '' in result:
        raise ValueError(f'키가 비어 있거나 중복됩니다: {key}')
    return result


def write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def offsets(lengths):
    return np.r_[0, np.cumsum(lengths)]


def load_samples(project):
    analysis = project / 'analysis'
    delivery = project / 'data/preprocessed/GerritCole_v2_no_affine/data'
    run = delivery / 'runs/gerrit_cole_v2'
    split = project / 'data/splits/Gerrit_Cole_FF_split_v1'
    all_split = read(split / 'split_manifest_v1.csv')
    game_split = defaultdict(set)
    for row in all_split:
        game_split[row['game_pk']].add(row['split'])
    assert len(indexed(all_split, 'pitch_uid')) == len(all_split)
    assert all(len(group) == 1 for group in game_split.values())
    assert {s: sum(group == {s} for group in game_split.values())
            for s in ('train', 'validation', 'test')} == {'train': 43, 'validation': 10, 'test': 13}
    train = indexed(read(split / 'train_manifest_v1.csv'), 'video_id')
    assert train == indexed([row for row in all_split if row['split'] == 'train'], 'video_id')
    labels = indexed([r for r in read(delivery / 'labels/labels_context.csv') if r['video_id'] in train], 'video_id')
    meta = indexed([r for r in read(delivery / 'raw/meta_v2/manifest_v2_full.csv') if r['video_id'] in train], 'video_id')
    events = indexed(read(run / 's4_events.csv'), 'video_id')
    prep = indexed(read(run / 's2_summary.csv'), 'video_id')
    common = indexed([r for r in read(analysis / 'GerritCole_RQ2_followup_20261109/tables/pitch_eligibility.csv')
                      if r['eligible'] == 'True'], 'video_id')
    assert len(train) == 1040 and len(common) == 960 and set(common) <= set(train)
    quality = {(r['video_id'], r['event']): r for r in read(
        analysis / 'GerritCole_RQ1_event_quality_20261108/tables/event_input_support.csv')}
    timing = indexed([r for r in read(analysis / 'GerritCole_RQ1_results_20261109/timing_comparison/tables/duration_pairs.csv')
                      if r['phase'] == 'pkh_fs'], 'video_id')
    assert timing.keys() == common.keys()
    cases = indexed([r for r in read(analysis / 'GerritCole_RQ1_video_review_20261109/event_review_index.csv')
                     if r['event'] == 'fs'], 'video_id')
    rows = []
    for video, row in train.items():
        label, raw = labels[video], meta[video]
        assert all(row[k] == label[k] for k in ('pitch_uid', 'game_pk', 'zone_source_raw', 'zone_id'))
        assert row['pitch_uid'] == raw['pitch_uid'] and row['game_pk'] == raw['game_pk']
        assert row['pitch_type'] == 'FF' and row['season'] in ('2022', '2023') and row['field_status'] == 'observed'
        raw_zone = int(row['zone_source_raw'])
        assert int(row['zone_id']) == ZONE_MAP[raw_zone]
        assert label['outside'] == str(int(raw_zone > 9))
        known_count = label['count_available'] == 'True'
        count = f'{int(float(label["balls"]))}-{int(float(label["strikes"]))}' if known_count else 'unknown'
        e = events.get(video, {})
        required = [quality.get((video, event), {}) for event in ('pkh', 'fs')]
        strict = e.get('fs_method') == 'ankle_plant' and all(
            q.get('window_rows') == '3.0' and q.get('all_required_valid_in_window') == 'True'
            and all(q.get(k) == 'False' for k in ('any_interpolated_in_window', 'any_low_confidence_in_window',
                                                'any_missing_confidence_in_window')) for q in required)
        if video in common:
            assert all(row[k] == common[video][k] for k in ('pitch_uid', 'game_pk', 'zone_source_raw', 'zone_id'))
            assert e['pitch_uid'] == row['pitch_uid'] and e['game_id'] == row['game_pk']
        rows.append(dict(video_id=video, pitch_uid=row['pitch_uid'], game_pk=row['game_pk'], zone_raw=raw_zone,
                         zone_id=ZONE_MAP[raw_zone], location='inside' if raw_zone <= 9 else 'outside',
                         stand=label['stand'] or 'unknown', count=count, camera=raw['camera_view'] or 'unknown',
                         pose_qc=raw['pose_qc_status'] or 'unknown', fs_method=e.get('fs_method') or 'unknown',
                         timestamp_source=raw['timestamp_source'] or 'unknown', fps=prep.get(video, {}).get('fps', ''),
                         fps_native=prep.get(video, {}).get('fps_native', ''), event_qc=bool(required[1].get('event_qc_cohort') == 'True'),
                         common=video in common, strict_event_qc=strict, feature_complete=False))
    return analysis, run, rows, events, timing, cases


def sample_linear(grid, values, query):
    upper = np.searchsorted(grid, query, side='left')
    assert upper.max() < len(grid)
    lower = np.where(grid[upper] == query, upper, upper - 1)
    assert lower.min() >= 0
    weight = np.divide(query - grid[lower], grid[upper] - grid[lower], out=np.zeros_like(query, dtype=float),
                       where=upper != lower)
    return (1 - weight[:, None]) * values[lower] + weight[:, None] * values[upper], lower, upper


def extract_motion(analysis, run, common, events, timing, cases):
    rq1 = analysis / 'GerritCole_RQ1_results_20261109/rq1_arrays.npz'
    dba = analysis / 'GerritCole_RQ1_train_dba_20261108'
    with np.load(dba / 'templates.npz', allow_pickle=False) as template:
        knots = dict(zip(template['event_names'].tolist(), template['events_0']))
        assert str(template['fit_scope']) == 'train_only'
    with np.load(dba / 'dba_path.npz', allow_pickle=False) as path_file, \
         np.load(dba / 'source_frame_map.npz', allow_pickle=False) as source, \
         np.load(rq1, allow_pickle=False) as old, \
         np.load(run / 'features/features_ts.npz', allow_pickle=False) as smoothed, \
         np.load(run / 'features/features_ts_nosmooth.npz', allow_pickle=False) as unsmoothed:
        v_lookup = {v: i for i, v in enumerate(smoothed['video_id'])}
        p_lookup = {v: i for i, v in enumerate(path_file['video_id'])}
        o_lookup = {v: i for i, v in enumerate(old['video_id'])}
        assert set(o_lookup) == set(common)
        assert np.array_equal(smoothed['video_id'], unsmoothed['video_id'])
        assert np.array_equal(smoothed['length'], unsmoothed['length'])
        assert np.array_equal(smoothed['feature_names'], unsmoothed['feature_names'])
        assert np.array_equal(path_file['video_id'], source['video_id']) and np.array_equal(path_file['length'], source['length'])
        series_offsets, path_offsets = offsets(smoothed['length']), offsets(path_file['length'])
        feature_columns = [smoothed['feature_names'].tolist().index(n) for n in FEATURES]
        old_columns = [old['feature_names'].tolist().index(n) for n in FEATURES]
        smooth_x = smoothed['X'][:, feature_columns]
        raw_x = unsmoothed['X'][:, feature_columns]
        interp = smoothed['interp_mask'][:, feature_columns]
        times, frames = smoothed['timestamps_sec'], smoothed['frame_indices']
        for key, reference in [('timestamps_sec', times), ('frame_indices', frames)]:
            if key in unsmoothed.files:
                assert np.array_equal(reference, unsmoothed[key])
        paths, mapped_frames = path_file['path'], source['frame_indices']
        phase = old['phase_axis'][27:34]
        db_x = old['DBA_X'][:, 27:34, :][:, :, old_columns]
        ev_x = old['Event_X'][:, 27:34, :][:, :, old_columns]
        old_time = old['source_time'][:, 27:34]
        query = np.interp(phase, [1, 2, 3], [knots[k] for k in ('pkh', 'fs', 'br')])

    records = []
    for video, pitch in common.items():
        i, j, k = v_lookup[video], p_lookup[video], o_lookup[video]
        sl = slice(*series_offsets[i:i+2])
        ps = slice(*path_offsets[j:j+2])
        t, frame, x, raw, ip = times[sl], frames[sl], smooth_x[sl], raw_x[sl], interp[sl]
        path = paths[ps]
        e = events[video]
        pkh, fs, br = [int(float(e[n+'_idx'])) for n in ('pkh', 'fs', 'br')]
        assert 1 <= pkh < fs < br < len(t) and np.all(np.diff(t) > 0)
        assert np.array_equal(frame[path], mapped_frames[ps])
        for n, idx in zip(('pkh', 'fs', 'br'), (pkh, fs, br)):
            assert int(float(e[n+'_frame'])) == frame[idx] and abs(float(e['t_'+n])-t[idx]) <= .000051
        duration = (t[fs] - t[pkh]) * 1000
        assert np.isclose(duration, float(timing[video]['actual_detected_duration_ms']))
        db, lo, hi = sample_linear(np.arange(len(path)), x[path], query)
        ev_query = np.interp(phase, [1, 2, 3], t[[pkh, fs, br]])
        ev, ev_lo, ev_hi = sample_linear(t, x, ev_query)
        db_t = np.interp(query, np.arange(len(path)), t[path])
        assert np.allclose(db, db_x[k], equal_nan=True) and np.allclose(ev, ev_x[k], equal_nan=True)
        assert np.allclose(db_t, old_time[k])

        first, last = slice(pkh, pkh+3), slice(fs-3, fs)
        assert pkh+3 <= fs-3
        change = np.median(raw[last, :3], axis=0) - np.median(raw[first, :3], axis=0)
        smooth_change = np.median(x[last, :3], axis=0) - np.median(x[first, :3], axis=0)
        pitch['feature_complete'] = bool(np.isfinite(change).all() and np.isfinite(smooth_change).all())
        pitch['boundary_interpolation'] = bool(ip[first, :3].any() or ip[last, :3].any())
        pitch['padded_shift_ok'] = fs + 1 < br and pkh+1 < fs-1
        pitch['duration'] = duration
        pitch['step_ms'] = 1000 * np.median(np.diff(t[pkh:fs+1]))
        pitch['shift_offsets_ms'] = (1000 * (t[pkh-1:pkh+2] - t[pkh]), 1000 * (t[fs-1:fs+2] - t[fs]))
        pitch['change'] = np.r_[duration, change]
        pitch['smooth_change'] = np.r_[duration, smooth_change]
        pitch['mapping_offset_ms'] = (db_t[3] - t[fs]) * 1000
        pitch['jump_data'] = np.stack([x[fs]-x[fs-1], x[fs+1]-x[fs], db[3]-db[2], db[4]-db[3], ev[3]-ev[2], ev[4]-ev[3]])
        pitch['jump_time_ms'] = 1000 * np.r_[np.diff(t[fs-1:fs+2]), np.diff(db_t[2:5]), np.diff(ev_query[2:5])]
        if video in cases:
            case = cases[video]
            assert int(case['detected_original_frame']) == frame[fs]
            assert np.isclose(float(case['decoded_pts_sec']), t[fs], atol=.000051, rtol=0)
            samples = [('DBA', db, db_t, path[lo], path[hi]), ('Event', ev, ev_query, ev_lo, ev_hi)]
            for name, values, stamp, left, right in samples:
                for a in range(len(phase)):
                    records.append(dict(video_id=video, method=name, relative_display_point=a-3,
                                        time_sec=stamp[a], fs_relative_ms=1000*(stamp[a]-t[fs]),
                                        left_source_index=left[a], right_source_index=right[a], left_original_frame=frame[left[a]],
                                        right_original_frame=frame[right[a]], **dict(zip(FEATURES, values[a]))))
            for idx in range(fs-5, fs+6):
                records.append(dict(video_id=video, method='unwarped', relative_display_point=idx-fs,
                                    time_sec=t[idx], fs_relative_ms=1000*(t[idx]-t[fs]), left_source_index=idx,
                                    right_source_index=idx, left_original_frame=frame[idx], right_original_frame=frame[idx],
                                    **dict(zip(FEATURES, x[idx]))))
    return records


def group_games(rows):
    games = defaultdict(list)
    for row in rows:
        games[row['game_pk']].append(row)
    return dict(sorted(games.items()))


def support(cohorts):
    result = []
    for name, subset in cohorts.items():
        for dim in ('all', 'game_pk', 'zone_raw', 'stand', 'count', 'camera', 'pose_qc', 'event_qc',
                    'strict_event_qc', 'fs_method', 'timestamp_source', 'fps', 'fps_native'):
            values = defaultdict(list)
            for pitch in subset:
                values[pitch.get(dim, 'all')].append(pitch)
            for value, data in sorted(values.items(), key=lambda item: str(item[0])):
                inside = [r for r in data if r['location'] == 'inside']
                outside = [r for r in data if r['location'] == 'outside']
                gi, go = set(group_games(inside)), set(group_games(outside))
                eligible = [r for r in data if r['feature_complete']]
                result.append(dict(cohort=name, dimension=dim, level=value, n=len(data), games=len(gi|go),
                                   inside=len(inside), outside=len(outside), inside_games=len(gi), outside_games=len(go),
                                   both_games=len(gi&go), common_motion_complete=len(eligible)))
    return result


def bootstrap_mean(values, rng, weights=None):
    n = len(values)
    counts = rng.multinomial(n, np.full(n, 1/n), size=N_BOOT)
    if weights is None:
        return counts @ values / n
    return (counts @ (weights * values)) / (counts @ weights)


def pair_groups(rows):
    for game, subset in group_games(rows).items():
        a, b = np.triu_indices(len(subset), 1)
        z = np.array([p['zone_id'] for p in subset])
        same = z[a] == z[b]
        if same.any() and not same.all():
            yield game, subset, a, b, same


def pair_effects(rows, transform):
    result = []
    for game, subset, a, b, same in pair_groups(rows):
        duration = transform(subset)
        delta = np.abs(duration[..., a] - duration[..., b])
        same_mean, diff_mean = delta[..., same].mean(axis=-1), delta[..., ~same].mean(axis=-1)
        result.append((game, len(subset), same.sum(), (~same).sum(), same_mean, diff_mean, diff_mean-same_mean))
    return result


def timing_analysis(analysis, rows):
    rng = np.random.default_rng(2701)
    old = indexed([r for r in read(analysis / 'GerritCole_RQ2_followup_20261109/tables/by_game.csv')
                   if r['feature'] == 'pkh_fs_duration'], 'game_pk')
    base = lambda subset: np.array([p['duration'] for p in subset])
    pair = pair_effects(rows, base)
    effects = np.array([r[-1] for r in pair])
    weights = np.array([r[2]+r[3] for r in pair])
    games = []
    for game, n, same, different, sm, dm, eff in pair:
        check = old[game]
        assert (n, same, different) == tuple(int(check[k]) for k in ('pitches', 'same_pairs', 'different_pairs'))
        assert np.allclose([sm, dm, eff], [float(check[k]) for k in ('same_mean', 'different_mean', 'difference')])
        games.append(dict(game_pk=game, pitches=n, same_pairs=same, different_pairs=different,
                          same_mean_ms=sm, different_mean_ms=dm, effect_ms=eff, pair_weight=(same+different)/weights.sum(),
                          leave_one_out_ms=(effects.sum()-eff)/(len(effects)-1)))
    summaries = []

    def summarize(name, data, weighted=False):
        eff = np.array([r[-1] for r in data])
        w = np.array([r[2]+r[3] for r in data]) if weighted else None
        ci = np.quantile(bootstrap_mean(eff, rng, w), [.025, .975])
        summaries.append(dict(scenario=name, pitches=sum(r[1] for r in data), games=len(data),
                              effect_ms=np.average(eff, weights=w), range_low_ms=ci[0], range_high_ms=ci[1],
                              interval_type='95% game bootstrap', positive_games=np.count_nonzero(eff > 0)))

    summarize('original_equal_game', pair)
    summarize('original_weighted_by_total_pairs', pair, weighted=True)
    summarize('strict_pkh_fs_qc', pair_effects([r for r in rows if r['strict_event_qc']], base))
    matched = [r for r in rows if r['padded_shift_ok']]
    summarize('shift_sample_unmodified', pair_effects(matched, base))
    for pkh, fs in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        def shifted(subset):
            return base(subset) + np.array([p['shift_offsets_ms'][1][fs+1]-p['shift_offsets_ms'][0][pkh+1] for p in subset])
        summarize(f'pkh_{pkh:+d}_fs_{fs:+d}', pair_effects(matched, shifted))

    def jitter(subset):
        delta = np.array([p['shift_offsets_ms'] for p in subset])
        ix = np.arange(len(subset))
        j = rng.integers(0, 3, size=(2, N_JITTER, len(subset)))
        return base(subset) + delta[ix, 1, j[1]] - delta[ix, 0, j[0]]

    perturbed = pair_effects(matched, jitter)
    values = np.mean([r[-1] for r in perturbed], axis=0)
    lo, median, hi = np.quantile(values, [.025, .5, .975])
    summaries.append(dict(scenario='independent_jitter_both_events', pitches=sum(r[1] for r in perturbed),
                          games=len(perturbed), effect_ms=median, range_low_ms=lo, range_high_ms=hi,
                          interval_type='central 95% of 2000 perturbations', positive_games=''))
    return games, summaries, values


def compare_location(rows, value_key, stance=False):
    rng = np.random.default_rng(2931)
    game_effects, detail = [], []
    perm = np.zeros((N_PERM, len(METRICS)))
    for game, pitches in group_games(rows).items():
        cells = [[p for p in pitches if p['stand'] == s] for s in ('L', 'R')] if stance else [pitches]
        cells = [cell for cell in cells if len({p['location'] for p in cell}) == 2]
        if not cells:
            continue
        total = sum(map(len, cells))
        ins_mean = np.zeros(len(METRICS))
        out_mean = ins_mean.copy()
        n_in = 0
        for cell in cells:
            inside = np.array([p['location'] == 'inside' for p in cell])
            v = np.stack([p[value_key] for p in cell])
            ni, no = int(inside.sum()), int((~inside).sum())
            weight = len(cell)/total
            ins_mean += weight*v[inside].mean(axis=0)
            out_mean += weight*v[~inside].mean(axis=0)
            n_in += ni
            shuffled = rng.permuted(np.broadcast_to(inside, (N_PERM, len(cell))), axis=1)
            perm += weight*(np.where(shuffled, 1/ni, -1/no) @ v)
        effect = ins_mean - out_mean
        game_effects.append(effect)
        detail.append(dict(game_pk=game, inside=n_in, outside=total-n_in,
                           **{f'inside_{m}': val for m, val in zip(METRICS, ins_mean)},
                           **{f'outside_{m}': val for m, val in zip(METRICS, out_mean)},
                           **{f'difference_{m}': val for m, val in zip(METRICS, effect)}))
    n_games = len(game_effects)
    observed = np.mean(game_effects, axis=0)
    p = (1 + np.count_nonzero(np.abs(perm/n_games) >= np.abs(observed), axis=0))/(1+N_PERM)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    ci = np.quantile(bootstrap_mean(np.array(game_effects), rng), [.025, .975], axis=0)
    summary = [dict(setting='stance' if stance else value_key, feature=metric, inside=sum(r['inside'] for r in detail),
                    outside=sum(r['outside'] for r in detail), games=n_games,
                    inside_game_mean=np.mean([r[f'inside_{metric}'] for r in detail]),
                    outside_game_mean=np.mean([r[f'outside_{metric}'] for r in detail]),
                    effect=observed[i], ci95_low=ci[0, i], ci95_high=ci[1, i], p=p[i], p_holm=adjusted[i],
                    positive_games=int(np.count_nonzero(np.array(game_effects)[:, i] > 0)))
               for i, metric in enumerate(METRICS)]
    return summary, detail


def fs_summary(rows):
    data = np.stack([r['jump_data'] for r in rows])
    times = np.stack([r['jump_time_ms'] for r in rows])
    types = ('unwarped_previous_to_fs', 'unwarped_fs_to_next', 'dba_previous_to_fs', 'dba_fs_to_next',
             'event_previous_to_fs', 'event_fs_to_next')
    return [dict(feature=feature, transition=name, finite=int(np.isfinite(data[:, j, i]).sum()),
                 signed_mean=float(np.nanmean(data[:, j, i])), median_abs=float(np.nanmedian(np.abs(data[:, j, i]))),
                 p90_abs=float(np.nanquantile(np.abs(data[:, j, i]), .9)), median_time_ms=float(np.median(times[:, j])),
                 identical_time=int(np.count_nonzero(np.abs(times[:, j]) < 1e-7)))
            for i, feature in enumerate(FEATURES) for j, name in enumerate(types)]


def plot_fs(path, records):
    videos = sorted({r['video_id'] for r in records})
    fig, axes = plt.subplots(3, len(videos), figsize=(10, 7.5), layout='constrained', squeeze=False, sharex=True)
    labels = ('Right elbow angle (°)', 'Left knee angle (°)', 'Wrist–pelvis distance (torso lengths)')
    for col, video in enumerate(videos):
        for i, feature in enumerate(FEATURES[:3]):
            ax = axes[i, col]
            for name, color, marker in (('unwarped', '#263038', 'o'), ('DBA', '#00788b', 's'), ('Event', '#b34710', '^')):
                group = [r for r in records if r['video_id'] == video and r['method'] == name]
                ax.plot([r['fs_relative_ms'] for r in group], [r[feature] for r in group], '-'+marker,
                        color=color, markersize=3, linewidth=1.4, label=name)
            ax.axvline(0, color='0.5', lw=.9, ls='--')
            ax.grid(axis='y', alpha=.24)
            if col == 0:
                ax.set_ylabel(labels[i], fontsize=9)
        axes[0, col].set_title(video[5:13])
        axes[-1, col].set_xlabel('Time from detected foot strike (ms)')
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle('FS boundary audit | Two clips with verified original frame timestamps')
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_timing(path, game, summary, jitter):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), layout='constrained')
    left, right = axes
    vals = np.sort([r['effect_ms'] for r in game])
    left.barh(np.arange(len(vals)), vals, color=np.where(vals>0, '#00788b', '#b34710'), height=.8)
    left.axvline(0, color='.4', lw=.9)
    left.axvline(vals.mean(), color='#152a3a', lw=1.4, ls='--', label='Equal-game mean')
    left.set(xlabel='Different-zone minus same-zone pair gap (ms)', ylabel='Games, sorted by effect', title='43 game-level effects')
    left.legend(frameon=False, fontsize=8)
    right.hist(jitter, bins=32, color='#00788b', alpha=.75)
    right.axvline(0, color='.4', lw=.9)
    baseline = next(r['effect_ms'] for r in summary if r['scenario'] == 'shift_sample_unmodified')
    right.axvline(baseline, color='#152a3a', lw=1.4, ls='--', label='Same pitches, no shift')
    right.set(xlabel='Equal-game effect (ms)', ylabel='Perturbations', title='Independent ±1-row event jitter')
    right.legend(frameon=False, fontsize=8)
    fig.suptitle('PKH to FS timing | Original same-zone pair comparison and sensitivity')
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_location(path, primary, sensitivity):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.2), layout='constrained')
    labels = ('Original duration (ms)', 'Elbow angle change (°)', 'Knee angle change (°)', 'Wrist–pelvis change (torso lengths)')
    for i, (ax, label) in enumerate(zip(axes.flat, labels)):
        ax.axvline(0, color='.5', lw=.9)
        for y, row, c in zip(range(3), (primary[i], sensitivity[i], sensitivity[i+4]), ('#00788b', '#777777', '#b34710')):
            ax.hlines(y, row['ci95_low'], row['ci95_high'], color=c, lw=2)
            ax.scatter(row['effect'], y, color=c, s=25)
        ax.set_yticks([0, 1, 2], ['Main', 'Smoothed', 'Within stance'])
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.grid(axis='x', alpha=.20)
    n = primary[0]['inside']+primary[0]['outside']
    fig.suptitle(f'Inside minus outside | PKH to FS | Main: {n} pitches, {primary[0]["games"]} games\nIndividual 95% game-bootstrap confidence intervals')
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    if out.exists():
        parser.error('새 출력 폴더를 지정하세요.')
    analysis, run, rows, events, timing, cases = load_samples(args.project_dir)
    common = {r['video_id']: r for r in rows if r['common']}
    fs_case = extract_motion(analysis, run, common, events, timing, cases)
    baseline = list(common.values())
    cohort = [r for r in baseline if r['feature_complete']]
    audits = support({'train': rows, 'common': baseline, 'location_complete': cohort})
    fs = fs_summary(baseline)
    timing_game, timing_summary, jitter = timing_analysis(analysis, baseline)
    primary, by_game = compare_location(cohort, 'change')
    smooth, _ = compare_location(cohort, 'smooth_change')
    stance, _ = compare_location(cohort, 'change', stance=True)
    (out / 'tables').mkdir(parents=True)
    (out / 'figures').mkdir()
    outputs = {'support': audits, 'fs_boundary_summary': fs, 'fs_source_examples': fs_case,
               'timing_by_game': timing_game, 'timing_sensitivity': timing_summary,
               'location_summary': primary+smooth+stance, 'location_by_game': by_game}
    for name, table in outputs.items():
        write(out / f'tables/{name}.csv', table)
    pitch_fields = ['video_id', 'pitch_uid', 'game_pk', 'zone_raw', 'zone_id', 'location', 'stand', 'count', 'camera',
                    'pose_qc', 'event_qc', 'fs_method', 'timestamp_source', 'fps', 'fps_native', 'common', 'strict_event_qc',
                    'feature_complete', 'boundary_interpolation', 'step_ms', 'mapping_offset_ms', 'padded_shift_ok']
    write(out / 'tables/sample_audit.csv', [{key: r.get(key, '') for key in pitch_fields} for r in rows])
    plot_fs(out / 'figures/fs_boundary_audit.png', fs_case)
    plot_timing(out / 'figures/timing_stability.png', timing_game, timing_summary, jitter)
    plot_location(out / 'figures/location_inside_outside.png', primary, smooth+stance)
    for item in audits:
        if item['dimension'] == 'all':
            print(item)
    print('Timing step median:', np.median([r['step_ms'] for r in baseline]))
    print('FS DBA median absolute offset:', np.median(np.abs([r['mapping_offset_ms'] for r in baseline])))
    print('Positive jitter runs:', np.count_nonzero(jitter > 0), '/', len(jitter))
    for item in timing_summary+primary+smooth+stance:
        print(item)


if __name__ == '__main__':
    main()
