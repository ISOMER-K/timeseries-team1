"""Cole train 후기 구간의 프레임 품질과 이벤트 경계 민감도를 위치 라벨 없이 점검한다."""

import argparse
import csv
from pathlib import Path

import numpy as np


JOINTS = {
    'throw_elbow_angle': ('throw_shoulder', 'throw_elbow', 'throw_wrist'),
    'lead_knee_angle': ('lead_hip', 'lead_knee', 'lead_ankle'),
    'throw_wrist_pelvis_dist': ('throw_wrist', 'lead_hip', 'back_hip'),
}
SHIFTS = {'base': (0, 0), 'fs_minus1': (-1, 0), 'fs_plus1': (1, 0),
          'br_minus1': (0, -1), 'br_plus1': (0, 1)}
MEASURES = ('endpoint_change', 'elapsed_time_mean')
CONFIDENCE = 0.30


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(project):
    run = project / 'data/preprocessed/GerritCole_v2_no_affine/data/runs/gerrit_cole_v2'
    train = {r['video_id']: r for r in read(project / 'data/splits/Gerrit_Cole_FF_split_v1/train_manifest_v1.csv')}
    candidates = [r['video_id'] for r in read(project / 'analysis/GerritCole_RQ2_followup_20261109/tables/pitch_eligibility.csv')
                  if r['eligible'] == 'True']
    assert len(candidates) == len(set(candidates)) == 960
    assert all(train[v]['split'] == 'train' and train[v]['pitch_type'] == 'FF' for v in candidates)
    assert len({train[v]['game_pk'] for v in candidates}) == 43
    events = {r['video_id']: r for r in read(run / 's4_events.csv')}
    with np.load(run / 'pose.npz', allow_pickle=False) as pose, \
         np.load(run / 'features/features_ts_nosmooth.npz', allow_pickle=False) as raw:
        ids, lengths = pose['video_id'], pose['length']
        assert np.array_equal(ids, raw['video_id']) and np.array_equal(lengths, raw['length'])
        index = {v: i for i, v in enumerate(ids)}
        assert len(index) == len(ids)
        offsets = np.r_[0, np.cumsum(lengths)]
        timestamps, frames = pose['timestamps_sec'], pose['frame_indices']
        names = pose['joint_names'].tolist()
        joints = {name: [names.index(j) for j in joint_names] for name, joint_names in JOINTS.items()}
        cols = [raw['feature_names'].tolist().index(name) for name in JOINTS]
        features = raw['X'][:, cols].astype(float)
        confidence = pose['kp_conf'].astype(float)
        good = (pose['valid'] & ~pose['interpolated'] & np.isfinite(confidence) & (confidence >= CONFIDENCE)
                & pose['frame_keep'][:, None])
        return candidates, train, events, index, offsets, timestamps, frames, features, good, names, joints


def compute(project):
    candidates, train, events, index, offsets, ts, frame, x, good, names, joints = load(project)
    ankle, wrist = names.index('lead_ankle'), names.index('throw_wrist')
    pitch_rows, measurements = [], []
    for video in candidates:
        row, event = train[video], events[video]
        assert row['pitch_uid'] == event['pitch_uid'] and row['game_pk'] == event['game_id']
        i = index[video]
        sl = slice(*offsets[i:i+2])
        t, values, quality = ts[sl], x[sl], good[sl]
        pkh, fs, br = [int(float(event[name+'_idx'])) for name in ('pkh', 'fs', 'br')]
        assert 0 <= pkh < fs < br < len(t) and np.all(np.diff(t) > 0)
        for name, k in [('fs', fs), ('br', br)]:
            assert int(float(event[name+'_frame'])) == frame[sl][k]
            assert abs(float(event['t_'+name])-t[k]) <= .000051
        fs_ok = fs > 0 and fs+1 < len(t) and quality[fs-1:fs+2, ankle].all()
        br_ok = br > 0 and br+1 < len(t) and quality[br-1:br+2, wrist].all()
        pitch = dict(video_id=video, pitch_uid=row['pitch_uid'], game_pk=row['game_pk'], fs_method=event['fs_method'],
                     fs_frame=frame[sl][fs], br_proxy_frame=frame[sl][br], intervals=br-fs,
                     duration_ms=(t[br]-t[fs])*1000, fs_clean_3rows=bool(fs_ok), br_wrist_clean_3rows=bool(br_ok))
        boundaries = {variant: (fs+df, br+db) for variant, (df, db) in SHIFTS.items()
                      if pkh < fs+df < br+db < len(t)}
        motion = {'duration_ms': {variant: (t[b]-t[a])*1000 for variant, (a, b) in boundaries.items()}}
        for j, (name, joint_ids) in enumerate(joints.items()):
            finite = np.isfinite(values[:, j])
            clean = finite & quality[:, joint_ids].all(axis=1)
            for subset, k in [('inclusive', slice(fs, br+1)), ('pre_br_proxy', slice(fs, br))]:
                pitch[f'{name}_{subset}_finite_rows'] = int(finite[k].sum())
                pitch[f'{name}_{subset}_clean_rows'] = int(clean[k].sum())
            pitch[f'{name}_all_shift_rows_clean'] = bool(
                boundaries.keys() == SHIFTS.keys() and clean[fs-1:br+2].all())
            for variant, (a, b) in boundaries.items():
                if finite[a:b+1].all():
                    v = values[a:b+1, j]
                    motion.setdefault((name, 'endpoint_change'), {})[variant] = v[-1]-v[0]
                    avg = np.dot(np.diff(t[a:b+1]), (v[:-1]+v[1:])/2)/(t[b]-t[a])
                    motion.setdefault((name, 'elapsed_time_mean'), {})[variant] = avg
        pitch_rows.append(pitch)
        measurements.append((pitch, motion))
    return pitch_rows, measurements


def summarize_support(rows):
    total = len(rows)
    result = []
    for name in JOINTS:
        for window, extra in [('inclusive', 1), ('pre_br_proxy', 0)]:
            count = np.array([r['intervals']+extra for r in rows])
            finite = np.array([r[f'{name}_{window}_finite_rows'] for r in rows])
            clean = np.array([r[f'{name}_{window}_clean_rows'] for r in rows])
            both = np.array([r['fs_clean_3rows'] and r['br_wrist_clean_3rows'] for r in rows])
            result.append(dict(feature=name, window=window, pitches=total, median_source_rows=np.median(count),
                               median_finite_rows=np.median(finite), median_clean_rows=np.median(clean),
                               min3_source=int((count >= 3).sum()), min3_finite=int((finite >= 3).sum()),
                               min3_clean=int((clean >= 3).sum()), all_finite=int((finite == count).sum()),
                               all_clean=int((clean == count).sum()), all_clean_min3=int(((clean == count)&(count >= 3)).sum()),
                               all_clean_min3_and_both_events=int(((clean == count)&(count >= 3)&both).sum())))
    return result


def summarize_sensitivity(measurements):
    result = []
    for key in ['duration_ms', *((feature, metric) for feature in JOINTS for metric in MEASURES)]:
        name, metric = key if isinstance(key, tuple) else ('timing', key)
        common = [(p, [m[key][v] for v in SHIFTS]) for p, m in measurements if m.get(key, {}).keys() == SHIFTS.keys()]
        strict = [(p, data) for p, data in common if p['fs_clean_3rows'] and p['br_wrist_clean_3rows']
                  and (name == 'timing' or p[f'{name}_all_shift_rows_clean'])]
        for setting, cohort in [('all_finite', common), ('strict', strict)]:
            if not cohort:
                continue
            values = np.array([data for _, data in cohort])
            base = values[:, 0]
            iqr = np.quantile(base, .75)-np.quantile(base, .25)
            for k, variant in enumerate(list(SHIFTS)[1:], 1):
                diffs = np.abs(values[:, k]-base)
                med = np.median(diffs)
                result.append(dict(feature=name, metric=metric, setting=setting, perturbation=variant,
                                   paired_pitches=len(cohort), paired_games=len({p['game_pk'] for p, _ in cohort}),
                                   baseline_median=np.median(base), baseline_iqr=iqr, median_abs_difference=med,
                                   p90_abs_difference=np.quantile(diffs, .90),
                                   median_difference_over_baseline_iqr=med/iqr if iqr > 0 else ''))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('새 출력 폴더를 지정하세요.')
    rows, measurements = compute(args.project_dir)
    support = summarize_support(rows)
    shifts = summarize_sensitivity(measurements)
    args.output_dir.mkdir(parents=True)
    for name, data in [('late_phase_pitch_qc', rows), ('late_phase_support', support), ('late_phase_sensitivity', shifts)]:
        write(args.output_dir / f'{name}.csv', data)
    durations = [r['duration_ms'] for r in rows]
    print('n, mean duration, median duration, median intervals:', len(rows), np.mean(durations),
          np.median(durations), np.median([r['intervals'] for r in rows]))
    print('FS and BR clean event neighborhoods:', sum(r['fs_clean_3rows'] for r in rows),
          sum(r['br_wrist_clean_3rows'] for r in rows), sum(r['fs_clean_3rows'] and r['br_wrist_clean_3rows'] for r in rows))
    for row in support:
        print(row)
    for metric in ['duration_ms', *MEASURES]:
        for feature in ('timing', *JOINTS):
            for setting in ('all_finite', 'strict'):
                candidates = [r for r in shifts if r['metric'] == metric and r['feature'] == feature
                              and r['setting'] == setting]
                if candidates:
                    worst = max(candidates, key=lambda r: r['median_abs_difference'])
                    print(feature, metric, setting, worst['paired_pitches'], worst['paired_games'],
                          worst['perturbation'], round(worst['median_abs_difference'], 5),
                          worst['median_difference_over_baseline_iqr'])


if __name__ == '__main__':
    main()
