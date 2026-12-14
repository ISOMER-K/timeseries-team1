"""전처리에서 사용하는 읽기 전용 입력 검사와 자료 읽기.

Accept a dataset directory (manifest.csv OR clip_manifest.csv), or an explicit
manifest CSV path. Preserve extra metadata/NPZ fields. No coordinate cleaning,
resampling, or event detection is performed here. Only right-handed COCO-17
inputs are currently supported; unknown handedness must be resolved upstream.

Input-only check:
    python input_data.py <dataset_dir_or_manifest.csv> --check-poses
"""
from pathlib import Path
import argparse
import json
import re

import numpy as np
import pandas as pd



# 표본 부족은 일반 오류와 구분해 전체 실행 진입점에 알립니다.
INSUFFICIENT_SAMPLES_EXIT = 4


def require_sample_counts(stage, counts):
    """처리 단계의 수량 요건에 부족하면 안내 후 중단합니다. 대체 처리는 하지 않습니다.

    counts: (대상 설명, 현재 개수, 필요 개수, 단위)의 목록.
    이 요건은 실행상의 조건이며 통계적 표본 충분성 기준이 아닙니다.
    """
    import sys
    shortages = [(name, current, required, unit) for name, current, required, unit in counts
                 if current < required]
    if not shortages:
        return
    print(f"\n[표본 부족] 단계: {stage}", file=sys.stderr, flush=True)
    for name, current, required, unit in shortages:
        print(f"- {name}: 현재 {current}{unit} / 기존 코드의 필요 수량 {required}{unit}",
              file=sys.stderr, flush=True)
    print("처리를 중단합니다. 이후 처리 방안은 팀 논의가 필요합니다.", file=sys.stderr, flush=True)
    raise SystemExit(INSUFFICIENT_SAMPLES_EXIT)


class InputDataError(ValueError):
    """Input information is missing, contradictory, or unsupported."""


ALIASES = {
    'original_frame_count': 'source_frame_count',
    'raw_frame_count': 'processed_frame_count',
    'competitor_segment_quality_score': 'segment_competing_quality_score',
}
BASE_COLUMNS = ['video_id', 'pitcher', 'date', 'pitch', 'fps', 'status', 'keypoint_file']
PROFILES = {
    'basic': [],
    'triage': ['original_frame_count', 'raw_frame_count', 'segment_start_frame',
               'segment_end_frame', 'segment_duration_seconds', 'segment_quality_score',
               'scene_cut_count'],
    'selection': ['segment_start_frame'],
}
COCO17 = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
          'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
          'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
          'left_knee', 'right_knee', 'left_ankle', 'right_ankle']
POSE_FIELDS = ['keypoints_xy', 'keypoint_scores', 'timestamps_sec',
               'pitcher_boxes_xyxy', 'scene_cut_score', 'frame_indices', 'keypoint_names']


def preprocessing_table(directory, name):
    """tables/ 또는 결과 폴더 최상위의 표를 읽습니다. 두 위치가 함께 있으면 중단합니다."""
    directory=Path(directory)
    found=[p for p in (directory/'tables'/name,directory/name) if p.is_file()]
    if len(found)!=1:
        raise InputDataError(f'{name}: 표가 없거나 두 위치에 함께 있습니다: {directory}')
    return found[0]


def manifest_path(source):
    source = Path(source).expanduser().resolve()
    if source.is_file():
        if source.suffix.lower() != '.csv':
            raise InputDataError(f'Expected a manifest CSV, not {source.name}')
        return source
    if not source.is_dir():
        raise InputDataError(f'Dataset directory or manifest does not exist: {source}')
    candidates = [source / name for name in ('manifest.csv', 'clip_manifest.csv')
                  if (source / name).is_file()]
    if not candidates:
        raise InputDataError(f'No manifest.csv or clip_manifest.csv in {source}')
    if len(candidates) != 1:
        raise InputDataError('Both manifest.csv and clip_manifest.csv exist. Pass the intended CSV path explicitly.')
    return candidates[0]


def pose_path(source, relative_path):
    if pd.isna(relative_path) or not str(relative_path).strip():
        raise InputDataError('keypoint_file is missing')
    root = Path(source).expanduser().resolve()
    if root.is_file():
        root = root.parent
    path = Path(str(relative_path))
    return (path if path.is_absolute() else root / path).resolve()


def _right_handed(frame):
    suffix = frame['pitcher'].astype('string').str.extract(r'\(([RL])\)\s*$', flags=re.I, expand=False).str.upper()
    explicit = pd.Series(pd.NA, index=frame.index, dtype='string')
    for col in ('throwing_hand', 'pitcher_hand', 'throws', 'handedness'):
        if col not in frame:
            continue
        raw = frame[col].astype('string').str.strip().str.upper()
        raw = raw.replace({'RIGHT': 'R', 'LEFT': 'L', 'RIGHT-HANDED': 'R', 'LEFT-HANDED': 'L'})
        invalid = raw.notna() & ~raw.isin(['R', 'L'])
        if invalid.any():
            raise InputDataError(f'Unsupported handedness value in {col}: {raw[invalid].iloc[0]}')
        conflict = explicit.notna() & raw.notna() & explicit.ne(raw)
        if conflict.any():
            raise InputDataError('Conflicting handedness columns')
        explicit = explicit.fillna(raw)
    conflict = explicit.notna() & suffix.notna() & explicit.ne(suffix)
    if conflict.any():
        raise InputDataError('Handedness conflicts with the pitcher name suffix')
    hand = explicit.fillna(suffix)
    bad = hand.isna() | hand.ne('R')
    if bad.any():
        ids = frame.loc[bad, 'video_id'].head(5).tolist()
        raise InputDataError(f'Only confirmed right-handed pitchers are supported; unknown/left-handed rows: {ids}')
    return hand.astype(str)


def read_manifest(source, profile='basic', check_files=True):
    """Normalize metadata names, verify schema, and preserve unconsumed columns.

    Missing optional quality metadata is recorded as unknown, not as valid/zero.
    The old and normalized alias columns both remain available to later steps.
    check_files=False is for inspecting metadata-only archives, not processing.
    """
    if profile not in PROFILES:
        raise InputDataError(f'Unknown input profile: {profile}')
    path = manifest_path(source)
    frame = pd.read_csv(path)
    if frame.empty:
        raise InputDataError(f'Manifest has no rows: {path}')
    missing = [c for c in BASE_COLUMNS if c not in frame]
    if missing:
        raise InputDataError(f'Missing required manifest columns: {missing}')
    if frame['video_id'].isna().any() or frame['video_id'].astype(str).str.strip().eq('').any():
        raise InputDataError('video_id must not be empty')
    if frame['video_id'].duplicated().any():
        raise InputDataError('video_id must be unique within a manifest')
    frame['throwing_hand'] = _right_handed(frame)
    try:
        dates = pd.to_datetime(frame['date'], errors='raise')
    except (ValueError, TypeError) as exc:
        raise InputDataError(f'Invalid date: {exc}') from exc
    if dates.isna().any():
        raise InputDataError('date must not be empty')
    years = dates.dt.year.astype(int)
    if 'season' not in frame:
        frame['season'] = years
    else:
        try:
            seasons = pd.to_numeric(frame['season'], errors='raise').fillna(years)
        except (ValueError, TypeError) as exc:
            raise InputDataError('season must be numeric') from exc
        if seasons.ne(years).any():
            raise InputDataError('season conflicts with the year in date')
        frame['season'] = seasons.astype(int)
    inferred_play_id = frame['video_id'].astype(str).str.removeprefix('play-')
    if 'play_id' not in frame:
        frame['play_id'] = inferred_play_id
    else:
        frame['play_id'] = frame['play_id'].fillna(inferred_play_id)
    for canonical, alias in ALIASES.items():
        if alias not in frame:
            continue
        try:
            other = pd.to_numeric(frame[alias], errors='raise')
            if canonical in frame:
                current = pd.to_numeric(frame[canonical], errors='raise')
                both = current.notna() & other.notna()
                if not np.isclose(current[both].astype(float), other[both].astype(float), rtol=1e-9, atol=1e-9).all():
                    raise InputDataError(f'Conflicting columns: {canonical} and {alias}')
                frame[canonical] = current.fillna(other)
            else:
                frame[canonical] = other
        except (TypeError, ValueError) as exc:
            if isinstance(exc, InputDataError):
                raise
            raise InputDataError(f'Expected numeric values in {canonical}/{alias}') from exc
    # These metadata may be absent in older extraction versions. Do not fabricate
    # an upstream quality judgement or a zero competitor score.
    if 'pose_quality_status' not in frame:
        frame['pose_quality_status'] = pd.NA
    if 'competitor_segment_quality_score' not in frame:
        frame['competitor_segment_quality_score'] = np.nan
    unknown = []
    for col in ('pose_quality_status', 'competitor_segment_quality_score'):
        absent = frame[col].isna()
        if col == 'pose_quality_status':
            absent = absent | frame[col].astype('string').str.lower().eq('unknown').fillna(False)
        unknown.append(absent)
    frame['input_metadata_missing'] = [
        '|'.join(col for col, absent in zip(('pose_quality_status', 'competitor_segment_quality_score'), flags) if absent)
        for flags in zip(*[m.tolist() for m in unknown])]
    frame['pose_quality_status'] = frame['pose_quality_status'].fillna('unknown')
    for col in ('error', 'video_link'):
        if col not in frame:
            frame[col] = pd.NA
    missing = [c for c in PROFILES[profile] if c not in frame]
    if missing:
        raise InputDataError(f'Missing columns required for {profile}: {missing}')
    numeric = ['fps', 'original_frame_count', 'raw_frame_count', 'segment_start_frame',
               'segment_end_frame', 'segment_duration_seconds', 'segment_quality_score',
               'competitor_segment_quality_score', 'scene_cut_count']
    for col in numeric:
        if col in frame:
            try:
                frame[col] = pd.to_numeric(frame[col], errors='raise')
            except (TypeError, ValueError) as exc:
                raise InputDataError(f'Expected numeric manifest column: {col}') from exc
    active = frame['keypoint_file'].notna() & frame['keypoint_file'].astype(str).str.strip().ne('')
    if (frame.loc[active, 'fps'].isna() | frame.loc[active, 'fps'].le(0) | ~np.isfinite(frame.loc[active, 'fps'])).any():
        raise InputDataError('fps must be finite and positive for rows with keypoint_file')
    for col in PROFILES[profile]:
        values = frame.loc[active, col]
        if values.isna().any() or not np.isfinite(values).all():
            raise InputDataError(f'{col} must be finite for rows with keypoint_file ({profile} input)')
    if check_files:
        absent = [str(pose_path(path, rel)) for rel in frame.loc[active, 'keypoint_file']
                  if not pose_path(path, rel).is_file()]
        if absent:
            raise InputDataError(f'{len(absent)} keypoint files missing; first files: {absent[:3]}')
    frame.attrs['input_manifest'] = str(path)
    return frame


def preserve_metadata(result, source):
    """Append source columns not already produced by this processing step."""
    if source['video_id'].duplicated().any() or result['video_id'].duplicated().any():
        raise InputDataError('Metadata joins require unique video_id values')
    if not result['video_id'].isin(source['video_id']).all():
        raise InputDataError('Result contains a video_id absent from source metadata')
    extra = [c for c in source if c not in result]
    if not extra:
        return result
    return result.merge(source[['video_id'] + extra], on='video_id', how='left', validate='one_to_one', sort=False)


def load_raw_pose(source, relative_path):
    """Read and validate COCO-17 arrays; return all original NPZ fields unchanged."""
    path = pose_path(source, relative_path)
    try:
        with np.load(path, allow_pickle=False) as z:
            pose = {key: z[key] for key in z.files}
    except (OSError, ValueError) as exc:
        raise InputDataError(f'Cannot read pose {path}: {exc}') from exc
    missing = [k for k in POSE_FIELDS if k not in pose]
    if missing:
        raise InputDataError(f'{path.name}: missing NPZ fields {missing}')
    xy = pose['keypoints_xy']
    if xy.ndim != 3 or xy.shape[1:] != (17, 2) or len(xy) < 3:
        raise InputDataError(f'{path.name}: keypoints_xy must have shape (T>=3, 17, 2), got {xy.shape}')
    n = len(xy)
    expected = {'keypoint_scores': (n, 17), 'timestamps_sec': (n,),
                'pitcher_boxes_xyxy': (n, 4), 'scene_cut_score': (n,),
                'frame_indices': (n,), 'keypoint_names': (17,)}
    for key, shape in expected.items():
        if pose[key].shape != shape:
            raise InputDataError(f'{path.name}: {key} must have shape {shape}, got {pose[key].shape}')
    for key in POSE_FIELDS:
        if key != 'keypoint_names' and not np.issubdtype(pose[key].dtype, np.number):
            raise InputDataError(f'{path.name}: {key} must be a numeric array')
    names = [str(v).lower().replace(' ', '_') for v in pose['keypoint_names']]
    names = [('left_' + v[2:]) if v.startswith('l_') else ('right_' + v[2:]) if v.startswith('r_') else v for v in names]
    if names != COCO17:
        raise InputDataError(f'{path.name}: unsupported joint order; expected COCO-17')
    time = pose['timestamps_sec']
    if not np.isfinite(time).all() or not (np.diff(time) > 0).all():
        raise InputDataError(f'{path.name}: timestamps_sec must be finite and strictly increasing')
    indices = pose['frame_indices']
    if not np.isfinite(indices).all() or not (np.diff(indices.astype(float)) > 0).all():
        raise InputDataError(f'{path.name}: frame_indices must be finite and strictly increasing')
    for key in ('keypoints_xy', 'keypoint_scores', 'pitcher_boxes_xyxy', 'scene_cut_score'):
        if np.isinf(pose[key]).any():
            raise InputDataError(f'{path.name}: {key} contains infinite values')
    return pose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--check-poses', action='store_true', help='Read and validate all referenced NPZ files; no outputs written')
    parser.add_argument('--metadata-only', action='store_true', help='Do not require referenced NPZ files to exist')
    args = parser.parse_args()
    if args.check_poses and args.metadata_only:
        parser.error('--check-poses and --metadata-only cannot be combined')
    try:
        frame = read_manifest(args.source, profile='triage', check_files=not args.metadata_only)
        checked = 0
        if args.check_poses:
            for rel in frame.loc[frame['keypoint_file'].notna(), 'keypoint_file']:
                load_raw_pose(args.source, rel)
                checked += 1
    except InputDataError as exc:
        parser.exit(2, f'Input check failed: {exc}\n')
    print(json.dumps(dict(manifest=frame.attrs['input_manifest'], rows=len(frame),
        pitchers=frame['pitcher'].value_counts().to_dict(),
        optional_quality_metadata_unknown_rows=int(frame['input_metadata_missing'].ne('').sum()),
        checked_pose_files=checked, processing_executed=False), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
