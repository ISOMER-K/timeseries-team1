"""분석 입력 경로와 투수 선택을 공통으로 처리합니다. 좌표 계산·파일 쓰기는 하지 않습니다."""
from dataclasses import dataclass
from pathlib import Path
import argparse
import csv
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / 'data/preprocessed/GerritCole_30fps_v1'
READER_PATH = PROJECT_ROOT / 'preprocess/pose_io.py'


@dataclass(frozen=True)
class AnalysisInput:
    data_dir: Path
    pose: Path
    events: Path
    selection: Path
    reader: Path
    pitcher: str | None
    dtw_path: Path | None = None
    dtw_summary: Path | None = None


def table_path(directory, name):
    """기존 배포 자료의 tables/와 새 실행 결과의 최상위 표를 구분합니다."""
    candidates = [p for p in (directory / name, directory / 'tables' / name) if p.is_file()]
    if len(candidates) != 1:
        reason = '파일이 없습니다' if not candidates else '두 위치에 파일이 있어 모호합니다'
        raise ValueError(f'{name}: {reason}. 선택한 결과 폴더를 확인하세요: {directory}')
    return candidates[0]


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def preprocessing_directory(directory):
    """전처리 결과 자체·과거 preprocess/·새 data/preprocessed 구조를 구분합니다."""
    directory=Path(directory).expanduser().resolve()
    def complete(path):
        return path.is_dir() and ((path/'pose_30fps.npz').is_file() or (path/'pitcher_runs.json').is_file())
    candidates=[]
    for path in [directory,directory/'preprocess']:
        if complete(path):candidates.append(path.resolve())
    collections=[directory/'data/preprocessed',directory/'preprocessed']
    if directory.name=='preprocessed':collections.append(directory)
    for collection in collections:
        if collection.is_dir():
            candidates.extend(p.resolve() for p in sorted(collection.iterdir()) if complete(p))
    candidates=list(dict.fromkeys(candidates))
    if len(candidates)>1:
        raise ValueError('전처리 결과 후보가 여러 개입니다. 사용할 자료 폴더를 직접 지정하세요: '+', '.join(str(p) for p in candidates))
    return candidates[0] if candidates else directory


def resolve_analysis_input(directory, pitcher=None, require_dtw=False):
    """전처리 완료 결과 한 투수의 파일 경로를 확인합니다. 원시 NPZ 입력은 지원하지 않습니다."""
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f'분석할 전처리 결과 폴더가 없습니다: {directory}')
    directory=preprocessing_directory(directory)
    requested = pitcher
    mapping = directory / 'pitcher_runs.json'
    if mapping.is_file():
        try:
            runs = json.loads(mapping.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError) as exc:
            raise ValueError(f'투수 목록을 읽을 수 없습니다: {mapping}') from exc
        if not isinstance(runs,list) or not runs or any(not isinstance(r,dict) or not isinstance(r.get('pitcher'),str) or not isinstance(r.get('output'),str) for r in runs):
            raise ValueError('pitcher_runs.json의 투수·결과 경로 형식이 올바르지 않습니다.')
        choices = [r['pitcher'] for r in runs]
        if pitcher is None:
            raise ValueError('--pitcher로 분석할 투수 한 명을 지정하세요. 선택 가능: ' + ', '.join(choices))
        matches = [r for r in runs if r['pitcher'] == pitcher]
        if len(matches) != 1:
            raise ValueError('투수 이름이 없거나 중복됐습니다. 선택 가능: ' + ', '.join(choices))
        selected = (directory / matches[0]['output']).resolve()
        if selected == directory or not selected.is_relative_to(directory):
            raise ValueError('투수별 결과 경로가 선택한 결과 폴더의 하위 경로가 아닙니다.')
        directory = preprocessing_directory(selected)
    pose = directory / 'pose_30fps.npz'
    if not pose.is_file():
        raise ValueError(f'전처리 완료 좌표가 없습니다: {pose}. 원시 추출 자료나 중단된 실행 결과는 바로 분석할 수 없습니다.')
    events = table_path(directory,'s3_events.csv')
    selection = table_path(directory,'s1_selection.csv')
    if not READER_PATH.is_file():
        raise ValueError(f'좌표 읽기 코드가 없습니다: {READER_PATH}')

    # 과거 선별표에는 pitcher 열이 없어 manifest를 보조 식별 정보로 사용합니다.
    event_ids = {r['video_id'] for r in read_rows(events)}
    identified = set()
    for source in [selection, directory/'input_manifest.csv',directory/'manifest.csv',directory/'tables/manifest.csv']:
        if not source.is_file():
            continue
        rows = [r for r in read_rows(source) if r.get('video_id') in event_ids]
        names = {r.get('pitcher','').strip() for r in rows} - {''}
        identified.update(names)
    if len(identified) > 1:
        raise ValueError('여러 투수의 이벤트가 한 결과 폴더에 섞여 있습니다. 투수별 전처리 결과를 지정하세요.')
    known = next(iter(identified),None)
    if requested is not None and known != requested:
        raise ValueError(f'요청한 투수를 결과 메타정보에서 확인할 수 없습니다. 요청: {requested}, 확인된 투수: {known}')
    dtw_path = dtw_summary = None
    if require_dtw:
        dtw_path = directory/'dtw/s5_dtw_path.npz'
        dtw_summary = directory/'dtw/s5_dtw_summary.csv'
        for path in [dtw_path,dtw_summary]:
            if not path.is_file():
                raise ValueError(f'DTW 비교에 필요한 결과가 없습니다: {path}')
    return AnalysisInput(directory,pose,events,selection,READER_PATH,known,dtw_path,dtw_summary)


DEFAULT_ANALYSIS_CONFIG = Path(__file__).with_name('analysis_settings.json')


def load_analysis_settings(path=None):
    """분석 설정을 검사합니다. 부족한 조건을 임의로 채우지 않습니다."""
    path = DEFAULT_ANALYSIS_CONFIG if path is None else Path(path).expanduser().resolve()
    try:
        settings = json.loads(path.read_text(encoding='utf-8-sig'))
    except (ValueError,OSError) as exc:
        raise ValueError(f'분석 설정을 읽을 수 없습니다: {path}: {exc}') from exc
    expected = {'version','description','pitcher','analysis_set','pitch_types','seasons','seed','single_pitch_id','examples','dtw'}
    if not isinstance(settings,dict) or set(settings) != expected:
        raise ValueError('분석 설정 항목이 누락됐거나 알 수 없는 항목이 있습니다. 기본 설정 파일의 항목을 확인하세요.')
    if type(settings['version']) is not int or settings['version'] != 1 or not isinstance(settings['description'],str):
        raise ValueError('version은 정수 1, description은 문자열이어야 합니다.')
    for key in ['pitcher','single_pitch_id']:
        value = settings[key]
        if value is not None and (not isinstance(value,str) or not value.strip() or value != value.strip()):
            raise ValueError(f'{key}는 비어 있지 않은 문자열 또는 null이어야 합니다.')
    if not isinstance(settings['analysis_set'],str) or not settings['analysis_set'].strip() or settings['analysis_set'] != settings['analysis_set'].strip() or settings['analysis_set'] == 'excluded':
        raise ValueError('analysis_set에 분석할 세트 이름을 지정하세요. excluded는 분석 대상으로 지정할 수 없습니다.')
    for key in ['pitch_types','seasons']:
        values = settings[key]
        if values is None:
            continue
        if not isinstance(values,list) or not values:
            raise ValueError(f'{key}는 비어 있지 않은 목록 또는 null이어야 합니다.')
        if key == 'pitch_types' and any(not isinstance(v,str) or not v or v != v.strip() or v != v.upper() for v in values):
            raise ValueError('pitch_types는 FF, SI 같은 대문자 코드 목록이어야 합니다.')
        if key == 'seasons' and any(type(v) is not int or not 1900 <= v <= 2100 for v in values):
            raise ValueError('seasons는 연도 정수 목록이어야 합니다.')
        if len(set(values)) != len(values):
            raise ValueError(f'{key}에 중복된 값이 있습니다.')
    if type(settings['seed']) is not int or settings['seed'] < 0:
        raise ValueError('seed는 0 이상의 정수여야 합니다.')
    examples,dtw = settings['examples'],settings['dtw']
    if not isinstance(examples,dict) or set(examples) != {'per_season','distinct_dates','exclude_single_pitch'}:
        raise ValueError('examples 항목은 per_season, distinct_dates, exclude_single_pitch를 지정해야 합니다.')
    if not isinstance(dtw,dict) or set(dtw) != {'per_season'}:
        raise ValueError('dtw 항목에는 per_season을 지정해야 합니다.')
    for name,group in [('examples',examples),('dtw',dtw)]:
        if type(group['per_season']) is not int or group['per_season'] < 1:
            raise ValueError(f'{name}.per_season은 1 이상의 정수여야 합니다.')
    for key in ['distinct_dates','exclude_single_pitch']:
        if type(examples[key]) is not bool:
            raise ValueError(f'examples.{key}는 true 또는 false여야 합니다.')
    return settings


def filter_analysis_rows(rows, settings):
    """세트·구종·시즌 조건을 모두 만족하는 행만 선택합니다. 품질 판정은 변경하지 않습니다."""
    selected = []
    for row in rows:
        if not {'analysis_set','pitch','season','video_id'} <= row.keys():
            raise ValueError('분석 표에 video_id, analysis_set, pitch, season 열이 필요합니다.')
        if row['analysis_set'] != settings['analysis_set']:
            continue
        if settings['pitch_types'] is not None and row['pitch'] not in settings['pitch_types']:
            continue
        if settings['seasons'] is not None and str(row['season']) not in {str(s) for s in settings['seasons']}:
            continue
        selected.append(row)
    if len({r['video_id'] for r in selected}) != len(selected):
        raise ValueError('선택된 분석 표에 투구 ID가 중복됐습니다.')
    return selected


def require_analysis_count(stage, current, requested, unit='개'):
    """요청한 표본·계산 수량이 없으면 안내만 출력하고 중단합니다."""
    if current >= requested:
        return
    import sys
    print(f'\n[분석 자료 부족] {stage}: 현재 {current}{unit} / 요청·계산에 필요한 수량 {requested}{unit}',file=sys.stderr)
    print('조건을 자동으로 바꾸지 않고 중단합니다. 설정과 자료를 확인하세요.',file=sys.stderr)
    raise SystemExit(4)


def configured_seasons(rows, settings):
    """명시한 시즌 순서를 유지하며, null이면 선택된 자료의 시즌을 오름차순으로 사용합니다."""
    if settings['seasons'] is not None:
        return [str(s) for s in settings['seasons']]
    return sorted({str(r['season']) for r in rows},key=int)


def valid_event_rows(events):
    """여러 투구 예시에 적용하던 기존 이벤트 품질·순서 조건입니다."""
    selected = []
    for e in events:
        if e['fail'].strip() or not all(e[f].lower() == 'true' for f in ['step3_target','ok_onset_pkh','ok_pkh_fs','ok_fs_br']):
            continue
        try:
            indices = [int(float(e[n+'_idx'])) for n in ['onset','pkh','fs','br']]
        except (ValueError,TypeError):
            continue
        if all(a < b for a,b in zip(indices[:-1],indices[1:])):
            selected.append(e)
    return selected


def select_single_pitch(events, pose_ids, settings):
    """명시한 ID를 선택하거나, null이면 기존 이벤트 기준 통과 표본의 ID 정렬상 첫 투구를 선택합니다."""
    eligible = [r for r in filter_analysis_rows(events,settings) if r['video_id'] in pose_ids]
    pitch = settings['single_pitch_id']
    if pitch is not None:
        matches = [r for r in eligible if r['video_id'] == pitch]
        if len(matches) != 1:
            raise ValueError(f'single_pitch_id={pitch}가 선택 조건과 좌표 자료에 없습니다. 다른 선수의 ID로 바꾸거나 null을 지정하세요.')
        return matches[0]
    eligible = valid_event_rows(eligible)
    require_analysis_count('단일 투구 예시의 이벤트 품질 통과 후보',len(eligible),1)
    return sorted(eligible,key=lambda r:r['video_id'])[0]


def select_example_pitches(events, metadata, pose_ids, settings):
    """시드·시즌별 개수·날짜 중복 조건으로 예시를 선택합니다. 부족하면 축소 추출하지 않습니다."""
    import numpy as np
    candidates = filter_analysis_rows(events,settings)
    blocked = select_single_pitch(events,pose_ids,settings)['video_id'] if settings['examples']['exclude_single_pitch'] else None
    used_dates = set()
    if blocked is not None:
        if blocked not in metadata:
            raise ValueError('제외할 단일 투구 ID가 선별표에 없습니다. single_pitch_id 또는 exclude_single_pitch 설정을 확인하세요.')
        if settings['examples']['distinct_dates']:
            used_dates.add(metadata[blocked]['date'])
    eligible = valid_event_rows([r for r in candidates if r['video_id'] != blocked and r['video_id'] in pose_ids])
    seasons = configured_seasons(candidates,settings)
    require_analysis_count('여러 투구 예시의 분석 시즌',len(seasons),1,'개 시즌')
    rng = np.random.default_rng(settings['seed'])
    selected = []
    for season in seasons:
        pool = sorted([e for e in eligible if str(e['season']) == season],key=lambda e:e['video_id'])
        chosen = []
        for index in rng.permutation(len(pool)):
            e = pool[int(index)]
            if e['video_id'] not in metadata:
                raise ValueError(f"선별표에 예시 투구가 없습니다: {e['video_id']}")
            date = metadata[e['video_id']]['date']
            if settings['examples']['distinct_dates'] and date in used_dates:
                continue
            chosen.append(e)
            used_dates.add(date)
            if len(chosen) == settings['examples']['per_season']:
                break
        require_analysis_count(f'{season}년 여러 투구 예시 (날짜 조건 적용 후)',len(chosen),settings['examples']['per_season'])
        selected.extend(chosen)
    return selected


def select_dtw_pitches(summary, settings):
    """기존 DTW 통과 표본에서 시즌별 지정 개수를 추출합니다."""
    import numpy as np
    candidates = filter_analysis_rows(summary,settings)
    eligible = [r for r in candidates if r['dtw_ok'].lower() == 'true']
    seasons = configured_seasons(candidates,settings)
    require_analysis_count('DTW 비교의 분석 시즌',len(seasons),1,'개 시즌')
    rng = np.random.default_rng(settings['seed'])
    selected = []
    for season in seasons:
        pool = sorted([r for r in eligible if str(r['season']) == season],key=lambda r:r['video_id'])
        require_analysis_count(f'{season}년 DTW 통과 투구',len(pool),settings['dtw']['per_season'])
        selected.extend(pool[int(i)] for i in rng.choice(len(pool),settings['dtw']['per_season'],replace=False))
    return eligible,selected


def cohort_label(inputs, rows):
    """설정 파일의 설명 대신 실제 선택된 선수·시즌·구종으로 그림에 표시할 문구를 만듭니다."""
    pitcher = inputs.pitcher or 'Pitcher not recorded'
    seasons = ', '.join(sorted({str(r['season']) for r in rows},key=int))
    pitches = ', '.join(sorted({r['pitch'] for r in rows}))
    return f'{pitcher} | {seasons} | {pitches}'


def parse_analysis_inputs(description, require_dtw=False, choose_analysis=False):
    """네 분석 코드에서 공통 입력 옵션과 분석 설정을 읽습니다."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data-dir',type=Path,default=DEFAULT_DATA,help='data/preprocessed 아래 분석할 자료 폴더 (기본: 기존 Cole 완료본)')
    parser.add_argument('--pitcher',help='여러 투수 결과에서 선택할 선수명. 목록의 표기와 정확히 일치해야 합니다.')
    parser.add_argument('--config',type=Path,help='분석용 JSON 설정 (기본: 분석 코드 옆 analysis_settings.json)')
    parser.add_argument('--output-dir',type=Path,required=True,help='analysis 아래 새 결과 폴더 (예: analysis/선수_조건_버전)')
    if choose_analysis:
        parser.add_argument('--analysis',choices=['all','single','examples','quality','dtw'],default='all',help='실행할 분석')
        parser.add_argument('--dry-run',action='store_true',help='실행 계획만 표시')
    args = parser.parse_args()
    try:
        args.settings = load_analysis_settings(args.config)
        pitcher = args.pitcher if args.pitcher is not None else args.settings['pitcher']
        inputs = resolve_analysis_input(args.data_dir,pitcher,require_dtw or (choose_analysis and args.analysis in ['all','dtw']))
    except (ValueError,OSError) as exc:
        parser.exit(2,f'분석 입력 확인 실패: {exc}\n')
    return args,inputs


ANALYSIS_TASKS = {
    'single': ('plot_single_pitch_angles.py', ['figures/single_pitch_2d_angles.png','tables/single_pitch_angles.csv']),
    'examples': ('plot_few_pitch_angles.py', ['figures/example_pitch_angles.png','tables/example_pitch_sample.csv','tables/example_pitch_angles.csv']),
    'quality': ('summarize_angle_quality.py', ['figures/all_pitch_angle_quality.png','tables/angle_quality_cohort.csv',
        'tables/angle_quality_by_pitch.csv','tables/angle_quality_summary.csv','tables/angle_quality_sampling.csv',
        'tables/angle_quality_review_candidates.csv','tables/angle_quality_metadata.json']),
    'dtw': ('plot_angle_dtw_comparison.py', ['figures/angle_dtw_before_after.png','tables/angle_dtw_comparison_sample.csv']),
}


def load_saved_dtw(path):
    """저장된 경로의 실제 길이·기준 이벤트를 읽고 배열 형식과 순서를 검사합니다."""
    import numpy as np
    with np.load(path,allow_pickle=False) as stored:
        needed={'video_id','path','ref_id','event_names','ref_events'}
        if not needed <= set(stored.files):
            raise ValueError('저장된 DTW 파일의 필수 정보가 부족합니다.')
        ids=stored['video_id'].astype(str)
        paths=stored['path']
        names=stored['event_names'].astype(str)
        positions=stored['ref_events']
        if ids.ndim!=1 or len(ids)==0 or len(set(ids))!=len(ids):
            raise ValueError('DTW 투구 ID가 비었거나 중복됐습니다.')
        if paths.ndim!=2 or paths.shape[0]!=len(ids) or paths.shape[1]<2 or not np.issubdtype(paths.dtype,np.integer):
            raise ValueError('DTW 경로는 투구 수 × 기준 프레임 수의 정수 배열이어야 합니다.')
        if np.any(paths<0) or np.any(np.diff(paths.astype(np.int64),axis=1)<0):
            raise ValueError('DTW 경로에 음수 또는 역방향 인덱스가 있습니다.')
        nref=paths.shape[1]
        if names.ndim!=1 or positions.shape!=names.shape or len(set(names))!=len(names) or not np.issubdtype(positions.dtype,np.integer):
            raise ValueError('DTW 기준 이벤트 배열 형식이 잘못됐습니다.')
        events=dict(zip(names.tolist(),positions.astype(int).tolist()))
        required=['onset','pkh','fs','br']
        if not set(required)<=set(events) or any(not 0<=events[e]<nref for e in required):
            raise ValueError('기준 이벤트가 없거나 기준 프레임 범위 밖에 있습니다.')
        if not all(events[a]<events[b] for a,b in zip(required[:-1],required[1:])):
            raise ValueError('DTW 기준 이벤트 순서가 올바르지 않습니다.')
        ref_id=str(stored['ref_id'].item())
        if ref_id not in set(ids):
            raise ValueError('기준 투구 ID가 저장된 DTW 목록에 없습니다.')
        return dict(zip(ids.tolist(),paths.astype(np.int64))),ref_id,events,nref


def output_identity(args, inputs):
    """다른 자료·설정·코드 버전의 결과가 같은 폴더에 섞이지 않게 실행 조건을 구성합니다."""
    import hashlib
    here=Path(__file__).resolve().parent
    sources=[inputs.pose,inputs.events,inputs.selection]
    for name in ['dtw/s5_dtw_path.npz','dtw/s5_dtw_summary.csv']:
        path=inputs.data_dir/name
        if path.is_file():sources.append(path)
    return {'data_dir':str(inputs.data_dir),'pitcher':inputs.pitcher,'analysis_settings':args.settings,
            'reader_sha256':hashlib.sha256(inputs.reader.read_bytes()).hexdigest(),
            'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            'analysis_code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(here.glob('*.py'))}}


def write_json_new(path, value):
    """이미 있는 파일을 덮어쓰지 않고 JSON을 저장합니다."""
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2)
        stream.write('\n')


def check_output_paths(directory, tasks):
    """요청 작업의 결과 중 하나라도 있으면 쓰기 전에 중단합니다."""
    for task in tasks:
        for relative in ANALYSIS_TASKS[task][1]:
            path=Path(directory)/relative
            if path.exists():raise ValueError(f'기존 결과를 덮어쓰지 않습니다: {path}. 새 저장 폴더를 지정하세요.')


def prepare_analysis_output(args, inputs, tasks):
    """분석별 PNG·표와 실행 조건을 저장할 폴더를 준비합니다."""
    directory=Path(args.output_dir).expanduser().resolve()
    if directory==inputs.data_dir or directory in inputs.data_dir.parents:
        raise ValueError('입력 자료 폴더 또는 그 상위 폴더를 분석 저장 폴더로 사용할 수 없습니다.')
    check_output_paths(directory,tasks)
    identity=output_identity(args,inputs)
    manifest=directory/'analysis_run.json'
    if directory.exists():
        if not directory.is_dir():raise ValueError('분석 저장 경로가 폴더가 아닙니다.')
        if manifest.is_file():
            if json.loads(manifest.read_text(encoding='utf-8'))!=identity:
                raise ValueError('기존 저장 폴더의 자료·조건·코드 버전이 다릅니다. 새 폴더를 지정하세요.')
        elif any(directory.iterdir()):
            raise ValueError('분석 저장 폴더는 새 폴더·빈 폴더 또는 같은 분석 조건의 전용 폴더여야 합니다.')
    directory.mkdir(parents=True,exist_ok=True)
    if not manifest.exists():write_json_new(manifest,identity)
    for name in ['figures','tables']:(directory/name).mkdir(exist_ok=True)
    return directory


def write_analysis_csv(directory, filename, rows):
    """계산한 값이나 선정 표본을 새 CSV에 기록합니다."""
    require_analysis_count(filename+' 저장 행',len(rows),1,'행')
    path=Path(directory)/'tables'/filename
    with path.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def save_png(figure, path):
    """PNG만 저장하고 기존 파일의 덮어쓰기를 방지합니다."""
    path=Path(path)
    if path.suffix.lower()!='.png':raise ValueError('그림은 PNG 형식으로만 저장합니다.')
    with path.open('xb') as stream:figure.savefig(stream,format='png',dpi=180,facecolor='white')


def run_analysis_main(main):
    """입력·저장 오류를 간단히 알립니다. 표본 부족의 종료 코드 4는 그대로 전달합니다."""
    import sys
    try:main()
    except (ValueError,OSError,AssertionError,KeyError) as exc:
        print(f'분석을 중단했습니다: {exc}',file=sys.stderr)
        raise SystemExit(2)
