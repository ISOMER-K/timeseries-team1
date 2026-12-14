"""네 가지 기존 분석을 한 곳에서 실행합니다. 새 전처리·DTW·RMSE는 계산하지 않습니다.

예: python run_analysis.py --data-dir <전처리 결과> --output-dir <새 분석 폴더> --analysis all
계획만 확인하려면 --dry-run을 추가합니다. 조건은 --config, 투수는 --pitcher로 지정합니다.
"""
from pathlib import Path
import importlib.util
import json
import subprocess
import sys
from analysis_input import (parse_analysis_inputs,ANALYSIS_TASKS,prepare_analysis_output,
                           check_output_paths,write_json_new,run_analysis_main)


def main():
    args,inputs=parse_analysis_inputs(__doc__,choose_analysis=True)
    tasks=list(ANALYSIS_TASKS) if args.analysis=='all' else [args.analysis]
    directory=Path(args.output_dir).expanduser().resolve()
    check_output_paths(directory,tasks)
    here=Path(__file__).resolve().parent
    snapshot=directory/'analysis_settings_used.json'
    commands=[]
    for task in tasks:
        command=[sys.executable,'-B',str(here/ANALYSIS_TASKS[task][0]),'--data-dir',str(inputs.data_dir),
                 '--config',str(snapshot),'--output-dir',str(directory)]
        if inputs.pitcher:command.extend(['--pitcher',inputs.pitcher])
        commands.append((task,command))
    print(f'투수: {inputs.pitcher} | 분석 세트: {args.settings["analysis_set"]}\n저장 폴더: {directory}',flush=True)
    for task,command in commands:print(f'{task}: {subprocess.list2cmdline(command)}',flush=True)
    if args.dry_run:
        print('실행 계획만 확인했습니다. 좌표 계산·그림 생성·폴더 생성은 하지 않았습니다.')
        return
    missing=[name for name in ['numpy','matplotlib'] if importlib.util.find_spec(name) is None]
    if missing:raise ValueError('현재 Python 환경에 필요한 패키지가 없습니다: '+', '.join(missing))
    prepare_analysis_output(args,inputs,tasks)
    if snapshot.exists():
        if json.loads(snapshot.read_text(encoding='utf-8'))!=args.settings:raise ValueError('기존 설정 사본이 현재 설정과 다릅니다.')
    else:write_json_new(snapshot,args.settings)
    for task,command in commands:
        log=directory/(task+'.log')
        if log.exists():raise ValueError(f'기존 실행 로그가 있습니다: {log}')
        print(f'실행: {task}',flush=True)
        with log.open('x',encoding='utf-8') as stream:
            result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=False,shell=False)
        if result.returncode:
            print(f'{task} 분석이 중단됐습니다 (종료 코드 {result.returncode}). 로그: {log}',file=sys.stderr)
            raise SystemExit(result.returncode)
    print(f'분석 완료: {directory}',flush=True)


if __name__=='__main__':run_analysis_main(main)
