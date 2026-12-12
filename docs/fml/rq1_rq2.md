# FML RQ1·RQ2

FML에서는 투구 구종을 고정하고, 투구 동작의 변동성과 투구 위치의 관계를 분석했다. 초기 콜 분석과 이후 세 투수 후속 분석은 각각 당시 고정한 학습 경기 분할을 사용했다.

## 게릿 콜 분석과 방법 검증

- [기존 콜 RQ1 결과](../../analysis/GerritCole_RQ1_results_20261109/) · [투구 위치 RQ2](../../analysis/GerritCole_RQ2_location_followup_20261109/) · [볼·스트라이크 RQ2](../../analysis/GerritCole_RQ2_ball_strike_20261109/)
- [정렬과 이벤트 검증 코드](../../analysis/fml/cole_methods/)에는 학습 투구 점검, DBA 적합, 초기 기준 투구 민감도, 이벤트별 선형 정렬 비교, 수동 검수 준비, 구간 시간, 최종 궤적과 평활화 민감도가 포함된다.
- 재실행하려면 팀의 `GerritCole_v2_no_affine` 전처리 전달본과 `Gerrit_Cole_FF_split_v1` 경기 분할 폴더를 준비한다. `fit_train_dba.py --delivery-dir <전처리_폴더> --split-dir <분할_폴더> --output-dir <정렬_출력>`으로 정렬을 만들고, 그 출력을 `compare_event_dba.py --alignment-dir <정렬_출력> --output-dir <비교_출력>`에 전달한다. 후속 스크립트는 `python -X utf8 <스크립트> --help`에 입력이 명시돼 있다. 검증 결과의 주요 표는 [cole_methods/results](../../analysis/fml/cole_methods/results/)에 있다.
- 원본 영상의 이벤트 검수 이미지를 다시 만들려면 `prepare_video_event_review.py`에 팀의 원본 클립과 좌표 ZIP, 검수 목록을 전달하고 `python -m pip install av`로 PyAV를 설치한다.

## 콜·오타니·다르빗슈 후속 분석

[후속 분석 코드](../../analysis/fml/three_pitcher_followup/analyze_three_pitchers.py) · [결과 CSV](../../analysis/fml/three_pitcher_followup/results/) · [고정 게임 및 투구 목록의 출처](https://github.com/jhkim23/timeseries-team1/commit/ff6a1f8310b33ccc44300b7186da65255e22f401)

포심 학습 투구를 대상으로 세 투수 모두에서 앞발 착지 이후 팔꿈치 각도의 투구 간 퍼짐이 커졌다. 같은 경기 안의 같은 존·다른 존 투구 쌍을 비교한 결과, 팔꿈치 궤적·손목–골반 거리·실제 PKH–FS 소요 시간은 어느 투수에서도 Holm 보정 후 유의하지 않았다. 자동 검출한 착지 이벤트의 품질 차이가 있어 착지 이후 결과는 탐색적으로 해석했다.

팀이 공유한 FML 전처리 전달본을 아래처럼 배치한다. `<FML-project>`는 배치할 프로젝트의 루트다. 각 입력 폴더는 원래 `data/runs/`, `data/labels/` 및 `preprocessing/` 구조를 사용한다.

```text
<FML-project>/data/preprocessed/
  GerritCole_v2_no_affine/
  TimeSeriesProject_ohtani/
  TimeSeriesProject_darvish/
```

Python 가상환경에 `numpy`, `pandas`, `scipy`, `matplotlib`, `pyyaml`, `pillow`를 설치한다. 아래 예시는 네 단계 모두 같은 작업 폴더를 사용한다. `--fetch`는 공식 MLB 경기 기록과 Statcast 라벨을 내려받는다. 기존 조회 결과를 재사용할 때는 작업 폴더의 `inputs/official_train_games/`, `inputs/statcast/`에 넣고 실행한다.

```powershell
$script = 'analysis/fml/three_pitcher_followup/analyze_three_pitchers.py'
$project = 'path/to/FML-project'
$work = 'path/to/fml-replay'
python -X utf8 $script --project-root $project --output $work --stage audit --fetch
python -X utf8 $script --project-root $project --output $work --stage labels --fetch
python -X utf8 $script --project-root $project --output $work --stage profiles
python -X utf8 $script --project-root $project --output $work --stage summarize
```
