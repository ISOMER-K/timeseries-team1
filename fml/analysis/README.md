# 분석 자료

## Cole 포심 RQ2 결과

**RQ3 인수인계** · [팀원용 요약](GerritCole_RQ2_location_followup_20261109/HANDOFF.md) · [AI·기술 인수인계](GerritCole_RQ2_location_followup_20261109/HANDOFF_AI.md) · [후기 구간 품질 판단](GerritCole_RQ2_location_followup_20261109/README.md#후기-구간-사용-판단)

| 비교 | 결과 문서 |
| --- | --- |
| 같은 세부 구역에 간 투구 쌍의 동작과 템포 | [무릎 각도](GerritCole_RQ2_pilot_20261109/README.md) · [팔꿈치·손목 거리·템포](GerritCole_RQ2_followup_20261109/README.md) · [타석 조건에 따른 템포](GerritCole_RQ2_context_20261109/README.md) |
| 구역별 편차와 방향 | [대표 궤적·좌우·상하](GerritCole_RQ2_secondary_20261109/README.md) · [13-zone 팔꿈치 편차](GerritCole_RQ2_elbow_zone_20261109/README.md) |
| 심판 판정별 비교 | [볼과 콜드 스트라이크](GerritCole_RQ2_ball_strike_20261109/README.md) |
| 기록된 위치의 안·밖과 템포 안정성 | [최신 결과, 그림, 표, 재실행 방법](GerritCole_RQ2_location_followup_20261109/README.md) |

각 결과 폴더의 `README.md`에서 표본, 분석 조건, 결과표와 PNG를 확인할 수 있습니다. 최신 후속 분석과 볼·스트라이크 비교에는 폴더별 실행 코드가 있고, 이전 비교는 [공통 RQ2 실행 코드](analyze_rq2.py)를 사용합니다.

재실행에는 팀 공유 드라이브의 Cole 비보정 전처리 전달본을 `data/preprocessed/GerritCole_v2_no_affine/`에 두고, 팀에서 공유한 `Gerrit_Cole_FF_split_v1.zip`의 분할 파일을 `data/splits/Gerrit_Cole_FF_split_v1/`에 둡니다. RQ2에 사용한 train manifest와 일부 RQ1 파생 입력은 이 브랜치에 포함되어 있습니다. Python에서 `numpy`, `matplotlib`이 필요하고, 공통 RQ2 실행 코드는 `pandas`도 사용합니다.

## 초기 관절 각도 시계열 탐색 분석

`data/preprocessed/`의 전처리 완료 자료를 읽어 개별 투구, 여러 투구 예시, 전체 품질 요약, 기존 DTW 정렬 전후를 확인합니다.
새 전처리·DTW 계산·평균 궤적·RMSE·RQ2 검정·RQ3 학습은 수행하지 않습니다.

## 실행

Python 환경에 `numpy`, `matplotlib`이 필요합니다. 분석에는 `pandas`나 `scipy`가 필요하지 않습니다.
아래 명령은 analysis 폴더에서 실행하는 예시입니다. 프로젝트 최상위에서는 코드 앞에 analysis/를 붙입니다.

```text
python run_analysis.py --data-dir "<전처리 완료 결과 폴더>" --output-dir "<새 분석 저장 폴더>" --analysis all
```

분석 설정을 따로 지정하려면 `--config "<설정 JSON>"`을 추가합니다.
`--analysis`는 `all`, `single`, `examples`, `quality`, `dtw` 중 선택합니다.
`--dry-run`을 추가하면 파일을 만들거나 좌표를 계산하지 않고 실행 계획만 표시합니다.

여러 투수의 전체 전처리 결과를 지정했다면 `--pitcher "Cole, Gerrit(R)"`처럼 한 명을 선택합니다.
`pitcher_runs.json`에 기록된 표기와 정확히 일치해야 합니다. 투수별 폴더를 직접 지정해도 됩니다.
여러 투수의 좌표를 한 그림에 합치는 기능은 이번 범위에 포함하지 않습니다.

각 분석 파일을 직접 실행할 수도 있으며, 이 경우에도 `--output-dir`를 반드시 지정해야 합니다.
기존처럼 인자 없이 실행해 원래 그림을 덮어쓰는 방식은 사용하지 않습니다.

## 입력

- `pose_30fps.npz`: 압축된 12개 관절의 전처리 좌표·시간·품질 마스크
- `s1_selection.csv`, `s3_events.csv`: 결과 폴더 바로 아래 또는 `tables/` 안
- DTW 비교에만 `dtw/s5_dtw_path.npz`, `dtw/s5_dtw_summary.csv` 추가 필요
- 좌표 읽기는 현재 프로젝트의 `preprocess/pose_io.py` 사용

코드 단계 번호를 바꿨지만 기존 결과 CSV 이름은 호환성을 위해 유지합니다.
원시 `keypoints/` 추출 자료나 전처리가 중단된 폴더는 바로 분석할 수 없습니다.

## 분석 조건

`analysis_settings.json`에서 세트·구종·시즌·시드·단일 투구 ID·시즌별 요청 개수를 지정합니다.
이는 전처리용 `../preprocess/analysis_config.json`과 별개입니다.
기본 설정은 기존 Cole·FF·2022/2023년 분석을 재현합니다.

다른 선수에는 분석 세트·구종·시즌뿐 아니라 기존 Cole의 `single_pitch_id`도 바꾸거나 `null`로 지정하세요.
`null`이면 기존 이벤트 품질 기준을 통과한 후보 중 ID 순서상 첫 투구를 사용합니다.
이는 계산 확인용 선택이며 대표 동작을 추정하는 방법은 아닙니다.
요청한 개수·날짜 조건이 부족하면 안내 후 중단하며, 자동 축소 추출이나 기준 완화는 하지 않습니다.

## 결과

```text
<새 분석 저장 폴더>/
├─ analysis_run.json                  # 입력·설정·원본 및 코드 해시
├─ analysis_settings_used.json        # 전체 실행에 사용한 설정 사본
├─ single.log / examples.log / quality.log / dtw.log
├─ figures/                          # PNG 4종
└─ tables/                           # 표본 목록·각도 값·품질 집계·메타정보
```

같은 자료·조건·코드 버전이면 기존 전용 폴더에 아직 실행하지 않은 다른 분석을 추가할 수 있습니다.
이미 해당 분석의 파일이 있거나 조건이 다르면 중단합니다. 기존 파일은 덮어쓰지 않습니다.
실패 전에 만들어진 일부 파일은 남을 수 있으며, 다시 실행하려면 새 폴더를 지정하세요.

그림은 `single_pitch_2d_angles.png`, `example_pitch_angles.png`,
`all_pitch_angle_quality.png`, `angle_dtw_before_after.png`로 저장합니다.
실제 선택된 선수·시즌·구종·표본 수를 표시합니다. 예시 개수에 따라 그림 행 수를 조정합니다.

## 해석과 검증 범위

실제 시간축은 투구 구간 시작 이후 초입니다. DTW 후 축은 저장된 기준 투구의 프레임 인덱스이며 실제 경과시간이 아닙니다.
기준 길이와 이벤트는 저장된 파일에서 읽으며 77프레임으로 고정하지 않습니다.
점선은 기준 투구 이벤트이므로 모든 투구의 실제 이벤트가 정확히 일치한다는 뜻이 아닙니다.
투수가 다르면 DTW 기준축도 다르며, 같은 인덱스를 같은 동작 시점으로 간주할 수 없습니다.

이 결과는 전처리된 2D 관절 특징의 탐색입니다. 높은 계산 가능 비율은 측정 정확도가 아니며,
정렬 후 겹침만으로 높은 동작 일관성을 입증하지 않습니다. 릴리스는 손목 속도로 추정한 시점입니다.

검증한 내용:

- 분석 테스트 34개 통과: 입력·조건·표본 선택·여러 기준축 길이·덮어쓰기 방지 등
- 기존 Cole 결과로 네 분석을 실제 실행해 PNG 4개 생성
- 품질 관련 표 5개와 DTW 표본 표 1개가 기존 값과 일치
- 단일 및 4개 예시의 각도·시간·프레임 번호가 기존 함수 계산과 일치
- 2023년만 선택하고 예시 1개·DTW 2개로 변경한 실행 완료
- 원본 좌표·기존 그림·표 보존

다른 선수의 실제 분석 완료는 아직 확인하지 않았습니다. 현재 별도로 확보된 4명 각 25개 원시 자료는
검토표 수량 조건에서 전처리가 중단됐으며, 완성된 다른 선수 결과가 준비되면 같은 실행 방식으로 확인해야 합니다.
마지막 소수 예시 그림의 문구·여백 조정 후 테스트 재실행은 하지 않았습니다. 계산 코드는 동일합니다.


## 자료 위치 정리

코드·설정·tests는 `analysis/` 바로 아래에 있고 `rq1/` 폴더는 제거했습니다.
`--data-dir`에는 `data/preprocessed/<자료명_버전>`을, `--output-dir`에는 `analysis/<대상_조건_버전>`을 지정합니다.
기본 입력은 기존 Cole 완료본 `data/preprocessed/GerritCole_30fps_v1`입니다.
프로젝트 루트를 입력한 경우 완료된 데이터셋이 하나면 찾지만, 여러 개면 사용할 자료를 명시해야 합니다.
추출 좌표인 `data/extracted`는 분석 완료 입력으로 취급하지 않습니다.

기존 proposal 그림·표·해시 메타정보는 `GerritCole_FF_2022_23_proposal/`에 내용 변경 없이 보관했습니다.
기존 해시 메타정보와 실행 로그에 남은 옛 경로는 과거 기록입니다.
