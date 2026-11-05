# 투구 포즈 전처리

영상에서 추출한 관절 좌표와 품질 정보를 입력받아, 표본 선별·좌표 정제·이벤트 검출·좌표 정규화·DTW 시간 정렬을 수행합니다. 영상 다운로드와 관절 좌표 추출은 이 파이프라인의 범위에 포함하지 않습니다.
현재 연구 설계에서 추가로 필요한 원본 보존·feature engineering·pre-release용 정렬 작업은 [설계 요약](../docs/project_design.md)과 [AI handoff](../docs/AI_HANDOFF_project_design.md)에 정리했습니다. 아래의 단계 설명은 **현재 구현된 코드**를 기준으로 합니다. **코드와 합의된 연구 원칙이 다르면 그 차이를 확인하고 원칙 충족을 목표로 구현·검증하세요.** 현재 코드를 실행했다는 사실만으로 Stage 0이나 RQ3 입력 요건을 충족했다고 표시하지 마세요. Affine·DTW 기준·품질 cutoff 같은 열린 선택은 실제 데이터로 비교해 결정하고, 원칙 자체를 바꿔야 한다면 비교 결과와 이유를 기록해 팀과 결정합니다. 담당 순서는 [팀 작업 체크리스트](../docs/team_execution_checklist.md)를 참고하세요.

## 1. 폴더 구조와 자료 위치

```text
TS_project/
├─ data/
│  ├─ extracted/<자료명_버전>/     # 추출 담당자에게 받은 manifest와 투구별 NPZ
│  └─ preprocessed/<자료명_버전>/  # 전처리 좌표·이벤트·품질 표·정렬 경로
├─ preprocess/                   # 전처리 코드·설정·검증용 테스트
└─ analysis/                     # 분석 코드와 분석별 그림·표
```

새로 받은 추출 자료는 `data/extracted/`에 원래 구조대로 보관합니다. 전처리 결과는 `data/preprocessed/`의 새 자료 폴더에 저장합니다. 전처리 점검 그림은 해당 결과의 `figures/`, 분석 그림은 `analysis/<분석명>/figures/`에서 관리합니다.

## 2. 코드 파일의 역할과 처리 순서

전체 실행의 진입점은 `run_pipeline.py`입니다. 여러 투수가 들어 있으면 `pitcher`별로 자료를 나누어 각 투수를 독립 처리합니다. 개별 단계 파일에는 한 투수의 자료를 전달합니다.

| 순서 | 파일·명령 | 역할 | 주요 결과 |
|---|---|---|---|
| 1 | `selection.py triage` | 다리·팔 동작과 추적 상태로 1차 분류 | `tables/work/triage.csv` |
| 2 | `preliminary_events.py` | 원시 좌표에서 선별용 예비 이벤트와 소요 시간 계산 | `tables/work/events_v0.csv` |
| 3 | `selection.py metrics` | 투수 박스·관절 신뢰도·하체 잘림 등 품질 지표 계산 | `tables/work/s1_metrics.csv` |
| 4 | `selection.py build` | 지표·예비 이벤트 결합 및 날짜 내 구도 편차 계산 | `tables/work/s1_work.csv` |
| 5 | `selection.py select` | 제외 기준 적용, 검토 대상 기록, 분석 세트 배정 | `tables/s1_selection.csv` 등 |
| 6 | `s2_clean.py` | 좌표 정제·짧은 결측 보간·평활화·30fps 통일 | `clean/`, `tables/s2_summary.csv` |
| 7 | `s3_events.py` | 정제된 좌표에서 이벤트와 구간 품질 계산 | `tables/s3_events.csv`, `tables/s3_interval_ranges.csv` |
| 8 | `s4_normalize.py` | 골반 원점·몸통 길이 정규화 및 경기 간 보정 후보 평가 | `norm/`, `tables/s4_*.csv`, `tables/s4_method_choice.json` |
| 9 | `pose_io.py pack` | 좌표·시간·품질 마스크 압축 저장 | `pose_30fps.npz` |
| 10 | `s5_dtw.py` | 투구 간 DTW 시간 대응 경로 계산 | `dtw/s5_dtw_*.csv`, `dtw/s5_dtw_*.npz` |

보조 파일:

- `input_data.py`: manifest와 원시 NPZ의 경로·필수 정보·배열 구조 검사, 추가 메타정보 보존, 표본 수 확인, 결과 표 위치 확인.
- `analysis_config.json`: 구종·시즌·FPS에 따른 분석 세트 배정 조건.
- `tests/`: 입력 검사·설정·실행 순서·투수 분리·출력 경로·표본 부족 처리 검증. 일반 실행에서는 직접 사용하지 않습니다.

**3단계 이벤트 결과는 `s3_…`, 4단계 정규화 결과는 `s4_…`로 저장합니다.** 이벤트 표의 `step3_target`은 이벤트 검출·구간 품질 조건을 통과해 정규화에 사용할 대상인지 나타냅니다.

## 3. 입력 자료

```text
data/extracted/<자료명_버전>/
├─ manifest.csv 또는 clip_manifest.csv
└─ keypoints/
   ├─ <video_id>.npz
   └─ ...
```

- 입력은 자료 폴더 또는 사용할 manifest CSV의 경로입니다. 두 종류 CSV가 함께 있으면 파일을 직접 지정합니다.
- 기본 필수 열은 `video_id`, `pitcher`, `date`, `pitch`, `fps`, `status`, `keypoint_file`입니다. 각 처리 단계는 필요한 품질 메타정보도 검사합니다.
- `keypoint_file`의 상대 경로는 manifest가 있는 폴더를 기준으로 해석합니다. NPZ 위치는 이 값과 일치해야 합니다.
- 원시 NPZ는 COCO 17관절 좌표·신뢰도·타임스탬프·원본 프레임 번호 및 관련 품질 정보를 담습니다. 주요 키는 `keypoints_xy`, `keypoint_scores`, `timestamps_sec`, `frame_indices`, `keypoint_names` 등입니다.
- 선수명과 투구 방향 정보가 필요하며 **우투수만 지원**합니다. 좌투수·미확인·서로 충돌하는 방향 정보는 입력 오류로 처리합니다. 같은 선수의 `pitcher` 표기는 통일합니다.
- 입력의 추가 메타 열과 NPZ 필드는 읽기 단계에서 보존합니다. 누락된 선택 품질 정보를 임의로 0으로 채우지 않습니다.

추출 자료의 투구별 NPZ와 처리 결과인 `pose_30fps.npz`는 내부 구조가 다릅니다. 처리 결과만으로 원시 입력 전처리를 처음부터 실행할 수는 없습니다. 현 압축본은 정제 후 약 30fps timestamp·frame index와 정규화된 12관절 `A`를 담지만, 원본 full-FPS 17관절과 투구별 `A_uncal`은 담지 않습니다. `norm/<video_id>.npz`에는 `A`와 `A_uncal`이 모두 있습니다. 후속 작업에서 원본 시계열과 정렬 대응을 함께 추적·복원할 수 있게 보완해야 합니다.

## 4. 실행 방법

프로젝트 최상위 폴더에서 실행합니다. Python 환경에 `numpy`, `pandas`, `scipy`가 필요합니다.

실행 계획 확인:

```text
python preprocess/run_pipeline.py data/extracted/<자료명_버전> data/preprocessed/<새결과명_버전> --dry-run
```

실제 전처리:

```text
python preprocess/run_pipeline.py data/extracted/<자료명_버전> data/preprocessed/<새결과명_버전>
```

설정 파일 지정:

```text
python preprocess/run_pipeline.py data/extracted/<자료명_버전> data/preprocessed/<새결과명_버전> --config preprocess/analysis_config.json
```

`--dry-run`은 manifest 메타정보와 경로를 확인하고 투수별 실행 계획을 표시합니다. NPZ 좌표 처리나 결과 폴더 생성은 하지 않습니다. 실제 실행에는 **새 폴더 또는 빈 폴더**를 지정해야 하며, 결과가 있는 폴더는 덮어쓰지 않습니다. 단계가 실패하면 전체 실행을 중단하며, 앞 단계의 중간 파일은 남을 수 있습니다.

입력 좌표 구조만 확인하려면:

```text
python preprocess/input_data.py data/extracted/<자료명_버전> --check-poses
```

## 5. 분석 세트 설정

`analysis_config.json`의 `analysis_sets`를 위에서부터 확인해 처음 맞는 세트에 배정합니다.

| 항목 | 의미 |
|---|---|
| `name` | 분석 세트 이름 |
| `pitch_types` | 구종 코드 목록. 예: `["FF"]`. `null`이면 제한 없음 |
| `seasons` | 시즌 목록. 예: `[2022, 2023]`. `null`이면 제한 없음 |
| `fps_group` | `high`: 45fps 초과, `low`: 45fps 이하, `any`: 제한 없음 |

품질 기준을 통과했지만 어느 세트에도 해당하지 않으면 `other`, 제외 대상은 `excluded`입니다. 이 설정은 분석 세트 배정용이며 전체 입력의 구종·시즌을 일괄 제거하는 필터가 아닙니다. 실제 사용한 설정은 결과의 `tables/analysis_config_used.json`에 저장합니다.

완료된 자료에서 시각화할 표본을 선택하는 `analysis/analysis_settings.json`과는 별개의 설정입니다.

## 6. 단계별 처리와 해석

- **좌표 정제:** 약 60fps 입력을 한 프레임씩 건너뛰어 약 30fps로 맞추는 방식입니다. 임의 FPS의 범용 재표본화는 지원하지 않습니다. 신뢰도가 낮거나 튀는 좌표를 결측으로 표시하고 짧은 공백만 보간한 뒤 유효 구간을 평활화합니다. `valid`, `interpolated`, `removed_reason`, `frame_keep` 등 품질 정보를 저장합니다.
- **이벤트:** PKH는 골반 기준 왼무릎 최고점, Onset은 PKH 이전 무릎 높이 변화, FS는 왼발목 위치·감속으로 추정합니다. BR은 PKH 후 0.5~1.3초 구간에서 오른손목 속도가 최대인 시점이며, 실제 공 이탈을 직접 검출한 값은 아닙니다. 예비 이벤트는 표본 선별용이고, 정제 후 이벤트는 분석 구간과 정규화에 사용합니다.
- **정규화:** 어깨~발목의 12관절을 사용합니다. PKH 시점 골반 중심을 고정 원점으로 삼고 몸통 길이로 나누며, y축은 위쪽이 양수가 됩니다. 경기 간 아핀 보정 후보와 보정 없음의 평가·선택도 포함하므로, 결과의 `s4_method_choice.json`을 확인해야 합니다. 원점·크기 정규화 자체가 카메라 각도 보정은 아닙니다.
- **압축·읽기:** `pose_io.py`의 `pack_pose()`는 좌표를 몸통 길이의 0.001 단위로 양자화해 저장합니다. `load_pose()`는 좌표·시간·품질 정보를 복원하고, `unpack` 명령은 투구별 NPZ로 풉니다. `dtw_aligned()`는 저장된 경로를 적용하며 새 DTW를 계산하지 않습니다. 원시 17관절과 결과 12관절의 인덱스는 구분해야 합니다.
- **DTW:** 조건을 만족한 기준 투구에 대해 12관절 x·y 좌표로 대응 경로를 계산합니다. 기준 길이는 자료마다 달라집니다. 정렬 축은 실제 경과시간이 아니므로 소요 시간은 이벤트 표와 타임스탬프에서 확인합니다. `path[k]`와 timestamp를 연결한 time map은 실제 timing feature의 후보입니다. 현재 DTW는 전체 `frame_keep`에서 path를 찾으므로 BR* 이후 frame이 들어갈 수 있으며, pre-release 예측용 입력에는 별도 정렬이 필요합니다. 정렬 후 겹침은 정렬의 영향도 받으므로 일관성의 정도를 해석할 때 함께 고려합니다.

## 7. 결과 구조

한 투수의 결과:

```text
data/preprocessed/<결과명_버전>/
├─ clean/                 # 정제 좌표와 품질 마스크
├─ norm/                  # 정규화 좌표
├─ pose_30fps.npz          # 압축된 투구별 좌표·시간·품질 정보
├─ tables/
│  ├─ work/               # 선별 중간 표
│  ├─ analysis_config_used.json
│  └─ 단계별 CSV·요약 JSON
├─ figures/               # 전처리 점검 PNG 보관 위치
└─ dtw/                   # 정렬 요약·경로·정렬 좌표
```

전체 실행은 `figures/`를 마련하지만 점검 PNG를 자동 생성하지는 않습니다.

여러 투수의 결과는 최상위 `pitcher_runs.json`에 선수명·표본 수·폴더 대응을 기록하고, `by_pitcher/pitcher_<이름해시>/`마다 위 결과 구조와 `input_manifest.csv`를 저장합니다. 분할 manifest는 같은 원시 NPZ를 참조합니다. 각 투수의 DTW는 독립 기준이므로 서로 다른 투수의 같은 기준 프레임 번호가 같은 시점이라는 의미는 아닙니다.

## 8. 실행 조건과 확인 사항

- 검토표는 유지 투구 중 추가 품질 표시가 있는 그룹과 없는 그룹 각각 20개를 요구합니다. 정규화 평가에는 경기당 유효 평가 투구 3개 이상인 경기 5개 이상 등 단계별 수량 조건이 있습니다. 이는 코드의 실행 조건이며 연구의 통계적 최소 표본 수를 뜻하지 않습니다.
- 표본이 부족하면 현재·필요 개수를 표시하고 종료 코드 4로 중단합니다. 표본 수 축소·기준 완화·다음 투수로 자동 진행은 하지 않습니다.
- **현재 코드의** 경기 구분은 투수별 날짜 기준이며 같은 날짜의 여러 경기를 구분하지 않습니다. 팀이 보고한 새 추출본에는 `game_pk`가 있으므로, [현재 연구 설계](../docs/AI_HANDOFF_project_design.md)는 검증된 `game_pk`를 우선 사용합니다. 새 자료에 적용하기 전 선별·scale fallback·affine 등 날짜 grouping을 쓰는 단계를 점검해야 합니다. 일부 영상 품질 지표는 영상 높이 720픽셀을 전제하므로 실제 전달본의 `width`·`height`도 확인합니다.
- 같은 투수 내 구종·시즌별로 DTW 기준을 따로 구성하지 않습니다. 새로운 자료에서는 이벤트·정규화·정렬 결과의 적절성을 점검해야 합니다.
- 과거 투수별 25개 추출 자료의 전체 전처리는 검토표 수량 조건에서 중단됐습니다. 현재 checkout에는 추출 예시 100개와 기존 Cole 완료본이 있지만 서로 다른 입력입니다. 새 약 3,000개 포심 코호트의 표본 수·구조·처리 완료 여부는 아직 확인되지 않았습니다.

관련 안내: [자료 관리](../data/README.md) · [분석 실행](../analysis/README.md)
