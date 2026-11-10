# 투구 동작 시계열 프로젝트

코드와 데이터를 처리 단계별로 구분합니다. 명령 예시는 프로젝트 최상위 폴더 기준입니다.

```text
TS_project/
├─ data/
│  ├─ extracted/picklebot_pose_dataset_compact/  # 받은 추출 좌표·품질 정보
│  └─ preprocessed/GerritCole_30fps_v1/          # 받은 Cole 전처리 완료본
├─ preprocess/                                # 전처리 코드·설정·테스트
├─ timeseries_pipeline/                        # 공통 실행기·입력 계약·캐시
├─ configs/                                    # 공통 실행 설정 템플릿
└─ analysis/                                  # 분석 코드·설정·테스트와 결과별 폴더
   └─ GerritCole_FF_2022_23_proposal/            # 기존 proposal 분석 그림·표
```

- 새로 받은 관절 좌표·품질 정보는 `data/extracted/<자료명_버전>/`에 원래 구조 그대로 보관합니다.
- 전처리 결과는 `data/preprocessed/<자료명_버전>/`에 저장합니다. NPZ·전처리 점검 표·그림·DTW 경로를 포함합니다.
- 분석 그림·표는 `analysis/<선수_분석조건_버전>/`에 저장합니다.
- `preprocess/`는 전처리 코드·설정·테스트를, `analysis/`는 분석 코드·설정·테스트와 결과별 폴더를 관리합니다.

## 실행 시작점

전처리 계획 확인:

```text
python preprocess/run_pipeline.py data/extracted/picklebot_pose_dataset_compact data/preprocessed/new_batch_v1 --dry-run
```

분석 계획 확인:

```text
python analysis/run_analysis.py --data-dir data/preprocessed/GerritCole_30fps_v1 --output-dir analysis/GerritCole_FF_2022_23_check_v1 --analysis all --dry-run
```

실제 실행은 `--dry-run`을 뺍니다. 기존 결과 폴더는 덮어쓰지 않습니다.
전처리 조건은 `preprocess/analysis_config.json`, 분석 표본 선택 조건은 `analysis/analysis_settings.json`에 있습니다.

레거시 전처리기(`preprocess/run_pipeline.py`)는 현재 우투수만 지원합니다. 표본 부족 시 중단하며 기준을 자동 완화하지 않습니다.
기존 원시 25개씩 자료의 전체 전처리는 검토표 수량 조건에서 중단됐고 이후 처리 방침은 팀 논의가 필요합니다.

## 공통 실행 기반 1차

추출된 keypoint와 manifest를 입력으로 받는 범용 실행기 사용법, schema, adapter 계약, 현재 차단 항목은 [공통 파이프라인 안내](timeseries_pipeline/README.md)를 참고하세요. 현재 저장소의 레거시 전처리기·RQ1/RQ2 분석은 설계 조건을 모두 충족하는 adapter로 연결되지 않아, 새 실행에서 성공으로 표시하지 않습니다.

```text
python -m timeseries_pipeline run --input <manifest-or-directory> --config <cohort.json> --output <새 실행 폴더> --dry-run
```

상세 안내: [자료 관리](data/README.md) · [전처리](preprocess/README.md) · [분석](analysis/README.md)
