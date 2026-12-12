# 투구 동작 시계열 프로젝트

코드와 데이터를 처리 단계별로 구분합니다. 명령 예시는 프로젝트 최상위 폴더 기준입니다.
문서는 [문서 안내](docs/README.md)에서 목적별로 찾아볼 수 있습니다. 가장 최근에 정리된 연구 방향은 **FMPT(From Motion to Pitch Type)의 FF–SL 비교**이며, [연구 설명서](docs/FMPT_research_guide_20261122.md)와 [연구 주제 및 역할분담 설명](docs/연구%20주제%20및%20역할분담%20설명.md)을 먼저 읽습니다. 해당 문서는 2026-11-24 기준 계획이며, 실제 구현·실험 완료 여부는 별도 확인이 필요합니다.

기존 FML(From Motion to Location)의 연구 설계와 작업 순서는 [설계 요약](docs/project_design.md)에 보존했습니다. 역할별 작업은 [팀 작업 체크리스트](docs/team_execution_checklist.md), 결정 이유와 분석 예시는 [설계 설명](docs/project_design_detailed.md), pose·zone 품질과 game 단위 평가는 [측정 품질·평가 계획](docs/measurement_quality_and_evaluation_plan.md), 구현 맥락과 feature 후보는 [AI handoff](docs/AI_HANDOFF_project_design.md)에 정리했습니다. FML에서 RQ2의 zone label 탐색 결과를 RQ3의 feature·cutoff 선택에 사용할 계획이라면, **RQ2 탐색 전에 RQ3 평가용 game을 먼저 고정**해야 합니다.

**현재 checkout의 `data/`에는 추출 예시 100개와 기존 Cole 전처리 완료본이 있습니다.** 아래는 자료를 관리하는 폴더 구조이며, 이 자료가 새로 계획한 약 3,000개 포심 코호트라는 뜻은 아닙니다.

```text
<프로젝트 루트>/
├─ data/
│  ├─ extracted/<자료명_버전>/       # 추출 좌표·품질 정보
│  └─ preprocessed/<자료명_버전>/    # 기존 또는 새 전처리 완료본
├─ preprocess/                                # 전처리 코드·설정·테스트
├─ analysis/                                  # 분석 코드·설정·테스트와 결과별 폴더
├─ docs/                                      # 연구 설계·선행연구·발표자료·handoff
└─ results/                                   # 공유용 결과 해설 notebook
```

- 새로 받은 관절 좌표·품질 정보는 `data/extracted/<자료명_버전>/`에 원래 구조 그대로 보관합니다.
- 전처리 결과는 `data/preprocessed/<자료명_버전>/`에 저장합니다. NPZ·전처리 점검 표·그림·DTW 경로를 포함합니다.
- 분석 그림·표는 `analysis/<선수_분석조건_버전>/`에 저장합니다.
- `preprocess/`는 전처리 코드·설정·테스트를, `analysis/`는 분석 코드·설정·테스트와 결과별 폴더를 관리합니다.
- 발표자료는 `docs/proposal/`, 선행연구 자료는 `docs/related_work/`에 보관합니다.
- [RQ3 결과 해설 notebook](results/README.md)은 저장된 출력과 설명을 공유합니다. 재실행에는 별도의 RQ3 report CSV가 필요합니다.
- `sample/`의 로컬 참고 자료와 `rollback_backups/`의 백업 ZIP은 Git에서 제외합니다.

## 실행 시작점

전처리 계획 확인:

```text
python preprocess/run_pipeline.py data/extracted/<자료명_버전> data/preprocessed/<새결과명_버전> --dry-run
```

분석 계획 확인:

```text
python analysis/run_analysis.py --data-dir data/preprocessed/<완료본_버전> --output-dir analysis/<새분석명_버전> --analysis all --dry-run
```

실제 실행은 `--dry-run`을 뺍니다. 기존 결과 폴더는 덮어쓰지 않습니다.
전처리 조건은 `preprocess/analysis_config.json`, 분석 표본 선택 조건은 `analysis/analysis_settings.json`에 있습니다.

현재 우투수만 지원합니다. 표본 부족 시 중단하며 기준을 자동 완화하지 않습니다.
과거 투수별 원시 25개 자료의 전체 전처리는 검토표 수량 조건에서 중단됐습니다. 현재 추출 예시 100개와 기존 Cole 완료본의 출처·버전·표본 관계를 확인하고, 새로 전달받는 자료의 표본 수와 버전을 별도로 점검해야 합니다.

상세 안내: [자료 관리](data/README.md) · [전처리](preprocess/README.md) · [분석](analysis/README.md)
