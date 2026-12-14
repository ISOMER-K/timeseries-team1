# FMPT · Pitch-Type Analysis from Broadcast 2D Pose

[English](README.md) | [한국어](README_KR.md)

야구 중계 영상에서 추출한 투구 동작으로 **같은 투수가 던진 서로 다른 구종을 구분할 수 있는지** 분석한 팀 프로젝트입니다. 최고 무릎 높이(PKH)부터 앞발 착지(FS)까지의 2D pose를 사용하며, 학습에 사용하지 않은 경기에서 평가합니다.

최종 연구인 **FMPT(From Motion to Pitch Type)**를 중심으로 코드를 구성했습니다. 이전 연구인 FML(From Motion to Location)의 위치 분석·예측 코드는 [`fml/`](fml/README_KR.md)에 보존했습니다.

**[ISOMER-K](https://github.com/ISOMER-K) (`kdh`)가 연구 주제와 핵심 아이디어를 제안하고 end-to-end 연구 설계를 주도했습니다.** 데이터 추출, 전처리·feature engineering, 통계 분석, 모델링은 팀원들이 각 담당 영역을 구현했으며, [기여 문서](CONTRIBUTORS_KR.md)에 역할을 정리했습니다.

![Saved FMPT test results](assets/fmpt_overview.png)

## 빠르게 결과 확인하기

Python 3.11 이상에서 실행합니다. 아래 명령은 저장된 결과 CSV로 요약 표와 그림을 다시 만들며 외부 영상·pose 데이터가 필요하지 않습니다.

```powershell
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m fmpt check
python -m fmpt report --output outputs/fmpt_report
```

macOS·Linux에서는 가상환경을 `source .venv/bin/activate`로 활성화합니다. 생성되는 파일은 `fmpt_summary.csv`와 `fmpt_overview.png`입니다. 원본 평가 CSV, 등록 계획과 모델 선택 기록은 [`fmpt/modeling/reports/`](fmpt/modeling/reports/)에 있습니다.

`check`는 저장 결과와 등록 계획의 해시를 검사하고, 외부 모델 입력의 존재 여부를 별도로 출력합니다. 외부 자료까지 필수로 검사하려면 `python -m fmpt check --require-data`를 사용합니다.

## 연구 흐름

1. 영상에서 COCO-17 2D pose를 추출하고 투구·경기·원천 구종 label을 연결합니다.
2. 저신뢰 좌표와 결측을 처리하고, PKH·FS를 검출한 뒤 투구별 몸통 길이로 정규화합니다.
3. PKH→FS의 자세를 32점으로 선형 정렬하고, 실제 소요 시간은 별도 입력으로 구성합니다.
4. RQ1은 구종별 궤적과 변동을, RQ2는 같은 학습 경기 안의 구종 차이를 분석합니다.
5. RQ3는 경기 상황, 두 시점의 자세, 중간 궤적, 소요 시간을 단계적으로 추가하며 구종 분류 성능을 비교합니다.

전처리와 RQ1/RQ2의 기본 feature bank는 **C9(관절 각도 8개 + 손목–골반 거리)**입니다. 저장된 RQ3 주요 ladder 비교는 거리 feature를 제외한 **A8**을 기본으로 사용하며, C9와 다른 표현을 사용한 보조 실험도 포함합니다. 단계별 분석 조건을 같다고 가정하지 않고 각 config와 report를 확인해야 합니다.

## 저장된 주요 결과

아래는 경기 단위로 분리한 test에서의 ROC-AUC입니다. P4는 자세 궤적과 실제 소요 시간을 사용하는 입력입니다. 괄호는 원본 report의 game-bootstrap 95% confidence interval입니다.

| 비교 | Test 투구 수 | B1 경기 상황 | P2 두 자세 | P4 궤적+시간 [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Darvish FF vs ST | 232 | 0.55 | 0.78 | 0.90 [0.85, 0.95] |
| Darvish FF vs SL | 120 | 0.67 | 0.72 | 0.77 [0.64, 0.89] |
| Darvish ST vs SL | 105 | 0.58 | 0.67 | 0.76 [0.68, 0.83] |
| Cueto FF vs SL | 62 | 0.53 | 0.60 | 0.82 [0.74, 0.90] |
| Cueto FF vs SI | 48 | 0.74 | 0.58 | 0.61 [0.47, 0.77] |
| Cueto SL vs SI | 50 | 0.59 | 0.64 | 0.78 [0.67, 0.91] |

구종 쌍에 따라 성능이 달랐고, 모든 비교에서 자세 입력이 경기 상황보다 우수하지는 않았습니다. 구체적인 비교와 한계는 [결과 안내](docs/results_KR.md), [RQ1/RQ2 보고서](docs/fmpt/rq1_rq2.md), [RQ3 원본 보고서](fmpt/modeling/reports/multi_v3/README.md)에서 확인할 수 있습니다.

이 연구는 전체 클립에서 검출한 event를 사용하는 **retrospective PKH→FS 분석**입니다. 실제 온라인 구종 예측이나 3D biomechanics 측정으로 해석하지 않습니다. 구종별 표본 수, 작은 test 경기 수, 2D 관측·event 검출·시즌·카메라·경기 상황의 영향이 해석 범위를 제한합니다.

## 코드 위치

| 경로 | 내용 |
| --- | --- |
| [`data_extraction/`](data_extraction/README_KR.md) | 두 연구에 공통으로 사용한 영상·pose 추출과 metadata 연결 |
| [`fmpt/preprocessing/`](fmpt/README_KR.md) | 전처리 담당자의 v11 통일본과 feature 생성 |
| [`fmpt/preprocessing_replay/`](fmpt/preprocessing_replay/README_KR.md) | 최종 경기 재분할에 맞춘 Cueto v3·Darvish ST–SL 재실행 snapshot |
| [`fmpt/analysis/`](fmpt/analysis/README_KR.md) | 최종 분할을 적용한 RQ1/RQ2·경기 상황 분석과 결과 |
| [`fmpt/modeling/`](fmpt/modeling/README_KR.md) | RQ3 모델링·구종 쌍 비교·진단·그림 script와 저장 report |
| [`fml/`](fml/README_KR.md) | 이전 위치 분석·예측 코드와 결과 기록 |
| [`docs/`](docs/README_KR.md) | 현재 실행 안내, 연구 보고서, 과거 설계·전처리 결정 기록 |
| [`data/README.md`](data/README_KR.md) | 외부 입력 자료와 경로 구조 |

## 재현과 검증

전체 분석·학습에는 팀에서 전달한 외부 데이터 묶음이 필요합니다. 입력 버전, 최종 분할과 실행 순서는 [재현 안내](docs/reproduction_KR.md)에 정리했습니다. 원본 영상·pose 배열·학습 checkpoint와 로컬 백업은 이 checkout에 포함하지 않습니다.

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

통합 과정에서는 저장 결과 재생성, 등록 계획 해시, RQ1/RQ2와 모델링의 최종 분할 일치, CLI와 합성 입력 동작을 확인했습니다. 외부 최종 입력 자료를 사용한 전체 재학습·test 재평가는 수행하지 않았습니다. 상세 범위는 [통합 기록](docs/integration/README_KR.md)에 있습니다.

## 팀 작업과 출처

브랜치별 구현과 기여 범위는 [CONTRIBUTORS.md](CONTRIBUTORS_KR.md), 파일별 원본 브랜치·commit·해시는 [source manifest](docs/integration/source_files.csv)에 기록했습니다. 개인 포트폴리오로 사용하는 경우에도 팀 프로젝트의 출처와 각자의 기여를 함께 확인할 수 있도록 구성했습니다.
