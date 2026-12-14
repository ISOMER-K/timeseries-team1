# 실행과 재현 안내

[English](reproduction.md) | [한국어](reproduction_KR.md)

## 1. 외부 데이터 없이 저장 결과 확인

저장소 루트에서 `requirements.txt`를 설치한 뒤 실행합니다.

```powershell
python -m fmpt check
python -m fmpt report --output outputs/fmpt_report
```

이 경로는 원본 평가 CSV를 읽으며 모델을 학습하거나 새로운 성능 점수를 계산하지 않습니다. 보고서 생성은 외부 데이터 로더를 import하지 않으므로 데이터 없는 새 clone에서도 사용할 수 있습니다.

## 2. RQ1/RQ2 재실행

필요한 팀 전달 ZIP은 `fmpt_darvish (sl포함).zip`, `fmpt_darvish(ST-SL).zip`, `fmpt_cueto.zip`입니다. 이름이 비슷한 다른 버전으로 대체하지 않습니다. [분석 README](../fmpt/analysis/README_KR.md)에 네 cohort의 실행 명령이 있습니다.

```powershell
python -X utf8 fmpt/analysis/prepare_final_inputs.py --help
python -X utf8 fmpt/analysis/run_darvish.py --help
```

`prepare_final_inputs.py`는 [`fmpt/analysis/splits/`](../fmpt/analysis/splits/)의 최종 경기 배정표를 적용하고 조합별 학습·검증·test 수량을 검사합니다. Cueto는 새 train 경기로 PKH→BR* 범위를 재계산하며, 기존 주 표본에서 제외된 16구도 검증합니다. 통계 분석은 학습 경기에서 수행합니다.

RQ1/RQ2 배정표와 모델링에 저장된 Cueto·Darvish ST–SL 배정표의 일치는 통합 테스트로 확인합니다. Darvish FF–ST와 FF–SL의 분할 이력도 원본 안내와 report에 보존했습니다.

## 3. 전처리와 feature 생성

전처리 담당자의 통일본은 `fmpt/preprocessing/`입니다. 저장소 루트의 `data/`에 원본 manifest·keypoint·split과 필요한 보조 파일을 준비한 후 실행합니다. [`fmpt/README.md`](../fmpt/README_KR.md)와 [원본 제출 안내](fmpt/preprocessing_source/README_ko.md)를 함께 읽습니다.

```powershell
python fmpt/preprocessing/run_pipeline.py --help
python fmpt/preprocessing/fmpt_feature_bank.py --help
```

원본 제출 안내의 `preprocessing/`, `env/`, `experiments/`는 이 통합본에서 각각 `fmpt/preprocessing/`, `fmpt/env/`, `fmpt/experiments/`로 이동했습니다. 투수별 Bash 실행기는 새 경로에 맞췄으며 Bash 환경이 필요합니다. 실험 script가 sibling module을 사용할 때는 `PYTHONPATH`에 `fmpt/preprocessing`을 추가합니다.

최종 RQ3에서 Cueto와 Darvish ST–SL은 경기 분할을 다시 정한 뒤 전처리 단계 4→3과 전달 묶음을 다시 생성했습니다. 이때 사용한 snapshot을 [`fmpt/preprocessing_replay/`](../fmpt/preprocessing_replay/README_KR.md)에 보존했습니다. 통일본과 일부 코드·설정이 다르므로 마지막 파일 하나로 덮어 합치지 않았습니다.

통일본 Bash 실행기는 이전 전달본의 registry와 reader 예시 등 보조 파일도 복사합니다. 따라서 원시 keypoint만으로 독립적으로 끝까지 실행되는 묶음은 아닙니다. 필요한 보조 파일과 전달 경로는 원본 제출 안내의 ‘알아둘 점’과 각 script에 기록되어 있습니다.

## 4. RQ3 입력과 모델링

핵심 모델링 script는 `fmpt/modeling/darvish_v9/`와 `fmpt/modeling/multi/`입니다. 기본 경로는 저장소의 `data/`이며 다른 위치의 입력은 다음처럼 지정합니다.

```powershell
$env:FMPT_DATA_ROOT = 'D:\research\fmpt-data'
python -m fmpt check --require-data
python -m pip install -r fmpt/modeling/requirements.txt
```

`FMPT_DATA_ROOT`는 [data 안내](../data/README_KR.md)의 `extracted/`, `work/`를 포함하는 폴더입니다. 최종 모델링 입력의 `contract/matrices*`, feature, context, statsapi feed를 유지해야 합니다. 이 변수는 주 모델링 데이터 로더에 적용되며, 전처리와 과거 보조 script는 각각의 config·인자를 따릅니다.

모델링 실행 명령과 단계는 [모델링 안내](../fmpt/modeling/README_KR.md)에 있습니다. 기존 report의 등록 계획·lock·`STARTED`/`DONE` 기록과 test 중복 실행 방지 코드는 유지했습니다. 기존 평가 폴더에 같은 test 명령을 다시 실행하면 중단되는 것이 정상입니다. 새 실험에는 별도 작업 사본·출력 경로와 그 실험에 맞는 고정 계획이 필요합니다.

## 5. 추출과 이전 FML 코드

영상·metadata 추출 도구는 `data_extraction/` 안에서 실행합니다.

```powershell
Push-Location data_extraction
python -m timeseriesdataset.v2 --help
Pop-Location
```

영상 추출에는 별도의 추론 환경·checkpoint와 원천 접근이 필요합니다. 의존성과 명령은 [추출 README](../data_extraction/README_KR.md)에 있습니다. 이번 통합에서는 실제 영상 다운로드·pose 추론을 실행하지 않았습니다.

FML은 [`fml/README.md`](../fml/README_KR.md)에 있는 현재 확보본만 보존했습니다. 과거 모든 결과의 완전 재현이나 없어진 FML 구현 복원은 통합 범위에 포함하지 않습니다.
