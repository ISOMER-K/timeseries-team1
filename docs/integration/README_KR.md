# FML·FMPT 통합 기록

[English](README.md) | [한국어](README_KR.md)

기준일: 2026-12-14. 원격 `main`의 `fd28077`을 기준으로 별도 통합 브랜치에서 정리했습니다. 원본 팀원 브랜치와 kdh checkout의 로컬 데이터는 보존합니다. 검토한 source commit을 merge parent로 연결해 팀원의 기존 작성 이력을 유지하며, 현재 파일 tree에는 아래 기준으로 선별한 통합본을 사용합니다.

## 고정한 원본 버전

| 브랜치 | Source commit |
| --- | --- |
| `cm` | `63832a0e1fb534911d5b9cd7591e64fc15a0107b` |
| `jihye` | `9a7442dff46ec1de1c3b91d7dc3a10e3622b374a` |
| `kdh` | `8cb5259d7b1505233c5e64b93318faad5c19e8d6` |
| `yjh` | `f9f2861e084f877ae4a7308c382874e384faea93` |

파일별 경로·Git blob·원본 SHA-256·통합 후 SHA-256은 [source_files.csv](source_files.csv)에 있습니다. 원본에서 가져온 파일 1411개 중 내용이 조정된 파일은 63개입니다. 별도로 추가한 현재 안내 문서·report CLI·통합 테스트는 source manifest의 원본 파일 수에 포함하지 않습니다.

## 분류와 보존

- FMPT 통일 전처리·feature는 yjh, RQ1/RQ2는 jihye, 모델링은 cm의 고정 버전에서 가져왔습니다.
- 최종 분할 이후 Cueto v3·Darvish ST–SL의 전처리 snapshot은 통일본과 일부 코드·config가 달라 별도 보존했습니다.
- FML은 현재 확보된 전처리·통계·모델링·해설만 `fml/`에 모았습니다. 사라진 버전의 복원은 수행하지 않았습니다.
- FML 초기 모델링 폴더에 함께 있던 Darvish FF–ST 분할 코드는 target이 구종이므로 `fmpt/modeling/legacy_splits/`로 옮겼습니다.
- 과거 계획·인수인계·중간 실험 report는 현재 실행 안내와 경로를 나눠 보존했습니다. 과거 문서의 일정·완료 문장·수치를 현재 검증 결과로 바꾸지 않았습니다.
- FML 중간 분석 배열 4개는 현재 tree에서 제외하고 [excluded_files.csv](excluded_files.csv)에 출처를 기록했습니다.
- 기존 main의 입력 데이터 사본은 현재 tree에서 제외했습니다. 원본 영상·pose 배열·checkpoint·백업·cache와 새 실행 산출물은 외부 또는 Git ignore 대상으로 관리합니다. 과거 데이터 blob을 삭제하는 Git history 정리는 수행하지 않았습니다.

## 코드 조정

- 원본 CSV·계획의 바이트 보존과 CRLF·Markdown 줄바꿈 인식. 코드·설정 15개의 의미 없는 파일 끝 빈 줄 정리.
- 현재 RQ1/RQ2 안내의 RQ3 bank 표기를 실제 주요 ladder의 A8 기본값에 맞춰 명확하게 조정.
- 새 폴더 구조에 맞춘 모델링 report 경로, 전처리 root와 Bash 실행 경로.
- 주요 RQ3 입력과 추가 pose 진단에 `FMPT_DATA_ROOT` 적용. 과거 split script의 개인 절대 경로를 `FMPT_SPLIT_ARCHIVE`·`FMPT_RAW_MANIFEST`로 설정 가능하게 변경.
- delivery의 입력 금지 목록은 실제 모델 입력 사용 시 읽도록 이동. 입력 검사 자체는 유지하면서 데이터 없는 저장 결과 확인·모델 helper import가 가능하도록 조정.
- Python 3.11에서 해석되지 않던 f-string 두 곳을 동일한 표현의 호환 문법으로 변경.
- 추출 contract 테스트의 두 경로 assertion을 Windows·POSIX 공통 비교로 변경. 추출 알고리즘은 변경하지 않음.
- 저장된 수치만 읽는 `python -m fmpt report`, 등록 계획·주요 입력 존재를 검사하는 `check`, 최종 분할·모델 helper의 회귀 테스트 추가.

등록 계획·lock·기존 평가 CSV는 원본 바이트로 보존했습니다. label 매핑·feature 공식·split·모델 선택·평가 수치를 통합 목적으로 재설계하지 않았습니다.

## 검증 결과

- 통합 회귀 테스트: **5 passed**.
- 추출 모듈의 선택한 오프라인 contract·QC·catalog·reporting·selector 테스트: **53 passed**. 기존 pandas dtype 관련 warning 2건이 남아 있습니다.
- 기존 공통 pipeline의 합성 입력 테스트: **19 passed, 9 subtests passed**.
- Python source 문법: **429개 통과**.
- RQ1/RQ2의 Cueto·Darvish ST–SL 최종 경기 배정표가 모델링 배정표와 일치.
- 등록 연구 계획 SHA-256 **8개 일치**.
- 전처리·feature·RQ1/RQ2·추출 CLI 도움말, 외부 입력 없는 모델 loader import 확인.
- Git index의 파일만 내보낸 새 checkout에서 핵심 테스트 5개와 결과 재생성 통과. 저장된 요약 CSV의 모든 수치 일치.
- 저장된 여섯 구종 비교의 표·그림 재생성. 주요 test 투구 수 232·120·105·62·48·50 확인.
- 외부 자료 누락 시 `check --require-data`가 실패하는지 확인.

검증 명령별 상태는 [validation.json](validation.json)에 있습니다. 이 검증은 데이터 없는 clone의 사용성과 코드 통합을 확인하는 범위입니다. 최종 전달 ZIP과 전체 pose·matrix가 이 checkout에 없으므로 전체 전처리·RQ1/RQ2 재계산·모델 재학습·새로운 test 평가는 실행하지 않았습니다. 원본 report의 연구적 결론을 새로 검증했다는 뜻은 아닙니다.

## 검증 환경

Windows, Python 3.11의 별도 임시 가상환경에서 검증했습니다. [integration-verified-py311.txt](../../environments/integration-verified-py311.txt)는 실제 설치된 버전 목록입니다. 팀원들의 원래 실행 환경 기록은 `environments/modeling-source.txt`와 `environments/preprocessing-source.txt`에 별도로 보존했습니다.
