# 팀 기여와 연구 설계

[English](CONTRIBUTORS.md) | [한국어](CONTRIBUTORS_KR.md)

이 프로젝트는 TimeSeries Team 1의 공동 연구입니다. **[ISOMER-K](https://github.com/ISOMER-K) (`kdh`)가 연구 주제와 핵심 아이디어를 제안하고, end-to-end 연구 설계를 주도했습니다.** 팀원들은 데이터 추출, 전처리·feature engineering, 통계 분석, 모델링을 담당해 연구를 구현했습니다.

## ISOMER-K · 연구 아이디어와 end-to-end 설계

연구 주제의 출발점부터 데이터·분석·평가·결과 해석으로 이어지는 전체 흐름을 설계했습니다. FML의 motion–location 연구와 이후 FMPT의 motion–pitch-type 연구가 각각 무엇을 검증해야 하는지 정리하고, 단계별 연구 질문과 실험이 하나의 논리로 이어지도록 구성했습니다.

- **연구 주제와 문제 설정:** 투구 동작의 시간적 구조를 이용하는 연구 아이디어를 제안하고, FML에서 FMPT로 이어지는 연구 방향과 핵심 질문을 설정했습니다.
- **연구 전체 구조:** RQ1의 궤적·변동 분석, RQ2의 관계·구종 차이 분석, RQ3의 예측·입력 비교가 연결되도록 end-to-end 연구 구조를 설계했습니다.
- **데이터에서 모델까지의 흐름:** 영상·pose 추출, QC, event 검출, normalization, feature 구성, 표현 비교, 통계 분석과 모델 평가 사이의 입력·출력 계약을 정리했습니다.
- **실험·평가 설계:** 관측 구간, 실제 시간과 정렬된 표현의 구분, 단계별 입력 비교, game 단위 split, train-only fitting과 leakage 방지 등 실험의 공통 원칙을 구체화했습니다.
- **팀 작업의 연결:** 연구 설계를 팀원별 구현 과제와 산출물로 구체화하고, 전처리·feature·분석·모델링 담당 사이의 연결 조건과 인수인계를 정리했습니다.
- **연구 기록과 결과 전달:** 설계 선택의 근거와 해석 범위를 문서화하고, 결과 해설과 최종 저장소의 실행·재현 문서를 구성했습니다.

## 팀원별 구현과 산출물

| 담당 / 원본 브랜치 | 주요 기여 |
| --- | --- |
| **ISOMER-K / `kdh`** | **연구 주제·핵심 아이디어 제안, end-to-end 연구 및 실험 설계 주도**, 분석 계약·설계 근거·팀 인수인계, 결과 해설, 최종 코드 구조와 실행·재현 문서 정리 |
| `cm` | 영상·metadata 추출, 분할 구현, FML RQ3, FMPT RQ3·후속 실험·결과 및 최종 재분할 전처리 snapshot |
| `jihye` | FML RQ1/RQ2·후속 분석, 최종 FMPT RQ1/RQ2·context 분석과 최종 분할 대응 |
| `yjh` | FML 전처리, FMPT v11 전처리·feature engineering·품질 실험·검증 기록 |

## 코드와 기록의 출처

브랜치별 source commit, 파일 경로와 해시는 [source manifest](docs/integration/source_files.csv)에 있습니다. 연구 설계는 [과거 설계·인수인계 기록](docs/planning/)에, 현재 실행 구조와 검증 범위는 [통합 기록](docs/integration/README_KR.md)에 정리했습니다.
