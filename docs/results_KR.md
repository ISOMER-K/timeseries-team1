# 저장된 결과 안내

[English](results.md) | [한국어](results_KR.md)

아래 표는 기존 팀 report의 주요 평가 CSV에서 읽어 생성했습니다. 통합 과정에서 외부 데이터로 재학습하거나 test를 새로 평가한 수치가 아닙니다.

| 비교 | Test 투구 수 | B1 경기 상황 | P2 두 자세 | P4 궤적+시간 [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Darvish FF vs ST | 232 | 0.55 | 0.78 | 0.90 [0.85, 0.95] |
| Darvish FF vs SL | 120 | 0.67 | 0.72 | 0.77 [0.64, 0.89] |
| Darvish ST vs SL | 105 | 0.58 | 0.67 | 0.76 [0.68, 0.83] |
| Cueto FF vs SL | 62 | 0.53 | 0.60 | 0.82 [0.74, 0.90] |
| Cueto FF vs SI | 48 | 0.74 | 0.58 | 0.61 [0.47, 0.77] |
| Cueto SL vs SI | 50 | 0.59 | 0.64 | 0.78 [0.67, 0.91] |

구종 쌍별 동일한 test 투구에서 입력을 비교한 표입니다. P4의 confidence interval은 원본 report의 game-bootstrap 구간입니다. 이 표의 단순한 AUC 차이만으로 paired difference의 유의성을 판단하지 않습니다. 원본 `deltas`·paired report와 해석 범위를 함께 봅니다.

RQ1/RQ2는 C9를 사용하며, 저장된 RQ3 주요 ladder의 기본값은 A8입니다. 구종별 평균 차이가 있다는 사실과 새로운 경기에서 구종 예측이 개선되는지는 별도의 질문입니다. Cueto FF–SI는 이 표에서 P4가 context-only B1보다 낮습니다.

## 원본 결과와 출처

- Darvish FF–ST: `fmpt/modeling/reports/darvish_v9/game_norm/test/test_ladder.csv`의 `comp=ff_st`.
- Darvish FF–SL: `fmpt/modeling/reports/darvish_v9/ff_sl_resplit/test/test_ladder.csv`의 `arm=normalised`.
- 나머지 네 비교: `fmpt/modeling/reports/multi_v3/<comparison>/core/test/ladder_norm.csv`.
- [RQ1/RQ2 최종 학습 경기 분석](fmpt/rq1_rq2.md).
- [RQ3 전체 원본 보고서](../fmpt/modeling/reports/multi_v3/README.md).

원본 보고서에는 과거 버전·탐색적 후속 실험·당시 해석도 포함되어 있습니다. 해당 기록은 원문으로 보존했습니다. 현재 코드 위치와 통합 검증 범위는 [통합 기록](integration/README_KR.md)을 따릅니다.
