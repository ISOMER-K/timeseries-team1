# 다투수 · 다비교 RQ3 실험 계획 (실행 전 고정)

작성 2026-12-08 · 창민 / Claude Opus · **결과를 보기 전에 작성하고 해시(`PLAN.sha256`)를 기록했다.**
근거: 다르빗슈 최종 절차(`darvish_v9/final/PLAN_final.md`), 조교 피드백(2026-12-04), 지혜님 제안(볼카운트, 12-07), split 기준(`splits/SPLIT_CRITERIA.md`).

## 비교 6개
| id | 투수 | 0 vs 1 | 묶음 | 표본 | split |
|---|---|---|---|---|---|
| darvish_ff_st | Darvish | FF vs ST | v9 `ff_vs_st` | `include_main` | v2 (FML 15경기 제외) |
| darvish_ff_sl | Darvish | FF vs SL | v9 `ff_vs_sl` | `include_main_same_season` | FF–SL 재분할 |
| darvish_st_sl | Darvish | ST vs SL | v11 `st_vs_sl` | `include_main_same_season` (2019–23) | ST–SL v3 |
| cueto_ff_sl | Cueto | FF vs SL | v3 `ff_vs_sl` | `include_main` | FF·SL·SI v3 |
| cueto_ff_si | Cueto | FF vs SI | v3 `ff_vs_si` | `include_main` | 같음 |
| cueto_sl_si | Cueto | SL vs SI | v3 `sl_vs_si` | `include_main` | 같음 |

- 다르빗슈 FF–ST · FF–SL은 이미 잠근 결과(사다리, 추가 모델, 정규화)를 **다시 돌리지 않는다**. 아래 E의 추가 실험만 한다.
- 새 비교 4개는 아래 A–E를 모두 한다.

## 공통 절차
- feature bank는 A8 (PKH→FS 32구간)이다.
- 모든 설정은 train에서만 정한다. C는 경기 단위 StratifiedGroupKFold(5)로 고른다.
- 그다음 val로 확인하고, 설정을 잠근다(JSON + sha256).
- train+val로 다시 학습해 **test를 한 번** 본다. 같은 잠금에 대해 test를 다시 돌리지 않는다(STARTED/DONE).
- 주 지표는 ROC-AUC다. 경기 단위 짝지은 bootstrap(2,000회)으로 95% 신뢰구간과 차이를 낸다. BA와 F1은 보조 지표다.
- **경기 단위 정규화**는 다르빗슈와 같은 식을 쓴다.
  - x′ = x − m_g, m_g = (n_g·경기 평균 + 5·전역 평균)/(n_g + 5). 라벨은 쓰지 않는다.
  - **pool**: 그 투수의 메인 투구 전부(구종 무관). 다르빗슈는 FF·ST·SL(v9 ff_vs_st·ff_vs_sl + v11 st_vs_sl), 쿠에토는 FF·SL·SI 세 묶음의 합집합이다.
  - **전역 평균**: pool 투구 중 *그 비교의 train 경기* 투구의 평균.

## A. LR 사다리 (새 4개 · 정규화 전/후 둘 다)
B0(상수) · B1(상황 10개) · P1(FS 한 장) · P2(PKH+FS 두 장) · P3(궤적 32구간) · P4(궤적+시간) · P4+B1.
짝 비교는 다르빗슈와 같다: B1−B0, P1−B1, P2−P1, P3−P2, P4−P3, P4+B1−P4, P2−B1, P4−B1.

## B. 추가 모델 (새 4개 · 정규화 입력)
- **LightGBM** (P4 입력): 다르빗슈와 같은 격자와 고정값.
- **M7 순서 제거**: P2 + 궤적 요약 통계(평균·SD·최소·최대·사분위). 비교는 LR P3 − M7.
- MiniRocket과 LSTM은 하지 않는다. 다르빗슈 결과로 갈음한다(시간 제약, 사전 결정).

## C. 시점별 AUC 곡선 (새 4개 · 정규화 C9 궤적)
phase마다 C9 9개 feature로 LR을 학습한다. C는 정규화 C9 P1을 train CV로 고른다. fit은 train+val, 평가는 test.

## D. 다운샘플링 점검 (새 4개)
경기 안 1:1과 전체 1:1을 각 200회 한다. 모델은 B1과 P4(정규화)이고, 설정은 A의 잠금값을 쓴다.

## E. 기준선 · 이전 투구 · 볼카운트 (6개 모두)
| 기호 | 입력 | 목적 |
|---|---|---|
| **T0** | `duration_ms` (PKH→FS 소요 시간) 하나 | 시간만으로 구분되나 (조교 피드백 2) |
| **S0** | 시즌 원-핫 | 남은 시즌 불균형이 얼마나 설명하나 |
| **H1** | 직전 투구 구종 원-핫 (같은 타석, statsapi 순서) | 과거 투구 정보 단독 |
| **B1+H1** | 상황 + 직전 구종 | 과거 정보가 상황에 더하는가 |
| **P4+B1+H1** | 정규화 P4 + 상황 + 직전 구종 | 자세 모델에 더하는가 |
| **B1−cnt** | B1에서 balls·strikes 제외 | 볼카운트 기여 (지혜님) — **val만** |
| **cnt** | balls·strikes만 | 볼카운트 단독 — **val만** |

- 직전 구종 범주: FF, SI, FC, SL, ST, CU(CU·KC·CS), OFF(CH·FS), 기타, 타석 첫 공(FIRST). 모두 투구 전에 알 수 있는 정보다.
- 짝 비교: B1+H1 − B1, P4+B1+H1 − P4+B1, P4 − T0, P4 − S0.
- B1−cnt와 cnt는 검증 AUC(train fit → val)로만 보고, test는 쓰지 않는다. 지혜님 제안 그대로다.
- 다르빗슈 FF–ST·FF–SL의 P4(정규화)는 다르빗슈 최종 코드의 정규화 행렬과 잠근 C를 그대로 쓴다.

## F. 그림 (데이터만, 문장 제목 없음, fig1 막대 형식)
1. 6개 비교 사다리(정규화) 한 장
2. 정규화 전후(새 4개)
3. 기준선 비교(T0 · S0 · H1 · B1 · P4)
4. 이전 투구와 볼카운트 기여
5. 정렬 궤적: C9 관절 각도, 구종별 평균 ± 사분위 범위, train 메인
6. 관절별 효과크기
7. 시점별 곡선
8. 추가 모델 비교

## 해석 규칙 (미리 정함)
- "자세가 구종 신호를 갖는다": P2 또는 P4의 CI 하한 > 0.5 이고 P4 − B1의 CI가 0을 넘을 때.
- "시계열이 더한다": P3 − P2 또는 LR P3 − M7의 CI가 0을 넘을 때.
- "과거 투구가 더한다": B1+H1 − B1 (또는 P4+B1+H1 − P4+B1)의 CI가 0을 넘을 때.
- test가 작으므로(52–105구) CI가 0을 포함하면 "차이를 확인하지 못함"으로 쓰고, "차이가 없다"로 쓰지 않는다.

## 표기
- 새 4개 비교의 A–D는 사전 등록 결과다. split은 모델링 전에 고정했다.
- 다르빗슈 FF–ST·FF–SL의 E는 사후 추가다. 그 test는 이미 본 적이 있다.
- 쿠에토 FS 상한은 다르빗슈 값(282 ms)을 그대로 쓴다(사용자 결정 12-08).
