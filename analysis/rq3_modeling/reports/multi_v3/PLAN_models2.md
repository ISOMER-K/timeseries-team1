# 추가 계획: 다르빗슈 v9에서 했던 실험 중 새 4개 비교에 빠진 부분 (2026-12-08, 실행 전 고정)

**대상 비교:** darvish_st_sl, cueto_ff_sl, cueto_ff_si, cueto_sl_si.
- 다르빗슈 FF–ST와 FF–SL은 이미 `darvish_v9/final/`에 같은 실험이 있다.

**공통 설정**
- split, 정규화(경기 단위, k=5, 투수의 모든 메인 투구 pool), bank A8은 `PLAN.md`와 같다.
- 코드: `analysis/rq3_modeling/multi/run_models2.py <comp> val|test`. 결과: `multi_v3/<comp>/models2/`.

## E1. 모델 바꾸기 (val → 잠금 → test 1회)
다르빗슈 `run_final_models.py`와 같은 설정이고, 입력은 정규화한 A8 궤적(32 구간 × 8 특징)이다.

| 모델 | 설정 |
|---|---|
| LR P4 (기준) | `core/lock.json`의 C_norm["P4"] (이미 잠금) |
| MiniRocket + LR | 커널 10,000개. 변환은 라벨 없이 학습 경기에서만 맞추고, C는 train 경기 grouped CV로 정한다 |
| LSTM | 은닉 32, dropout 0.2, seed 5개 평균. early stopping은 train 경기 중 한 fold로 하고, 최종 epoch는 seed별 best의 중앙값 |

- **비교:** MR − LR, LSTM − LR, MR − LSTM. 경기 단위 bootstrap 95% CI를 쓴다.
- **판정:** CI가 0을 넘을 때만 "다르다"고 쓴다. 넘지 않으면 "차이를 확인하지 못함"이고, 주 모델은 LR을 유지한다.

## E2. 민감도 (val만, train → val, 한 번씩)
| 코드 | 내용 | C |
|---|---|---|
| S1 | C9 bank(9 특징) P4, 정규화 | train CV로 새로 정함 |
| S2 | 정규화 pool을 비교하는 두 구종으로 제한 | 잠금 C_norm["P4"] |
| S3 | 정규화 전 A8 P4: PKH→FS와 PKH→BR(전체 구간)을 같은 투구(`include_both_windows`)에서 비교 | 잠금 C_raw["P4"] |
| S4 | DTW 정렬 C9 궤적(M3 + DTW shape + 시간), 정규화 전 | train CV |
| S5 | 대체 코호트: `include_sens_all/causal/plant/rescued/no_height` 중 메인과 다른 것. train과 val 모두 해당 투구로 제한 | 잠금 C_norm["P4"] |

- **보고:** 메인 P4 val AUC와 그 차이를 적는다. |차이| > 0.05면 "설정에 민감"으로 표시한다.

## 하지 않는 것 (사유)
- 카메라 affine 보정: 새 delivery에 `sensitivity_affine_S_trainT` 파일이 없다.
- 빠른/느린 투구 하위집단: `delivery_style_proxy` 열이 없다.
- V4 RQ2 중반 어깨·팔꿈치 점검: 다르빗슈 SL 가설 전용이다. G6·G7로 갈음한다.
