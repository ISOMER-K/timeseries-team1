# 최종 결과 정리 계획 (실행 전 고정)

작성 2026-12-01 · 창민 / Claude Opus

## 최종 구성
| | FF vs ST (주) | FF vs SL (재현) |
|---|---|---|
| split | v2 (`Yu_Darvish_FF_ST_game_stratified_v2`, FML test 15경기 제외) | 새 split (`ff_sl_resplit/`) |
| 표본 | `include_main` | `include_main_same_season` (2019–23) |
| feature bank | A8 | A8 |
| 입력 처리 | **경기 단위 정규화** (`game_norm/PLAN.md`, k=5, pool FF+ST+SL, 전역 평균은 해당 split의 train) | 같음 |
| 주 모델 | L2 로지스틱 회귀 사다리 (B0–P4+B1) | 같음 |
| 비교 기준 | 정규화 전 결과를 나란히 보고 | 같음 |

## 이미 있는 결과 (다시 돌리지 않음)
- FF–ST: 원래 `test/`, 정규화 `game_norm/test/`
- FF–SL: 새 split의 원래와 정규화 `ff_sl_resplit/test/`

## 새로 실행 (같은 절차: train에서만 설정 → val → 잠금 → train+val로 재학습 → test 1회)
1. **추가 모델 (정규화 입력)**: M7 순서 제거, LightGBM, MiniRocket+LR, LSTM(seed 0–4 평균).
   - 설정 방법은 `run_extra_models.py`와 같다.
   - 정규화된 입력은 P2·P4 행렬과 32×8 궤적을 쓴다. 궤적은 정규화된 P3 행렬의 phase 블록이다.
2. **시점별 AUC 곡선 (정규화)**: C9 궤적에 같은 정규화를 적용한다. phase마다 9개 feature로 LR을 학습한다 (C = 각 비교의 C9 P1 C). fit은 train+val, 평가는 test.

## 표기
- 최종 결과는 **사후 등록 결과**다. 정규화와 FF–SL 새 split은 원래 test를 본 뒤에 정했다.
- 원래 잠금 결과는 함께 남긴다. 확증은 새 데이터(Cole·Ohtani·추가 시즌)에서 한다.
