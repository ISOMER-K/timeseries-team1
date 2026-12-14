# 새 split에서 FF–SL 실험 계획 (사후 · 실행 전 고정)

작성 2026-12-01 · 창민 / Claude Opus · split: `PLAN.md` (SHA 37b1fbb1…) / `game_assignment.csv`

## 범위
FF vs SL(2019–23, `include_main_same_season`)만 실험한다. FF–ST는 기존 결과를 그대로 둔다.

## 절차 (기존 V0–V7과 동일하게 적용)
- **V0**: 경기 중복 0, 이전 FML test 경기 0, 세트별 수량, 금지 열 0을 확인한다.
- **V1**: C ∈ logspace(−3, 2, 11). train 경기 안에서 StratifiedGroupKFold(5)로 고른다. C9과 A8 bank 각각, 칸별로 한다.
- **V2**: 사다리(B0, B1, P1–P4, P4+B1)를 train → val로 돌리고, 경기 단위 bootstrap CI를 낸다.
- **V3**: bank를 고른다. P4 val AUC에서 A8이 C9보다 0.01 넘게 높을 때만 A8을 쓴다.
- **V4**: RQ2 확인. 중반(phase 11–22) 어깨·팔꿈치의 SL−FF 차이를 train과 val에서 본다 (두 구종이 각 2개 이상인 경기). 1-feature LR의 val AUC도 낸다.
- **V5**: 시점별 AUC (C9 9개, C는 C9 P1의 C).
- **V6 민감도** (각 1회, val): C9 DTW, C9 PKH→BR(같은 투구), `include_sens_plant`, slow delivery만, LightGBM P4.
- **V7**: 설정을 잠그고 해시를 기록한다.
- **두 번째 갈래 — 경기 단위 정규화**
  - `game_norm/PLAN.md`의 방법을 그대로 쓴다 (pool FF+ST+SL, shrinkage k=5, 전역 평균은 새 split의 train 경기).
  - bank는 V3에서 고른 것을 쓴다. C는 정규화된 입력으로 train grouped CV에서 다시 고른다.
- **Test 1회**
  - 원래 입력과 정규화 두 갈래 모두 train+val로 다시 학습한다.
  - 사다리 AUC·BA·F1, 인접 칸 ΔAUC (paired bootstrap 2,000회), 정규화 − 원래 ΔAUC를 낸다.
  - P4의 전체 / 시즌 내 / 경기 내 AUC, 시점별 곡선, confusion을 낸다.

## 해석 기준 (미리 고정)
| 결과 | 해석 |
|---|---|
| 새 split 원래 P4가 B1보다 높음 (CI가 0을 넘음) | split 구성만 고쳐도 동작 단서가 상황을 넘는다 |
| 새 split 원래 P4의 전체 AUC ≈ 경기 내 AUC (차이 < 0.05) | 경기 효과가 더 이상 성능을 크게 깎지 않는다 |
| 정규화 − 원래 > 0 (CI가 0을 넘음) | split을 고친 뒤에도 경기 단위 정규화가 정보를 더한다 |
| P3 > P2, P4 ≈ P3 | 기존 FF–ST의 사다리 결론이 FF–SL에서도 재현된다 |

## 표기
"재분할 결과 (사후)". 이전 FF–SL 결과와 진단을 이미 알고 있는 상태에서 실행한다. 확증은 새 데이터(Cole·Ohtani·추가 시즌)에서 한다.
