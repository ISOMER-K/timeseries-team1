# 비교 선택지 줄이기 계획 (제안, 팀 확정 전) — 2026-11-26

> Darvish 의 "SL class" = **ST (sweeper)**. 결과 표기는 "FF vs ST (sweeper; SL class)".

## 1. 왜 줄이나
- 후보 조합: feature A/B × 정렬 선형/DTW × 구간 2개 (PKH→FS, PKH→BR* 직전) × delivery 단계 → 16–24개.
- validation 이 작다 (메인 FF 148 · ST 104). BA 는 투구 구성에 따라 대략 ±3%p 흔들린다.
- 조합을 많이 비교하면 **실력이 같아도 하나가 운으로 1등**처럼 보인다 → 성능 과대평가 + "그 조합이 낫다" 는 잘못된 결론.
- 그래서 **결과를 보기 전에** 기준을 정해 두고, 모델링은 main 1개 + 민감도 2–3개로 가져간다.

## 2. 축별 제안

| 축 | 언제 · 무엇으로 정하나 | 제안 |
|---|---|---|
| A안 (A8) vs B안 (C9) | RQ1 validation BA (미리 정한 모델 1개, 예: M4) + 구종 가린 점검 (결측 · 카메라 영향) | **하나만 남김**. 차이가 작으면 B 유지 (Notion 계획 원안) |
| 선형 vs DTW | 정렬 비교는 이미 끝남 (선형 main, DTW 는 투구 간 차이를 절반 넘게 지움) | DTW 는 남은 main 에 **민감도 1회** |
| PKH→FS vs PKH→BR* 직전 | 성능으로 고르지 않음 — 표본과 질문이 다름 (FS→BR 팔 동작 포함, FS 시점 해석 불가) | **민감도 1회**, `include_both_windows` (1,526 공통 투구) 에서만 비교 |
| affine 보정 | 이미 비교 (경기 간 차이 거의 안 줄어듦) | 민감도로만 (이미 제공) |
| delivery 단계 (전체 / slow 만 / 층별) | 선택지가 아니라 RQ3 해석 방식 | 남은 main 에만 적용 |

## 3. 미리 정해야 할 숫자 (팀이 RQ1 돌리기 전에 Notion 에 기록)
- A/B 비교에 쓸 모델 1개와 입력 블록 (예: M4, logistic + L2, C 는 train 경기 단위 CV 로).
- 선택 규칙 예시: `BA_A − BA_B ≥ 0.02` 이고 validation 경기 단위 bootstrap 95% 구간이 0 을 넘으면 A, 아니면 B.
  (0.02 는 예시값. 팀이 정함)
- 보조 기준: 카메라 영향 (경기 간 분산 비율). 현재 train 메인 중앙값 A8 0.35 vs C9 0.33, 최대 0.56 vs 0.51 (`qc/variants_summary.txt`).

## 4. 지켜야 할 것
1. 규칙을 먼저 기록 → 그 다음 validation 결과 확인.
2. test 는 남은 main 에 **한 번만**.
3. 버린 선택지와 이유, 비교한 조합 수를 보고서에 남긴다.

## 5. 제공된 데이터 (v8)
- B안 PKH→FS: `contract/matrices/` · A안 PKH→FS: `contract/matrices_A8_pkh_fs/` (같은 투구 · 같은 순서)
- 통구간: `contract/matrices_C9_pkh_br/` · `contract/matrices_A8_pkh_br/`
- DTW · 실제 시간축 shape: `features/fmpt_c9_shape_dtw.npz` · `features/fmpt_c9_shape_abs_time.npz` (C9 만. A8 DTW 가 필요하면 요청)
- 읽기: `contract/reader_variants_example.py`
