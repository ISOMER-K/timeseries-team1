# Darvish FMPT v10 — ST(sweeper) vs SL(slider) (전처리 담당 염준호, 2026-12-07)

v9 (`yu_darvish_fmpt_v9_final/` 의 `ff_vs_st` · `ff_vs_sl`) 와 **같은 run · 같은 기준 · 같은 파일 형식**으로 만든 세 번째 비교. v9 는 그대로 둠.
class_id: **ST 0 · SL 1** (`contract/matrices*/uid_order.csv`). 표기 열 `pitch_type_display` = "ST (sweeper)" / "SL (slider)".

## 1. 한눈에

| | 전체 `include_main` | **같은 시즌 2019–23 `include_main_same_season`** | 같은 경기 `include_main_same_game` |
|---|---|---|---|
| ST · SL | 578 · 458 (159경기, 두 구종 85) | **280 · 448 (107경기)** | 281 · 397 (85경기) |
| train | 378 · 311 | 178 · 307 | 172 · 263 |
| val | 104 · 82 | 48 · 82 | 48 · 72 |
| test | 96 · 65 | 54 · 59 | 61 · 62 |

- 통구간 PKH→BR* 직전 `include_brwin` C9 2,726 · A8 2,737. feature QC (train 메인) keep 54 · flag 19.
- 점검: 누수 0 · 메인 NaN 0 · roundtrip 32/32 · 구조 점검 통과.
- **ST 행은 v9 `ff_vs_st`, SL 행은 v9 `ff_vs_sl` 과 완전히 같음** (split · 최종 상태 · 분석 세트 · feature 값 확인).

## 2. 만든 방법
- run `yu_darvish_fmpt_v9` 그대로 (단계 1·2·4·3, ST · SL 모두 v6 잠근 기준으로 처리됨). bank `fmpt_c9_stsl_v1` (--types ST,SL).
- split = 창민님 split v2 − 과거 FML test 15경기 (v9 와 같음). 정상 범위 = train 118경기. FS [60, 282.057] ms · 발목 < 0.10 (v6 잠근 값).
- 실행: `bash preprocessing/fmpt_v11_run_darvish.sh ST SL fmpt_c9_stsl_v1 yu_darvish_fmpt_v10_st_vs_sl` (환경 `dummy/darvish_v9_env.sh`).

## 3. ⚠️ 이 비교만의 위험
1. **구종 = 추출 시기가 완전히 겹침**: ST 는 11/23 추출본, SL 은 11/26 따로 추출 (모델 · 설정 같음). FF vs SL 보다 직접적 — 추출 차이가 있으면 그대로 구종 차이로 보임.
   점검 (`qc/sl_vs_st_extraction_compare.txt`, 같은 시즌 · 60 fps): keypoint 신뢰도 0.880 vs 0.880, 단계별 탈락률 차이 ≤ 2.5%p, 메인 유지 30.9% vs 30.6% → **추출 품질 차이는 보이지 않음**. 그래도 해석 때 한계로 적을 것.
2. **시즌 혼재**: SL 메인 458 중 448 이 2019–23, ST 는 2016–17 이 47%. → **`include_main_same_season` 을 메인**, `include_main_same_game` 민감도, 전체는 참고.

   | 시즌 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
   |---|---|---|---|---|---|---|---|---|
   | ST 메인 | 67 | 203 | 28 | 68 | 19 | 67 | 65 | 61 |
   | SL 메인 | 0 | 1 | 9 | 129 | 47 | 67 | 124 | 81 |
3. split v2 는 FF · ST 기준 균형 → 같은 시즌 세트에서 ST 가 적음 (train 178 vs 307). 창민님 SL 고려 재분할 안 (12/1) 나오면 다시 돌림.
4. FS 조기 제외 (train bank): ST 16.6% · SL 12.8%. SL FS 영상 판독은 v9 결과 그대로 (`yu_darvish_fmpt_v9_final/ff_vs_sl/contract/FS_VIDEO_REVIEW_NOTE_ko.md`) → `include_sens_plant` 도 같이 볼 것.
5. test 가 작음 (같은 시즌 54 · 59) → 성능 차이는 경기 단위 신뢰구간과 함께.
6. **발목 높이 기준에서 SL 이 훨씬 많이 빠짐**: FS 시점 발목 높이 ≥ 0.10 제외로 ST 34% (874→578), SL 47% (866→458) 탈락.
   FS 시점 발목 높이 중앙값 (bank) ST 0.029 · SL 0.090. SL 투구에서 실제로 발이 늦게 닿는 것인지, 자동 FS 가 SL 에서 덜 정확한 것인지 구분 안 됨.
   → 메인과 함께 **`include_sens_no_height`** (발목 기준만 뺌: ST 874 · SL 866, 같은 시즌 561 · 856) 와 `include_sens_plant` (발 디딤 확실: ST 366 · SL 249) 결과를 같이 볼 것. 같은 규칙이 v9 FF vs SL 에도 적용돼 있음 (SL 458 이 같은 이유).
