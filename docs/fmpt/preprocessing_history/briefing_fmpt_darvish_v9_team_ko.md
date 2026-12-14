# 팀 브리핑 — Darvish FF vs ST(sweeper) · FF vs SL(slider) 공통 데이터 (전처리 담당 염준호, 2026-11-26)

자세한 내용은 결과 묶음 `yu_darvish_fmpt_v9_final/README_ko.md` 와 인수인계 `docs/handoff_fmpt_darvish_v9_ko.md`.

## 00. v9 추가 (11/27) — FF vs SL(slider)
- 팀 결정대로 **FF vs ST(sweeper)** 와 **FF vs SL(slider)** 를 둘 다 넘김: `ff_vs_st/` (= v8 그대로) · `ff_vs_sl/` (새로). FF 는 두 폴더에서 완전히 같은 투구 · 같은 값.
- SL 은 같은 파이프라인 · **같은 고정 기준** (SL 을 보고 다시 맞추지 않음). FF vs SL 메인 FF 950 · SL 458.
- **위험 1 (시즌)**: SL 은 2019–23 에만 있음, FF 의 절반은 2016–17 → FF vs SL 은 **`include_main_same_season` (FF 409 · SL 448) 을 메인**, `include_main_same_game` 을 민감도로.
- **위험 2 (SL 만 따로 추출)**: 추출 품질은 거의 같지만 FS 미검출 · fs_late 가 SL 에서 조금 많음. 추출 메타데이터는 모델에 넣지 말 것.
- 정정: "Darvish 원천에 SL 0개" 는 기존 추출본 기준이었음. 결과 표기는 "FF vs ST (sweeper)" / "FF vs SL (slider)" 로 구분.
- **SL FS 영상 판독 (11/27)**: QC 로 뺀 SL 은 판독 가능 7개 전부 실제로 틀림 (QC 정상 작동). 메인 SL 은 7/9 만 ±2 frame 안 (FF/ST 는 20/21) — 표본이 작아 판단 보류, FF vs SL 은 `include_sens_plant` 민감도도 같이 봐 주세요.
- 자세히: `docs/fmpt_sl_risks_20261127_ko.md`

## 0. v8 추가 (11/26 밤, 팀 피드백 반영)
- **ST 표기**: `pitch_class` 'SL' 은 코드 호환용. 사람이 읽는 이름은 `pitch_type_display` = "ST (sweeper; SL class)".
- **A안 feature (A8)**: 과거 FML RQ1 9개 − 손목 속도 = 8개. B안(C9)과 같은 좌표 · 구간 · 32점 · **같은 1,528 투구 · 같은 순서** → `contract/matrices_A8_pkh_fs/`. B안과 겹치는 건 4개.
- **PKH → BR* 직전 통구간** (C9 · A8): `contract/matrices_{C9,A8}_pkh_br/`. 표본 3,346 (FF 1,996 · ST 1,350) — 늘어난 1,820 은 FS QC 로 빠졌던 투구라서
  **구간 비교는 같은 투구 `include_both_windows` (1,526) 로**. FS→BR 팔 동작이 들어가 "FS 시점" 해석은 안 됨 → 비교 · 민감도용.
- 점검 (구종 · 성능 안 봄): 누수 0 · NaN 0 · 행렬 구조 OK. A안 화면 위치 · 회전 feature 는 카메라 영향이 조금 더 큼 (경기 간 분산 비율 중앙 0.35 vs 0.33).
- **선택지 줄이기 제안**: 모든 조합을 끝까지 가져가지 말고 main 1개 + 민감도 몇 개로. 기준은 RQ1 돌리기 전에 Notion 에 기록 → `docs/fmpt_variants_pruning_plan_20261126_ko.md`.

## 1. 지금 넘기는 것
- **메인 표본 FF 950 · ST(sweeper) 578 (161경기)** — train 666/378 · validation 148/104 · test 136/96. 표본은 반드시 `pitch_table.csv` 의 `include_main` 으로 고른다.
- feature: C9 (2D 각도 8 + 손목–골반 거리), PKH→FS 구간만. 모델별 입력 행렬 M1 · M2 · M3 · M4 · M5 · U 가 `contract/matrices/` 에 바로 있음 (`contract/reader_example.py` 참고).
- 경기 상황 M0b: `features/pitch_context_M0b_full.csv` (볼카운트 · 이닝 · 타자 좌우 · 아웃 · 주자 · 점수, 모두 투구 전).

## 2. Notion 계획과 다르게 한 것 (원문은 그대로 두고 결정 기록에 남김)
1. **ST(sweeper) 를 SL class 로 사용** (D-008): Darvish 원천에 SL 이 0개, 슬라이더 계열이 전부 ST. 결과에는 반드시 **"FF vs ST (sweeper; SL class)"** 로 표기 (`pitch_type_display` 열). 다른 투수의 SL 과 섞어 해석 금지.
2. **과거 FML test 15경기 제외** (D-016): Cole 선례대로. split 은 창민님 v2 를 쓰되 이 경기들만 뺌 (train 118 · val 25 · test 25 경기).
3. **FS 품질 규칙을 새로 만듦** (계획엔 세부 기준 없음, D-012 · D-014 · D-015 · D-019): FS→BR* 60–282 ms, FS 시점 발목 높이 < 0.10, coverage (연속 결측 ≤ 2 frame).
   모두 train 경기만 · 구종 가림 · 성능 보기 전에 고정.
4. **공식 구종과 다른 5투구 격리** (D-018, MLB statsapi 와 투구 단위로 대조).
5. **크기 기준을 투구 자기 몸통 길이로** (D-017): 원래 파이프라인은 같은 경기 다른 투구 값을 빌려 썼음.
6. 모든 영상 30 fps 로 처리 (시간 해상도 약 33 ms), 이벤트 검출은 평활화 좌표 · feature 는 평활화 전 좌표.
7. 궤적 정렬은 **선형(PKH=0, FS=1) 32점이 주**. DTW · 실제 시간축은 민감도로만 제공 (DTW 는 투구 간 차이를 절반 넘게 지움).
8. **카메라 보정(affine) 안 씀**: 해 봤지만 경기(카메라) 간 차이를 거의 못 줄였고, 평가 경기 투구까지 쓰는 처리라서.
9. 카메라 시점 혼재는 원천이 전부 unknown 이라 점검 불가.

## 3. 작업 들어가기 전에 알아야 할 것
- **FS 는 영상으로 확인함**: 메인 세트 자동 FS 가 사람 판독과 ±2 frame 안 95% (21개 중 20). QC 로 뺀 투구는 대부분 실제로 FS 가 틀려서 뺀 게 맞음. 단 1인 판독 · 표본 작음.
- **표본 손실과 구종 구성 변화**: feature 있는 투구의 약 51% 만 메인에 남음. SL 비율이 40% → 37.8% 로 줄고, 60 fps 시즌(2018–23)이 더 많이 빠짐.
  → 결과를 민감도 세트 `include_sens_no_height` · `include_sens_plant` 로도 같이 보고해 주세요. 지표는 BA.
- **delivery(quick / slow) 가 자세를 크게 바꾼다 (B13)**: 슬라이드 스텝(quick)은 PKH 에서 무릎이 훨씬 덜 올라감. 주자 있을 때 67% quick.
  메인 SL 비율 quick 42.2% vs slow 35.1% → 구종 차이 일부가 delivery 차이일 수 있음. `delivery_style_proxy` 로 층별 결과를 볼지 **성능 보기 전에** 정해 주세요.
  (이 열은 pose 에서 계산한 값이라 M0b 입력에는 넣지 않음)
- **두 구종이 다 있는 경기**는 train 90 · val 19 · test 23 경기. RQ2 경기 내 비교의 최소 투구 수 기준은 RQ2 담당이 평가 전에 정해야 함 (`game_class_support_main.csv`).
- feature 단위가 섞여 있음 (도, 몸통 길이, 초). 표준화 · 결측 처리는 **train 에서만 fit**. 입력 금지 열 (`NOT_model_inputs.txt`: FS→BR* 시간, FS 방식, QC 열, 이벤트 index 등)은 넣으면 누수.
- U 는 실행 지침대로 32점 궤적 위의 요약으로 행렬을 만들었음. bank 의 `summ_*` (frame 요약) 은 대안.
- 겹치는 feature 3쌍 (|r| > 0.98) 은 RQ2 다중비교 묶음에서 같은 신호로 취급 권장 (`qc/feature_qc_train.csv`).
- 과거 FML RQ1 의 9개 feature 와 C9 는 4개만 겹침 (`contract/c9_vs_past_rq1_mapping.csv`).
- Cole · Ohtani 는 아직 처리 안 함 (데이터 위치 확인 후 같은 절차).

## 4. 담당별로 먼저 볼 파일
- 지혜님 (RQ1 · RQ2): `README_ko.md` → `pitch_table.csv` · `features/fmpt_c9_shape.npz` · `game_class_support_main.csv` · `qc/class_mix_by_factor.csv`
- 창민님 (split · RQ3): `contract/matrices/` + `reader_example.py` · `features/pitch_context_M0b_full.csv` · `development_games.csv` (split 을 다시 만들면 전처리도 새 run 이름으로 다시)
- 동후님 (통합): Notion 결정 D-008 – D-019 · 인수인계 페이지 맨 위 갱신 절들 · `docs/fmpt_plan_revision_candidates_20261126_ko.md`
