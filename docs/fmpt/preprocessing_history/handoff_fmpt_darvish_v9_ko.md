# 인수인계 (연구자용): Darvish FF–SL 데이터 연결 · 전처리 · 공통 feature (FMPT, v9)

- 작성: 염준호 / Claude · 2026-11-26 · 작업 ID `YJH-Claude-FMPT-DARVISH-20261126`
- 범위: 역할 분담 4.1 "데이터 연결부터 공통 feature 전달까지" 중 **Yu Darvish FF vs ST(sweeper) · FF vs SL(slider)**. Cole · Ohtani 는 아직 안 함.
- 최신 결과 묶음: `data/delivery/yu_darvish_fmpt_v9_final/` (README_ko.md 부터. FF vs ST 는 `ff_vs_st/` = v8). v8 · v7 · v6 는 보존
- AI agent 용 상세 문서 (구현 · 함정 · 변수): `docs/handoff_fmpt_darvish_v9_ai_en.md`
- 이 문서는 연구 로그처럼 "무엇이 문제였고, 무엇을 골랐고, 왜 골랐고, 어떻게 구현했는지" 를 순서대로 적었다.
  모델 성능은 한 번도 보지 않았다 (모든 기준은 성능을 보기 전에 정해서 고정).

---

## 0. 한 줄 요약

Darvish FF 2,443 · ST(sweeper, SL class) 1,618 투구를 실제 경기 ID(`game_pk`) 와 연결하고, 과거 FML test 경기 15개를 뺀 뒤,
PKH → FS 구간만으로 C9 feature 73개를 만들었다. 품질 기준(QC)은 train 경기만으로, 구종을 가리고, 성능 보기 전에 고정했다.
**메인 분석 표본 (v7): FF 950 · SL 578 (train 666/378 · validation 148/104 · test 136/96), 161경기.** (아래 2–5절의 일부 수치는 v6 기준)

---

## 0-3. v9 갱신 (11/27) — FF vs SL(slider) 추가

팀 결정: Darvish 는 FF vs ST(sweeper) 와 FF vs SL(slider) **둘 다**. 새 SL 데이터(11/26 따로 추출, 1,642개)에 같은 파이프라인 · 같은 고정 기준 적용.
결과 묶음: `data/delivery/yu_darvish_fmpt_v9_final/` — `ff_vs_st/` (= v8 그대로) · `ff_vs_sl/` (새로) · `pitch_table_all.csv` (합친 표) · README_ko.md.
**분석 전에 `docs/fmpt_sl_risks_20261127_ko.md` (위험 2가지 + 전처리 후 확인 결과) 를 꼭 읽을 것.**

- 정정: "Darvish 원천에 SL 0개 (D-008)" 는 **기존 추출본(FF · ST · FC · SI 만 추출)** 기준이었다. D-008 (ST 를 SL class 로 쓰는 FF vs ST) 은 그대로 유효.
- run `yu_darvish_fmpt_v9` (config `config_yu_darvish_fmpt_v9.yaml`, manifest `data/raw/manifest_ids_ffstsl_v9.csv`, SL keypoint `data/raw/keypoints_sl/`).
  단계 1 · 4 는 `preprocessing/fmpt_locked_stages.py` 로 실행 — 투구 집단에서 계산하던 기준(단계 1 no_motion 분위수 · 경기별 화면 위치, 단계 4 정상 범위)을 v6 값으로 고정.
  → FF · ST 의 단계 1 판정 · 단계 2 정제 · 단계 4 이벤트 · 단계 3 pose 가 v6 와 완전히 같음을 확인.
- bank `fmpt_c9_ffsl_v1` (`--types FF,SL --class-map FF:FF,SL:SL`), FS 규칙은 `--method fixed --fixed-ms 282.057 --lower-ms 60 --max-ankle-height 0.10` (= v6 lock 값, 다시 맞추지 않음).
  전달 묶음 · contract extras 는 원본 코드를 고치지 않으려고 `_v9` 복사본 (환경변수 `FMPT_CMAP=FF:FF,SL:SL` · `FMPT_MANIFEST` · `FMPT_PICKLEBOT`).
  나머지(plan_contract · prep · alignment · feature_qc · context_confound · variants) 는 기존 코드 그대로. 보조 파일은 `fmpt_v9_assemble.py`, 마무리 `fmpt_v9_finalize.py`.
- FF 는 두 비교에서 split · 최종 상태 · 분석 세트 · 모든 행렬 값이 완전히 같음 (확인).
- FF vs SL 메인 FF 950 · SL 458 (164경기). **시즌 혼재 때문에 메인 권장 = `include_main_same_season` (2019–23, FF 409 · SL 448)**, 민감도 `include_main_same_game` (FF 414 · SL 432).
- SL 경기 상황(M0b): PickleBot 원천 행이 없어 statsapi 로 같은 형식 (`data/raw/picklebot_darvish_rows_ffsl_v9.csv`, FF/ST 에서 두 원천 100% 일치).
**SL FS 영상 판독 결과 (11/27, 염준호 1인, train SL 40 = 메인 20 + QC 로 뺀 20, QC 상태 가림)**
- QC 로 뺀 SL: 판독 가능 7개 **전부 실제로 틀림** (−9 −9 +4 · +3 +4 +5 · +3 frame) → QC 규칙이 SL 에서도 제대로 작동.
- 메인 SL: 판독 가능 9개 중 **7개 (78%)** 가 ±2 frame 안. FF/ST 메인 (20/21, 95%) 보다 낮고, 틀린 2개는 자동 FS 가 늦음 (+4 · +8).
  표본이 작아(9개) 진짜 차이인지 판단 불가 → 실행 지침 기준(≥ 90%)은 SL 에서 **확인 못 함**. 발 안 보임 60%.
- 권장: FF vs SL 결과는 `include_sens_plant` 민감도도 같이 보고. 필요하면 SL 메인 표본을 늘려 추가 판독.
- FF vs SL 에서 다시 계산: DTW 기준 궤적 (train 메인 FF+SL, label 안 읽음) · feature QC (keep 54 · flag 19 · 제외 0). affine 은 안 함. SL FS 영상 판독은 위 결과 참고.
- SL 품질: 추출 품질 지표는 같은 시즌 FF 와 거의 같음. FS 미검출 +3.4%p · fs_late +2.4%p → 메인 유지 30.9% vs 34.7%.

## 0-2. v8 갱신 (11/26 밤) — 팀 피드백 반영: ST 표기 · A안 feature · PKH→BR* 직전 통구간

> **구종 표기 주의**: Darvish 의 "SL class" 는 실제로는 **ST (sweeper)** 다. 결과 · 그림 · 표 · 발표에는
> **"FF vs ST (sweeper; SL class)"** 로 적는다. 코드 호환 때문에 `pitch_class` 값은 'SL' 로 두고, 사람이 읽는 이름은
> `pitch_type_display` 열 (`pitch_table.csv` · 모든 `uid_order.csv` · `label_mapping.csv`). 다른 투수의 SL(일반 슬라이더)과 같은 구종으로 섞어 해석하지 않는다.

결과 묶음: `data/delivery/yu_darvish_fmpt_v8_final/` (= v7 + 아래 추가. v7 메인 표본 · B안 feature · 기존 파일 값은 그대로).
코드: `preprocessing/fmpt_variants.py` (feature 생성 · 점검) → `preprocessing/fmpt_v8_finalize.py` (표기 · 표본 열 · registry).

| 추가 | 내용 | 위치 |
|---|---|---|
| **A안 feature (A8)** | 과거 FML RQ1 (Cole) 9개에서 손목 속도(`spd_throw_wrist`) 를 뺀 8개: `throw_elbow_angle` · `lead_knee_angle` · `throw_shoulder_angle` · `proj_trunk_tilt_deg` · `bc_throw_wrist_x` · `bc_throw_wrist_y` · `shoulder_dx` · `throw_wrist_pelvis_dist`. 식은 과거와 같음 (`s8_features`). 좌표 · 구간(PKH→FS) · 선형 32점 · 표본은 B안(C9)과 똑같이 → **같은 1,528 투구 · 같은 순서**. B안과 겹치는 feature 4개 | `contract/matrices_A8_pkh_fs/` (M1 8 · M2 16 · M3 24 · M4 280 · M5 281 · U 56), `features/variants/A8_pkh_fs_*` |
| **통구간 PKH → BR* 직전** | FS 로 나누지 않고 PKH 부터 BR* 바로 앞 frame 까지. C9 · A8 둘 다. 대상 = PKH→BR* 가 train 정상 범위 안(`ok_pkh_br`). FS 품질 규칙은 안 씀. 같은 coverage 규칙 · 과거 FML test 경기 · 구종 불일치는 그대로 제외 | `contract/matrices_C9_pkh_br/` (M1 9 … M5 316), `contract/matrices_A8_pkh_br/`, `features/variants/*_pkh_br_*` |
| 표본 열 | `include_brwin_C9` · `include_brwin_A8` · `brwin_stage_*` · **`include_both_windows`** (메인과 통구간 둘 다 들어간 1,526 투구) | `pitch_table.csv`, 각 `uid_order.csv` |
| registry · 읽기 예시 · 점검 요약 | 변형 feature 정의 · 시점 · 선택 열 | `features/variants/variants_registry.csv`, `contract/reader_variants_example.py`, `qc/variants_summary.txt` |

**표본 수**

| | 전체 | FF | ST(SL class) | 경기 | train / val / test |
|---|---|---|---|---|---|
| PKH→FS 메인 (B안 · A안 공통, `include_main`) | 1,528 | 950 | 578 | 161 | 1,044 / 252 / 232 |
| 통구간 C9 (`include_brwin_C9`) | 3,346 | 1,996 | 1,350 | 168 | 2,330 / 508 / 508 |
| 통구간 A8 (`include_brwin_A8`) | 3,353 | 1,998 | 1,355 | 168 | 2,334 / 510 / 509 |
| 두 구간 공통 (`include_both_windows`) | 1,526 | 948 | 578 | | 1,043 / 252 / 231 |

**꼭 알아야 할 것**
- 통구간 표본이 두 배 넘게 큰 이유: 늘어난 1,820 투구는 **FS 품질 검사로 빠졌던 투구**다 (통구간은 FS 가 필요 없음). 그래서 통구간과 PKH→FS 성능을 그대로 비교하면
  "구간 차이" 와 "표본 차이" 가 섞인다 → **구간 비교는 `include_both_windows` 로** (같은 투구). 통구간 ST 비율 40.3% (메인 37.8%).
- 통구간에는 FS→BR* 팔 동작이 들어간다 → "FS 시점에 이미 구별되나" 해석은 불가. Notion 원 계획은 FS→BR 을 넣지 않기로 했으므로 **비교 · 민감도용**. 끝점은 BR* 직전 frame (BR* 자체와 그 뒤는 안 씀). 길이 중앙값 968 ms.
- A안의 4개 (trunk tilt · 손목 x/y · 어깨 x 간격) 는 화면상 위치 · 회전 기반이라 카메라 영향이 조금 더 크다:
  train 메인 경기 간 분산 비율 중앙값 A8 0.35 vs C9 0.33, 최대 A8 0.56 (`bc_throw_wrist_x@PKH`) vs C9 0.51. A/B 선택 때 보조 기준으로 참고.
- 점검: 누수 (끝 frame 뒤 좌표를 지우고 다시 계산해도 같음) 3개 변형 모두 차이 0 · delta / 끝점 / 행렬 중첩 OK · 선택 표본 NaN 0 · A8 PKH→FS 는 B안과 같은 UID · 같은 순서. 구종 label · 성능은 보지 않음.
- 선택지 줄이기 (팀 논의 중 제안): 모든 조합을 끝까지 가져가지 않고 main 1개 + 민감도 몇 개로. 기준은 결과 보기 전에 Notion 에 기록 → `docs/fmpt_variants_pruning_plan_20261126_ko.md`.

## 0-1. v7 갱신 (11/26 저녁) — Notion 첨부 실행 지침 산출물 계약 전부 반영

Notion [FMPT 연구계획·담당별 실행 지침] 첨부 `FMPT_agent_execution_plan_20261122.md` 의 T01 · T02 · T04 (준호 담당) 를 파일 이름 · 필수 열까지 대조해
빠진 것을 모두 만들었다. 결과 묶음: `data/delivery/yu_darvish_fmpt_v7_final/` (`contract/` 폴더).

| 지침 | 새로 한 것 | 결과 |
|---|---|---|
| T01 identity | MLB statsapi 경기 기록(feed/live)으로 **투구 단위 정확 연결** (브라우저로 183경기 받음 → `data/raw/meta_v2/statsapi/darvish_statsapi_pitch_feed.csv`) | play_id 4,061/4,061 · game_pk 전부 일치 · 타석/투구 번호 확보 |
| T01 label | 원천 구종 vs 공식 구종 대조, 충돌은 **격리** (D-018) | FF→SI 4 · ST→SL 1 → `label_conflict` (모든 세트 제외) |
| T01 산출물 | `cohort_manifest.csv` (지침 열 · `class_id` FF=0/SL=1) · `identity_audit.csv` · `asset_map.csv` (중복 자산 0) · `cohort_counts.csv` (+ 섞인 경기 132 · 한 구종 경기 29) · `source_manifest.json` · `exposure_registry.csv` | |
| T04 coverage | 지침 제안값 그대로 (결측 · 보간 연속 ≤ 2 frame, 유효 phase ≥ 80%), train 메인 통과율 98.2% 확인 후 잠금 (D-019) | 메인에서 38투구 제외 → **메인 FF 950 · SL 578** |
| T04 registry | 지침 필수 열 전부 (`source_name`, `future_dependency`, `valid_rule`, `interpolation_rule`, `predictor_allowed` 등) | `contract/feature_registry.csv` (100행) |
| T04 행렬 | M1 9 · M2 18 · M3 27 · M4 315 (phase-major) · M5 316 (duration_ms) · U 63 (**지침대로 32 phase 위의 mean · SD · min · max**) | `contract/matrices/` + `uid_order.csv` + `representation_manifest.json` |
| T04 점검 | delta = FS − PKH · M3⊂M4⊂M5 · phase 끝점 = PKH/FS 값 · 32투구 원본→정제→정규화→feature 왕복 · 금지 열 없음 | 전부 통과 (`structural_checks.json`, 왕복 32/32) |
| T02 문서 | `qc_rules.yaml` · `availability_audit.csv` · `event_qc_report.md` | |
| T02 영상 판독 | 무작위 60 (FF 30 · SL 30, 57경기) + 위험 20, 구종 · 자동 결과 가림, 판독 염준호 (도구 `contract/fs_video_review/fs_review_tool.html`). AI 판독은 해상도 · 시점 때문에 쓰지 않음 | **메인 세트 ±2 frame 95% (20/21, FF 13/14 · SL 7/7)**, QC 로 뺀 투구 24/26 이 실제로 틀림, 발 안 보임 41%. 자동이 중앙값 1 frame 늦음 |
| M0b | statsapi 로 아웃 · 주자 · 점수 추가 (`features/pitch_context_M0b_full.csv`) | PickleBot count · 이닝 · 타자 좌우와 100% 일치. **delivery 근사 검증**: 주자 없음 97% slow, 주자 있음 67% quick |

- **C9 ↔ 과거 RQ1 9개 대응** (역할분담 md §3 · 실행 지침 §3 요구): 과거 Cole RQ1 9개 (jihye@ae432b0 `feature_scope.csv`) 중 C9 와 겹치는 것 4개
  (throw_elbow · throw_shoulder · lead_knee 각도, 손목–골반 거리), 과거에만 있는 것 5개 (몸통 기울기, 골반 기준 손목 x · y, 어깨 dx, 손목 속도),
  C9 에만 있는 것 5개 (glove 팔꿈치 · 어깨, 앞 · 뒤 엉덩이, 뒷무릎). 겹치는 4개도 좌표(보정 · 크기 기준) · 구간(PKH→BR* vs PKH→FS) · 시간축(DBA vs 선형)이 다름.
  → `contract/c9_vs_past_rq1_mapping.csv`
- 읽는 법 · 예시: `contract/reader_example.py` (모델별 행렬 · train/test 고르기 · frame 단위 · M0b 열).
- 코드: `preprocessing/fmpt_plan_contract_prep.py` (구종 대조 · coverage), `fmpt_delivery_package.py` (6번째 인자 = 추가 제외 목록),
  `fmpt_plan_contract.py` (지침 산출물), `fmpt_fs_review_eval.py` (판독 집계). v6 묶음은 보존.
- 다시 계산한 것: framewise · lineage · 측정 품질 · feature QC · 혼재 점검 · 정렬 비교 · 보정 비교를 v7 메인 기준으로 (값 차이 0.01 수준).

---

## 1. 결과물 (분석 담당 · 분할 담당에게 넘기는 것)

| 요청받은 것 | 파일 (`yu_darvish_fmpt_v6_final/`) |
|---|---|
| 투구–경기 연결표 (중복 · 결측 · 충돌) | `pitch_table.csv` (4,061 투구 전부), `link_audit.csv` |
| class · 경기별 QC 전후 수량 | `qc_counts_by_class.csv`, `qc_counts_by_season.csv`, `qc_counts_by_game.csv` |
| 제외 기록 | `exclusion_log.csv` (처음 걸린 단계와 사유) |
| 공통 feature 와 정의서 | `features/fmpt_c9_scalar.csv`, `features/fmpt_c9_shape.npz`, `features/fmpt_c9_registry.csv` (+ `_extras.csv`) |
| frame 단위 feature · time map | `features/fmpt_c9_framewise.npz` |
| 정렬 후보 (A 주 · B DTW · C 실제 시간) · reference | `features/fmpt_c9_shape_dtw.npz`, `fmpt_c9_shape_abs_time.npz`, `alignment_reference_train.npz`, `qc/alignment_*` |
| lineage · run 정보 · 구종 매핑 | `lineage.csv`, `run_metadata.json`, `label_mapping.csv` |
| 관절 × 구간 × 경기 측정 품질 · 투구별 이상 신호 | `qc/pose_quality_joint_phase_game.csv`, `qc/pose_quality_pitch_flags.csv` |
| 모델 입력 허용 / 금지 목록 | `features/model_input_allowlist.csv` (73개), `features/NOT_model_inputs.txt` |
| M0b 경기 상황 | `features/pitch_context_M0b.csv` |
| RQ2 경기별 구종 수 | `game_class_support_main.csv` |
| feature 품질 점검 · 혼재 점검 | `qc/feature_qc_train.csv`, `qc/class_mix_by_factor.csv`, `qc/confound_report.txt` |

분석 표본은 `pitch_table.csv` 의 `include_main` (메인) 으로 고르고, 민감도는 `include_sens_*` 열로 고른다.

---

## 2. 진행 순서와 고민 · 선택 (연구 로그)

### 2.1 구종 정의 — ST 를 SL class 로 (D-008)
- 문제: Notion 은 FF–SL 비교인데, Darvish 원천 데이터에는 SL 이 0개이고 슬라이더가 전부 `ST`(sweeper) 로 들어 있다.
  D-007 은 "SL/ST 를 임의로 합치지 않는다" 고 했다.
- 선택: Darvish 한정으로 **ST = SL class**. 합치는 게 아니라 SL 이 아예 없어서 ST 가 슬라이더 계열 전부이기 때문.
  원본 값은 `pitch_type_raw` 에 보존. 다른 투수에는 일반화하지 않는다 (Cole · Ohtani 는 원천 값을 다시 확인해야 함).

### 2.2 실제 경기 ID (`game_pk`) — MLB statsapi 등판 기록으로 맞춤 (D-009)
- 문제: 데이터셋에는 날짜만 있고 검증된 `game_pk` 가 없었다. Notion §2 는 pitch–video–game_pk 연결 검증을 요구.
  날짜만으로 경기를 묶으면 더블헤더 같은 경우 틀릴 수 있다.
- 선택: MLB statsapi 의 Darvish 등판 기록(2016–2023 gameLog) 에서 날짜 → game_pk 를 찾고, 3가지로 교차 확인
  (홈/원정 ↔ PickleBot 이닝 Top/Bot, 날짜별 클립 수 ≤ 그 경기 투구 수, 클립 `playId` 가 그 경기 play-by-play 에 실제로 있음). **183/183 통과.**
- 구현: 데이터셋 원본 3곳(`raw/manifest.csv`, `metadata/candidate_manifest.csv`, `catalog/pitches.parquet`) 에 직접 채움
  (사용자 지시, 백업 `*_backup_20261125.*` 보존). parquet 은 다른 열을 건드리지 않도록 game_pk 열만 다시 쓰는 방식.
- 자세히: `docs/gamepk_matching_20261125_ko.md`

### 2.3 프레임 속도 — 전부 30fps 로 (D-010)
- 사실: 2016–17 은 30fps, 2018–23 은 60fps 영상. fps 와 시즌이 완전히 겹친다.
- 선택: 원래 계획대로 **모든 영상을 30fps 로 낮춰 하나의 세트로**. 60fps 를 따로 메인 · 보조로 나누지 않음.
- 대가: 시간(M5) · 궤적의 해상도가 약 33 ms. FS→BR* 같은 간격 값이 33.3 ms 단위로만 나온다 (2.6 B2 참고).

### 2.4 split — 분할 담당(창민님) v2 사용 (D-011), 전처리는 대조만
- split 은 분할 담당 업무(T03). 전처리 쪽은 투구 목록 · game_pk 를 넘기고, 받은 split 을 대조했다.
- 받은 것: `Yu_Darvish_FF_ST_game_stratified_v2` (경기 단위, 시즌 · 구종 층화, train 128 · val 27 · test 27, Development = train).
- 대조: 한 경기가 두 split 에 들어간 경우 0, game_pk · 구종 충돌 0.
- 해석: 같은 시즌의 다른 경기가 train/test 에 같이 있음 → "같은 투수의 **새 경기**" 일반화이지 "미래 시즌" 일반화가 아니다.
  Notion 연구 질문이 "새 game 예측" 이므로 v2 가 주 평가 (B5 결정).

### 2.5 과거 FML test 경기 제외 (D-016)
- 문제: 과거 RQ3(FML) 에서 test 로 쓴 Darvish 15경기가 이번 split 에 들어가 있었다 (train 10 · val 2 · test 2 · split 밖 1).
  출처: Git `cm@ff6a1f8` 의 `test_predictions_target_free.csv`. 15경기 모두 우리 game_pk 와 독립적으로 일치.
- 고민: FML target 은 공 위치라 구종 정답 노출은 아니다. 그래도 이미 결과를 본 경기.
- 선택: Cole 때 팀 선례(노출 경기를 코호트에서 제거)대로 **15경기 245투구 제외**. 나머지 split 배정은 그대로.
  제외 후에도 split 비율 ≈ 70/15/15, split 별 SL 비율 39.1/41.3/41.8% 로 거의 그대로라 split 을 다시 만들 필요는 없다고 판단
  (다시 만들지는 분할 담당 판단, 만들면 스크립트로 몇 분이면 재계산).

### 2.6 이벤트 · 품질 기준 (가장 고민이 많았던 부분)

분석 구간은 Notion 대로 **PKH(무릎 최고점) → FS(앞발 착지)** 만. FS 이후는 쓰지 않는다.
BR*(손목 속도 최고점, 공 놓는 순간의 대리값) 은 **품질 확인에만** 쓰고 모델 입력에는 절대 넣지 않는다.

**(a) FS 품질 기준 (D-012)** — FS 를 잘못 찍은 투구 걸러내기
- 아이디어: 정상이라면 FS 와 BR* 사이 시간이 일정 범위에 있다. 너무 길면 FS 가 너무 일찍 찍힌 것.
- 선택: FS→BR* ∈ **[60, 282.1] ms** 만 남김. 위쪽은 train 경기만으로 robust 식(중앙값 133.5 + 3 × robust SD 49.5) 으로 계산,
  구종을 가리고(구종 섞어서 계산), 성능 보기 전에 고정 (`fs_rule_locked.json` — 덮어쓰기 거부).
- 아래쪽 60 ms (B2): robust 대칭식은 −15 ms 가 나와 의미가 없었다 (분포가 오른쪽으로 긺).
  train 투구를 구종 가린 채 눈으로 보니 60 ms 미만 20개 중 13개가 FS 오류 → 60 ms.
  오후에 train 만으로 다시 확인: 30fps 라 값이 33.3 ms 간격 → train 5% 분위수(33.4 ms) 미만을 빼도 **똑같은 투구가 빠진다**. 그래서 유지.

**(b) BR* 범위 밖 투구 구제 (D-013)** — 원래 파이프라인은 PKH→BR* 가 정상 범위 밖이면 정규화 자체를 안 했다.
  FMPT 는 PKH→FS 만 쓰므로, PKH→FS 가 정상이면 살려서 feature 는 만들되 **메인에서는 제외**, 민감도(`include_sens_rescued`) 로만.

**(c) 정상 범위 계산 방식 (D-014, B4)** — 원래 파이프라인은 시즌별 정상 범위를 **전체 데이터**로 계산했다 → Notion 원칙(학습 경기만) 위반.
  train 경기만으로 바꿨더니, 30fps 단위 때문에 robust SD 가 1프레임으로 뭉개져 범위가 너무 좁아짐(구제 535개).
  → **최소 SD 3프레임(0.1 s)** 을 둬서 해결 (구제 37개).

**(d) FS 착지 확인 — 발목 높이 (D-015, B1′)**
- 발견: FS 를 찾는 규칙이 두 개다. 기본 규칙(`ankle_plant`) 이 실패하면 보조 규칙(`ankle_speed`) 을 쓰는데,
  보조 규칙 FS 의 63% 는 FS 시점에 **발이 아직 떠 있었다** (착지 전 잠깐 솟은 지점을 FS 로 찍음). 구종별로 비율이 달랐다 (FF 33% vs SL 41%).
  위 (a) 기준 안쪽이라 걸러지지 않았다.
- 시도 1 (B1, 불합격): FS 규칙 자체를 고치기 (착지 높이 근처에 몇 프레임 머물 때만 FS) → 키포인트 떨림 때문에 FS 못 찾는 투구가 431 → 2,240 으로 폭증. **반영 안 함.**
- 선택 (B1′ 안 b): 규칙은 그대로 두고, FS 시점 앞발목이 착지 위치보다 **몸통 길이 0.10 이상 위면 메인 제외**.
  기준 0.10 은 train 경기의 기본 규칙 FS 높이(99% 분위수 0.069) 보다 위라서 정상 착지는 안 걸림을 확인 후 고정.
  fps 별로도 확인 (B10): 30fps 0.061 · 60fps 0.071, 둘 다 0.10 미만.
- 대가: 가장 많이 빠지는 단계 (656투구). SL 이 조금 더 빠져 메인 SL 비율 40.0% → 37.7%, 60fps(2018–23) 가 더 많이 빠짐.
  → 민감도 `include_sens_no_height`(이 기준 빼기), `include_sens_plant`(기본 규칙 FS 만) 를 결과에 같이 보고해 달라.

### 2.7 feature (C9) — Notion 기본안 그대로
- 9개 신호: 2D 관절 각도 8개 (던지는/글러브 팔꿈치 · 어깨, 뒤/앞 엉덩이 · 무릎) + 던지는 손목–골반 거리.
- 블록: KeyPose @PKH · @FS (M1 · M2), Delta FS−PKH (M3), 32점 궤적 (M4), PKH→FS 시간 (M5), mean/SD/min/max (U). 총 73개.
- 평활화 전 좌표, 원점 = PKH 골반, 단위 = 몸통 길이. 데이터에서 학습하는 값이 없다 → 표준화 등은 분석 쪽에서 train 으로만 fit.
- **크기 기준 (B7, v6)**: 준비 자세가 안 잡힌 투구는 원래 "같은 경기 다른 투구들의 중앙값" 을 빌려 썼다.
  Notion §3 "투구별 고정 torso scale" 에 맞게 **투구 자기 PKH 몸통 길이** 로 바꿨다. 951투구의 손목–골반 거리만 평균 5% 바뀜.
- 누수 점검: FS 이후 frame 을 지우고 다시 계산해도 3,198/3,198 투구 값이 같다.
- feature 품질 점검 (B8, train · 메인 · 구종 가림, 기준 미리 고정): 제외 0, 표시 18 (중복 3쌍, 극단값). 입력은 그대로.

### 2.8 혼재 점검 · M0b (Notion §2, §8)
- Notion §2 "camera / delivery / count 가 구종과 섞였는지 확인".
  - camera: 원천 `camera_view` 가 전부 unknown → **점검 불가** (그대로 기록).
  - count · 타자 · 이닝 · 시즌: PickleBot 원천 행으로 집계. 메인 SL 비율 count even 41.6% vs ahead 31.9%, 시즌 28–50%. 약한 차이.
  - **delivery (B13, 새 발견)**: 슬라이드 스텝(quick) 은 PKH 에서 무릎이 훨씬 덜 올라간다
    (앞무릎 각도 > 80° 가 quick 의 81%, slow 의 2%). 메인 SL 비율 quick 41.8% vs slow 35.3%.
    → 구종 차이의 일부가 delivery 차이일 수 있다. **분석 담당이 delivery 층별 결과를 같이 볼지 정해야 한다.**
    quick/slow 는 onset→PKH 길이로 나눈 근사(미검증). 주자 정보가 있으면 검증 가능하나 PickleBot 에 없다.
- M0b (투구 전 경기 상황): balls · strikes · 이닝 · 초/말 · 타자 좌우 (결측 0). 아웃 · 주자는 없음.
  `pitch_result`, 구속 · 회전은 사후 정보라 금지.

---

## 3. 수량 흐름 (FF / SL)

| 단계 | 남은 FF | 남은 SL | 비고 |
|---|---|---|---|
| 원본 | 2,443 | 1,618 | 183경기 |
| 과거 FML test 경기 제외 | 2,297 | 1,519 | 168경기 |
| 키포인트 있음 | 2,238 | 1,475 | |
| s1 선택 통과 | 2,163 | 1,432 | |
| 이벤트 검출 | 2,106 | 1,401 | |
| FS 있음 | 1,868 | 1,222 | |
| PKH→FS 정상 | 1,803 | 1,193 | = feature 있음 |
| key pose 결측 없음 | 1,795 | 1,193 | |
| BR 구제 아님 | 1,773 | 1,180 | |
| FS→BR* ≤ 282.1 ms | 1,463 | 982 | |
| FS→BR* ≥ 60 ms | 1,326 | 885 | |
| FS 발목 높이 < 0.10 | **968** | **587** | 메인 |

---

## 4. Notion 원래 계획과 달라진 점 (전체) — 원문은 수정하지 않고 기록만 추가

기준 원문: [연구 설계와 실험 방법] 11/24 갱신본, [결정한 내용과 남은 선택] D-001–D-007. 상태: 결정 = 사용자 결정으로 바꿈 · 기록 = 알고 있어야 하는 차이 · 미완 = 계획대로 못 함.

| # | Notion 원래 계획 | 실제로 한 것 | 상태 |
|---|---|---|---|
| 1 | D-007: SL/ST 를 임의로 합치지 않음 | Darvish 는 원천 SL 0 → **ST = SL class** (Darvish 한정) | 결정 D-008 |
| 2 | §2: pitch_uid–video_id–**verified game_pk** join | Statcast join 이 없어 statsapi 등판 기록 날짜 매칭 + 3중 검증, 데이터셋 원본에 기록 | 결정 D-009 |
| 3 | 실행 순서 T01 → T09 → T03/T02 → T04 | T04 bank 를 split 전에 먼저 만듦 (투구 단위 계산이라 fit 없음). QC 고정만 split 후 | 기록 (순서만 다름) |
| 4 | §2: split 비율 · 최소 game 수 임의로 정하지 않음 | 분할 담당 v2 (시즌 · 구종 층화, 같은 시즌이 여러 세트에) — "새 game" 일반화, 미래 시즌 아님 | 결정 D-011 · D-017 |
| 5 | T03: 과거 test 노출 정리 | 과거 FML test 15경기 코호트 제외, 나머지 split 배정 유지 (선례는 split 전 제거, 이번엔 split 후 제거) | 결정 D-016 |
| 6 | §2: camera / delivery / count 혼재 확인 | delivery · count · 타자 · 이닝 · 시즌 확인. **camera 는 원천이 전부 unknown 이라 못 함**. delivery 혼재 발견 (B13) | 부분 미완 |
| 7 | §2: 한 class 만 있는 game · fold 의 metric 규칙 사전 명시 | 전처리는 경기별 구종 수 표만 제공. 규칙은 RQ2 · RQ3 담당이 정해야 함 | 미완 (다음 담당) |
| 8 | §3: 원본 17관절 x/y/conf · timestamp · frame index ↔ 정제 12관절 · mask 연결 | 원본 17관절은 데이터셋 npz 그대로 보존. 우리 결과는 12 role 관절 기반 + frame index · timestamp · mask, `video_id` · `keypoint_file` 로 연결 | 기록 |
| 9 | §3: 투구별 고정 origin / torso scale | 원래 파이프라인은 준비 자세 없는 투구에 같은 경기 중앙값을 빌림 → **투구 자기 PKH torso** 로 바꿈 | 결정 D-017 (B7) |
| 10 | §3: event normalization · **DTW 는 후보, 하나만 자동 채택하지 않음** | bank 의 궤적(M4)은 **PKH→FS 시간 선형 32점 phase 하나만** 제공. DTW · 다른 정렬은 만들지 않음 | 기록 (필요하면 분석 쪽에서 추가 후보로) |
| 11 | 입력 기본안: unsmoothed event pose | feature 는 평활화 전 좌표. **이벤트 검출(PKH · FS · BR*)과 발목 높이 QC 는 평활화 좌표** | 기록 |
| 12 | §3 · 입력: 원래 timestamp 로 실제 duration | 원래 timestamp 사용, 단 모든 영상을 30fps 로 낮춤 → 해상도 약 33 ms | 결정 D-010 |
| 13 | §4: FS→BR 제외, BR* 는 proxy, 미래 의존성 기록 | BR* 이후 frame 은 QC 에만 씀. 입력 금지 목록 · registry `available_at` 에 기록 | 계획과 일치 |
| 14 | §5 feature 후보: raw pose x/y, geometry(angle · distance · area · 2D orientation) | 입력 기본안 대로 **C9 (각도 8 + 손목–골반 거리) 만**. raw x/y · area · orientation 은 만들지 않음 | 기록 (확장 후보) |
| 15 | 수치 QC 는 development audit 후 성능 전 고정 | FS · BR 세부 규칙이 계획에 없어서 새로 만듦: FS→BR* [60, 282.1] ms, 발목 높이 < 0.10, BR 구제는 민감도, s4 범위 train 만 · 최소 SD 3프레임 | 결정 D-012 – D-015 |
| 16 | (계획에 없음) 메인 유지율 · 구종 구성 | feature 있는 투구 대비 52%, SL 비율 40.0 → 37.7%, 60fps 시즌이 더 빠짐 | 기록 (민감도 세트로 보완) |
| 17 | 주 투수는 FF/SL support · 품질로 정함 | Darvish 만 처리 (팀 주 투수 결정이 아님). Cole · Ohtani 미착수 | 미완 |
| 18 | §8 M0b: 실제 관측 가능한 pre-pitch context | PickleBot 의 count · 이닝 · 타자 좌우만. **아웃 · 주자 없음** | 부분 (보강 가능) |

---

## 5. 다음 담당자가 꼭 알아야 할 것

**공통 (모두)**
- 분석 표본은 반드시 `pitch_table.csv` 에서 고른다 (`include_main`, 민감도는 `include_sens_*`).
  feature 파일(`fmpt_c9_scalar.csv`)과 `fs_rule` 쪽 flag 파일에는 **과거 FML test 15경기 투구가 아직 들어 있다** (제외는 전달 단계에서 함).
- 모델 입력은 `model_input_allowlist.csv` 의 73개만. `NOT_model_inputs.txt` 열(`d_fs_br_ms`, `fs_method`, `qc_*`, 이벤트 index 등)은
  FS 이후 · BR* 정보이거나 label 과 엮여 있어 넣으면 누수다. 시간은 `timing_pkh_to_fs_sec` (frames 아님).
- feature 단위가 섞여 있다 (deg, 몸통 길이, 초). 원분산을 합치지 말 것 (Notion §6). 표준화 · PCA 등은 **train 에서만 fit**.
- 메인에서 SL 이 37.7% 로 불균형 → BA 주 지표 유지. 결과는 `include_sens_no_height` · `include_sens_plant` 와 같이 보고.
- QC 기준 파일(`fs_rule_locked.json`, `qc/feature_qc_train_locked.json`)은 "성능 보기 전에 고정했다" 는 증거다. 다시 만들지 말 것.

**RQ1 · RQ2 담당 (지혜님)**
- Game 동일 가중이 주 결과 (Notion §6). 경기별 구종 수는 `game_class_support_main.csv`, QC 전후는 `qc_counts_by_game.csv`.
- RQ2 경기 내 permutation 은 두 구종이 있는 경기만 가능: 메인 train 90 · val 19 · test 23경기. 최소 기준은 **평가 전에** 정해서 기록.
- **B13 delivery**: quick 은 PKH 자세 자체가 다르다 (앞무릎 > 80° 가 quick 81% · slow 2%) + 구종과 약하게 섞임.
  `features/pitch_context_M0b.csv` 의 `delivery_style_proxy` 로 층별 결과를 같이 볼지 정해 주세요 (근사값, 미검증).
- 궤적은 시간 선형 32점 phase. class 별 평균 궤적은 기술통계용이고, 분류용 reference 가 필요하면 train 에서 label 없이 골라야 함 (Notion §3).
- feature QC 표시 18개 (`qc/feature_qc_train.csv`): 중복 3쌍 (`throw_elbow_angle@fs` ≈ delta, 등) — RQ2 family 정할 때 같은 신호로 취급 권장.

**split · RQ3 모델 담당 (창민님)**
- 현재 split = v2 에서 15경기 제외 (train 118 · val 25 · test 25 경기, 메인 기준 train 112 · val 24 · test 25 경기에 투구 있음).
  다시 나누면: 새 `game_assignment` → `fmpt_split_check.py` 로 `development_games.csv` 재생성 → **새 run 이름**으로 전처리부터 다시
  (s4 정상 범위 · FS 기준이 train 목록에 의존). 명령은 7절.
- 블록 → 모델: M1 = KeyPose@FS, M2 = @PKH + @FS, M3 = M2 + Delta, M4 = M3 + 32점 궤적, M5 = M4 + `timing_pkh_to_fs_sec`, U = 요약.
  allowlist 의 `models` 열에 적혀 있다. M0b = `pitch_context_M0b.csv` 의 balls · strikes · inning_num · inning_half · batter_side.
- `delivery_style_proxy` 는 pose 에서 계산한 값이라 M0b 입력이 아니다 (넣으면 "pose 없는 baseline" 이 아니게 됨).
- 30fps 라 M5 시간 해상도 33 ms. 2016–17 (원본 30fps) 과 2018–23 (원본 60fps) 은 QC 통과율이 다르다 → 시즌별 결과 확인 권장.

**정렬 (Notion 03) — 모두**
- 주 궤적은 A (PKH→FS 선형 32점). B (DTW) 는 train 경기 · 구종 가림 평균 reference 에 맞춘 것으로, 안정성은 높지만 투구 간 차이를 절반 이상 지움
  (0.45 → 0.21) · 21.8% 가 band 경계 · index 가 초가 아님. C (실제 시간) 는 인과적이지만 timing 과 모양이 섞임.
  어떤 것을 주로 쓸지는 분석 담당이 **성능 보기 전에** 정할 것 (Notion §3 "하나만 자동 채택하지 않음"). 비교 근거: `qc/alignment_compare_summary.txt`.
- 새 정렬을 시도하려면 `fmpt_c9_framewise.npz` 를 쓰면 된다 (FS 이후 frame 은 없음). reference 는 train 경기에서 label 없이.
- 카메라 보정(affine) 전후 비교 (11/26 17:40): 팀 기본 S · template 을 train 으로만 맞춘 S_trainT 둘 다 경기(카메라) 간 차이를 줄이지 못함
  (@PKH 경기 간 분산 비율 0.336 → 0.328, @FS 변화 없음, split-half 기준 미달). 보정은 경기 안 모든 투구(평가 경기 포함)로 맞추는
  transductive 처리라 주 분석은 보정 없음 유지, S_trainT feature 는 `features/sensitivity_affine_S_trainT/` 에 민감도로 (B15).
- view 별 품질은 못 봄 (camera unknown).

**통합 담당 (동후님)**
- Notion 기록 위치: [결정한 내용과 남은 선택] D-008 – D-017, [코드 구현 현황과 인수인계] 11/26 절 + v5 · v6 갱신, [AI 작업 로그] 행 1개.
  추가한 블록 ID 전체 (되돌리기용): `docs/notion_added_ids_20261126.json`.
- 이번 작업은 commit · push 하지 않았다. 코드는 `preprocessing/` (pipeline_v2 를 평평하게 복사 + FMPT 스크립트, s3 · s4 는 FMPT 용으로 수정, 기본값은 원래 동작).

## 6. 남은 일
1. 분석 담당(지혜님): B13 delivery 를 어떻게 다룰지, B11 RQ2 경기 최소 기준 — **성능 보기 전에** 정해서 기록.
2. 분할 담당(창민님): 15경기 제외 후 split 을 다시 만들지 (안 만들면 v6 그대로).
3. Cole · Ohtani FF/SL: 데이터 위치를 받으면 같은 절차 (Ohtani 과거 FML test 12경기 목록은 확보).
4. 선택: 아웃 · 주자 정보를 statsapi play-by-play 로 추가 (M0b 보강, delivery 근사 검증).
5. ✅ Notion D-017 · v6 갱신 게시 (11/26 15:30).

## 7. 다시 돌리는 법 (요약 — 명령 전체는 AI 문서)
```
python preprocessing/run_pipeline.py preprocessing/config_yu_darvish_fmpt_v6.yaml --only 1 2 4 3
python preprocessing/fmpt_feature_bank.py preprocessing/config_yu_darvish_fmpt_v6.yaml --version fmpt_c9_v2
python preprocessing/fmpt_fs_rule.py --bank data/features_fmpt/yu_darvish_fmpt_v6/fmpt_c9_v2/fmpt_c9_scalar.csv \
  --train data/split_check/stratified_v2_minus_fmltest/development_games.csv --method robust --k 3 --lower-ms 60 --max-ankle-height 0.10
python preprocessing/fmpt_delivery_package.py yu_darvish_fmpt_v6 fmpt_c9_v2 \
  data/split/Yu_Darvish_FF_ST_game_stratified_v2/game_assignment_v2.csv yu_darvish_fmpt_v6_final \
  data/split_check/stratified_v2_minus_fmltest/excluded_prior_test_games.csv
```
