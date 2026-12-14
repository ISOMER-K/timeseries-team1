# FMPT 계획 수정 후보 (2026-11-26 갱신 — B2·B3·B5·B7·B8·B10·B11·M0b 는 오후에 Notion 기준으로 결정, 맨 아래 D 절)

> **새벽 갱신**: B4 ✅ 반영 (v4). B1 승인안 ❌ 불합격 → 미반영. **B1′ (안 b) ✅ 반영 (00:57)** → 최신 결과
> `data/delivery/yu_darvish_fmpt_v4b_final/` (메인 FF 1,043 · SL 643). 근거: `fmpt_fs_rule_B1_check_20261126_ko.md`.
> B1′ 반영으로 새로 생긴 확인 사항: **B10 · B11** (아래).

11/25 문서(`fmpt_plan_revision_candidates_ko.md`)를 이어받는다 (원본 보존). 상태: ✅ 결정·반영됨 · 🔴 결과 해석에 직접 영향 · 🟡 확인 필요 · ⚪ 기록만.
근거는 모두 QC · 수량 (모델 성능은 보지 않음). 메인 결과 위치: `data/delivery/yu_darvish_fmpt_v3_final/`.

---

## A. 이미 결정해서 반영한 것 (기록)

| 항목 | 반영 내용 |
|---|---|
| ✅ game_pk | statsapi 등판 기록 + 3중 검증, PC 원본 manifest 2개에 채움 (parquet 은 스크립트 실행 대기) |
| ✅ 30fps 단일 세트 | 60/30fps 메인·보조 나누지 않고 전 시즌 하나로 |
| ✅ BR 정상 범위 | Development(train) 경기로만 계산 (v3) + 최소 SD 3프레임 0.1 s (v4, B4) → BR 구제 535 → 37 |
| ✅ BR 구제 투구 | 메인 제외, `include_sens_rescued` 로 민감도 |
| ✅ FS 제외 기준 | train 경기만 · 구종 가림 · 성능 보기 전 고정: 유지 FS→BR* ∈ [60, 282.1] ms |
| ✅ FS 민감도 교체 | "FS 기준 엄격" run 폐기 → `include_sens_plant` (기본 규칙 FS 만) |

## B. 새로 생긴 수정 후보

### ✅ B1. 보조 규칙(`ankle_speed`)으로 잡은 FS 가 자주 틀린다 — FS→BR* 기준으로는 안 잡힘
> 상태: 승인안(유지 조건) 불합격 → B1′ (아래 B1-2) 로 처리. 보조 규칙 FS 중 높이 < 0.10 인 597개는 메인에 남음 (정확도 미검증).
- train 경기에서 구종 · 그룹을 가린 채 앞발목 궤적 40개를 판정 (판정 저장 후 공개, `dummy/fs_short_check/`).
- 정상 그룹(FS→BR* 100–170 ms)에서도 `ankle_speed` FS 는 9개 중 4개가 **착지 전 잠깐 솟은 지점(bump)** 에 찍힘.
- 전체: `ankle_plant` ok 15/23 (65%, 오류는 주로 늦음 7), `ankle_speed` ok 5/17 (29%, 오류는 주로 bump 9).
- 메인 투구의 54.5% 가 `ankle_speed` FS. 이 오류는 [60, 282] ms 기준 안쪽이라 메인에 남아 있다.
- 후보: (a) 메인 = `ankle_plant` 만 (메인 FF 567 · SL 349 로 감소) (b) `ankle_speed` 규칙 수정 (bump 무시: 착지 높이 근처에 ≥ 3 frame 머물 때만) 후 재실행 (c) 현행 유지 + `include_sens_plant` 결과를 주요 보고에 같이.
- 한계: 판정자 1명(AI), 키포인트 궤적만 봄(영상 아님), 40개.

### ✅ B1-2 (B1′). FS 시점에 발목이 떠 있는 투구 — 보조 규칙 FS 의 63%, 구종 차이 있음
> 상태: 안 b 반영 (높이 ≥ 0.10 메인 제외, train 기본 규칙 FS p99 0.070 로 확인 후 고정).
- v4 bank: 보조 규칙 FS 1,780 중 1,119 (63%) 가 FS 시점 발목이 착지 위치보다 몸통 길이 0.10 이상 위 (기본 규칙 0%).
- 메인 2,380 중 694 (29%). **train 구종별 FF 33.3% vs SL 40.8%** → 구종과 섞일 위험.
- 후보: (a) 현행 + `include_sens_plant` 같이 보고 (b) **높이 ≥ 0.10 이면 메인 제외 — 추천** (메인 FF 1,043 · SL 643)
  (c) 메인 = 기본 규칙 FS 만 (FF 678 · SL 411) (d) 착지 위치 기준 재설계.
- 자세히: `fmpt_fs_rule_B1_check_20261126_ko.md`

### 🟡 B2. FS 아래쪽 기준을 robust 식 대신 60 ms 로 고정했다 (결정 실행 중 판단)
- 결정: "양쪽 기준, robust, 확인되면 아래쪽도". robust 대칭식은 아래쪽이 **−15 ms** 로 효과 없음 (분포가 오른쪽으로 긺).
- 눈 확인에서 FS→BR* < 60 ms 20개 중 13개가 FS 오류 → 아래쪽 **60 ms** 로 고정 (`--lower-ms 60`). 첫 계산 결과는 `attempt1_robust_symmetric_*` 로 보존.
- 60 이라는 숫자는 11/25 에 전체 데이터 분포를 보고 고른 값 (확인은 train 만). 엄밀성을 원하면 train 분포의 하위 분위수(예: 5%)로 바꾸는 안.
- 확인 요청: 60 ms 유지 / 분위수 방식으로 교체.

### 🟡 B3. 메인이 feature 있는 투구의 63% 만 남는다 → v4 74% → **v4b 53%** (B1′ 로 694 제외)
- bank 3,204 → 메인 2,012 (FF 1,217 · SL 795). 빠진 것 (처음 걸린 단계 기준): key pose 결측 8, BR 구제 529, FS 조기 442, FS 늦음 213.
- 구종 비율은 유지 (메인 SL 39.5%, bank 39.9%). train 경기 FS 조기 비율 차이 0.006.
- 후보: 그대로 / B1·B4 조정으로 회복 / 민감도 `include_sens_all` 을 주요 보고에 같이.

### ✅ B4. s4 정상 범위가 프레임 단위 때문에 불안정하다 — v4 에서 최소 SD 3프레임(0.1 s) 반영 (구제 535 → 37)
- 구간 길이가 33 ms 단위라 robust SD(MAD) 가 표본에 따라 크게 바뀜. 예: 2017 PKH→BR* 범위 전체 데이터 639–1,430 ms → train 만 870–1,266 ms.
- 그 결과 BR 구제 투구 291 → **535** (bank 의 17%), bank 포함 28개 감소 (`pkh_fs_out_of_range`).
- 후보: (a) 최소 SD 를 2 frame 이상으로 (`range_min_sd_sec`) (b) 분위수 기반 범위 (c) 시즌별 대신 투수 전체로 묶기. 모두 train 만으로 계산.

### 🟡 B10. B1′ 이후 구종 구성 변화 · fps 차이 (새로 생김)
- train 메인 유지 비율 FF 54.3% vs SL 48.5% (차이 5.7%p) → 메인 SL 비율 40.0% → 38.1%. 보고서에 명시 필요.
- 발목 높이 제외 비율 30fps 19% vs 60fps 42–50% → 60fps(2018–23) 가 더 많이 빠짐 (fps ≡ 시즌).
- 후보: 그대로 + 보고 / 높이 기준을 fps 별로 확인 (train 기본 규칙 FS 높이 분포를 fps 별로 보고 같으면 유지).

### 🟡 B11. 두 구종이 모두 있는 경기 감소 → RQ2 (경기 내 permutation) 영향 (새로 생김)
- 메인 기준 두 구종 경기: train 98 / val 21 / test 25 (B1′ 전 train 121). 메인 투구가 0 인 train 경기 6.
- 분석 담당에게 알리고, RQ2 최소 기준(예: 경기당 각 구종 ≥ 3)을 미리 정해야 함.

### 🟡 B5. split 이 데이터 계약의 기본(시즌 중복 금지)과 다른 "명시적 실험 예외"
- 분할 담당 README: 같은 시즌 다른 경기가 여러 세트에 들어감 → 미래 시즌 일반화 아님. 연도별 split v1 이 따로 있음.
- 확인 요청: 이번 FMPT 의 주 평가가 v2(층화)인지, v1(연도별)을 같이 보고할지 팀 합의.

### ⚪ B6. split 은 v2 bank(전체 데이터 범위) 기준으로 만들어졌다 — v4 에서는 train 128경기 모두 메인 투구 있음, v4b 는 122 (B11)
- v3(train 범위)에서 bank 28개가 빠져, train 1경기는 메인 투구 0개. 경기 배정에는 영향 없음 (경기 단위 고정).
- 기록만 하거나, 분할 담당에게 v3 기준 수량을 다시 공유.

### 🟡 B7. 크기 기준(L)이 같은 경기 다른 투구에 따라 바뀐다
- 준비 자세가 없는 투구는 같은 경기에서 정규화된 투구들의 중앙값을 씀 → 정규화 대상이 바뀌면 값이 바뀜 (v2→v3 에서 246개의 `throw_wrist_pelvis_dist` 값 변화, 각도 8개는 무관).
- 후보: L 을 투구 자기 자신(PKH 몸통 길이)으로 통일 / 그대로 + 기록.

### 🟡 B8. Development 경기 feature 검증 (인수인계 T04) 미실행
- 역할 분담 원문에 명시 없음 → 결정 대기. 하면: train 경기만으로 feature 별 결측 · 보간 비율, 이상값, 구종 무관 분포 점검.

### ⚪ B9. 기타
- `group_source` 열이 `game_id` 로 표시 (실제 값은 game_pk) — 표시 문제.
- 과거 FML test 경기 중복 미확인 (분할 담당도 목록 없음).
- `pitches.parquet` game_pk: PC 스크립트 실행 대기.

## C. 11/25 문서에서 아직 열린 것
- 🔴 Cole · Ohtani FF/SL: 데이터 위치 필요 (담당 범위).
- 🟡 s2 정제가 FS 직후 frame 사용 428개 — 메인 포함, `include_sens_causal` 로 민감도.
- 🟡 M5 · 궤적 시간 해상도 33 ms (60fps 원본도 30fps 로 낮춤 — 11/25 결정으로 유지).
- 🟡 카메라 요인 점검 불가 (`camera_view` 전부 unknown).
- 🟡 M0b 경기 상황: PickleBot(`count`, `inning`, `batter`) 또는 statsapi play-by-play 로 채울 수 있음 — 출처 결정 필요. `mph`, `spin_rate` 는 입력 금지.

### ✅ B12. 과거 FML test 경기가 이번 split 에 들어가 있다 (새로 확인, 2026-11-26 02:00) — **결정: (a) 선례대로 제외 → v5 반영 (D-016)**
- 출처 (파일 확인): GitHub `jhkim23/timeseries-team1` 브랜치 `cm` 커밋 `ff6a1f8` —
  `analysis/rq3_modeling/reports/multi_pitcher_followup/test_predictions_target_free.csv` 의 Darvish test 15경기 (FML, game_pk 단위 split).
  목록 · 대조: `data/split_check/fml_prior_test_games_darvish.csv`. 15경기 모두 우리 statsapi game_pk 와 일치 (game_pk 독립 확인).
- 이번 split v2 배정: train 10 · validation 2 · **test 2 (565131, 566051)** · split 밖 1 (529792, bank 투구 없음).
- 팀 선례 (같은 저장소 `cole_followup/README.md`): Cole 은 과거 test 정답이 노출된 경기 39개를 **새 split 전에 코호트에서 제거**
  (train 에도 넣지 않음, `prior_test_exposed_games.csv`).
- 차이점: FML 의 target 은 구종이 아니라 위치(zone) → 구종 정답 노출은 아니다. 그래도 같은 경기 결과를 이미 본 상태.
- 후보: (a) 선례대로 15경기 제거 후 split 다시 (분할 담당) (b) test 의 2경기만 빼기 (c) 그대로 + 기록 (target 이 달라 노출 아님으로 판단).
- 결정자: 분할 담당 (split) · 팀. 전처리 쪽은 목록 · 영향만 제공. Ohtani FML test 12경기도 같은 파일에 있음 (추후 Ohtani 작업 때 사용).
- **반영 (11/26, 사용자 "선례대로 하자")**: 15경기(245투구: FF 146 · SL 99)를 코호트에서 제외 (`final_stage = prior_test_exposed`, `split = excluded_prior_test`).
  나머지 168경기의 split v2 배정은 **그대로** 두고 (다시 나누지 않음), QC 기준만 남은 train 118경기로 다시 fit · 고정.
  결과: FS→BR* [60, 282.1] ms (2,068 투구, 중앙값 133.5, robust SD 49.5 — v4b 와 같은 값), 발목 높이 p99 0.069 < 0.10.
  메인 FF 968 · SL 587 (train 680/386 · val 150/104 · test 138/97), 경기 161 (두 구종 train 90 · val 19 · test 23).
- **남은 선택 (분할 담당)**: 남은 split 이 train 118 · val 25 · test 25 경기로 비율이 조금 바뀜. 분할 담당이 15경기를 뺀 목록으로
  `build_split.py` 를 다시 돌려 새 split 을 주면, 같은 스크립트로 다시 계산 (`fmpt_delivery_package.py ... excluded_prior_test_games.csv`).


---

## D. 11/26 오후 결정 — Notion 계획 기준 (사용자: "노션 계획 기준대로 해", 14:53) → v6 (D-017)

근거 원문: Notion [연구 설계와 실험 방법] 11/24 갱신본 (§2 cohort/split, §3 표현, §5 feature bank, §7 RQ2, §8 M0b, 실행 계획 "수치 QC 는 development audit 후 성능 열람 전에 잠근다").
모델 성능은 보지 않았다.

| 후보 | Notion 기준 | 결정 | 결과 |
|---|---|---|---|
| ✅ B2 FS 아래쪽 60 ms | QC 수치는 development 에서 정하고 성능 전 고정 | **60 ms 유지** | train 만으로 다시 확인: FS→BR* 분포가 30fps 단위(33.3 ms 간격)라 train 5% 분위수 = 33.4 ms → "5% 분위수 미만 제외" 와 "60 ms 미만 제외" 가 **같은 투구를 뺀다** (0 · 1프레임). train 눈 확인 20개 중 13개 FS 오류 근거도 train. 값을 바꿀 이유 없음 |
| ✅ B3 메인 유지율 53% | §2 QC 전후 N 과 제외 이유 | 그대로 + 기록 | `qc_counts_by_class.csv` · `exclusion_log.csv` · 민감도 세트 유지 |
| ✅ B5 split 성격 | 연구 질문 = "같은 투수의 **새 game**"; split 비율 임의로 정하지 않음 | **v2 (경기 단위 층화) 가 주 평가** | 미래 시즌 일반화는 주장하지 않음 (README 5절). 연도별 v1 은 확장 · 분할 담당 판단 |
| ✅ B7 크기 기준 L | §3 "투구별 고정 pelvis origin/torso scale" | **투구 자기 L** (준비 자세 → 없으면 자기 PKH) | `stage3.L_fallback: pkh_self` (FMPT 복사본 s3). 951투구 손목–골반 거리 7열만 변경 (중앙값 5%), 나머지 · QC · 세트 동일 |
| ✅ B8 feature 검증 | §5 registry QC · 채택/제외 이유, "feature 수 ≠ 유효 신호" | **train · 메인 · 구종 가림 QC 실행** (사전 기준 고정) | 73개 중 제외 0, 표시 18 (중복 \|r\|>0.98 3쌍, 극단값 — 대부분 quick delivery 의 PKH 무릎 · 엉덩이). 모델 입력은 그대로 |
| ✅ B10 구종 구성 · fps | §2 QC 전후 N · 혼재 확인 | 높이 기준 유지 + 보고 | train 기본 규칙 FS 높이 p99: 30fps 0.061 · 60fps 0.071 → 둘 다 < 0.10, 기준은 fps 에 맞음. 60fps 가 더 빠지는 이유는 보조 규칙 FS 가 60fps 에서 더 자주 틀려서 (높이 ≥ 0.10 비율 30fps 42% vs 60fps 75%) |
| ✅ B11 RQ2 경기 | §7 "한 class 만 있는 game 은 within-game 검정에 못 씀 → 적용 범위 기록", §2 "최소 game 수 임의로 정하지 않음" | **전처리는 기준을 정하지 않고 표만 제공** | `game_class_support_main.csv`. 두 구종 경기 train 90 · val 19 · test 23 (각 구종 ≥ 3: 46 · 13 · 10). 기준은 RQ2 담당이 평가 전에 기록 |
| ✅ M0b 경기 상황 | §8 "실제 관측 가능한 pre-pitch context" | **PickleBot 원천** (이미 source_row_id 로 연결) | balls · strikes · inning · top/bot · 타자 좌우, 결측 0. 아웃 · 주자 없음. pitch_result 등 사후 정보 금지 |
| ✅ 혼재 점검 (C · B9) | §2 "Camera/delivery/count 가 class 와 섞여 있는지" | **실행** (집계만) | camera = 원천 전부 unknown (점검 불가 그대로). delivery · count · 타자 · 이닝 · 시즌 표 → `qc/class_mix_by_factor.csv` |
| ⚪ B9 group_source | — | 데이터 그대로, README 에 뜻 기록 | `game_id` 값 = game_pk 100% |

### 🟡 B13 (새로 확인). delivery(quick/slow) 가 PKH 자세를 크게 바꾸고 구종과 약하게 섞임
- train 메인: 앞무릎 각도 @PKH > 80° (무릎이 덜 올라감) 가 quick 의 81% (202/248), slow 의 2% (11/573). PKH→FS 시간도 0.70 vs 0.90 초.
- 메인 SL 비율 quick 41.8% vs slow 35.3% (unknown 39.3%). → 구종 차이 일부가 delivery 차이일 수 있다.
- `delivery_style_proxy` = onset→PKH 길이로 나눈 근사 (미검증), 주자 정보(PickleBot 없음)로 확인하지 못함.
- 후보 (분석 담당 판단, 성능 보기 전): (a) RQ1/RQ2 를 delivery 층별로도 보고 (b) RQ2 permutation 을 game × delivery 안에서 (c) RQ3 결과를 delivery 별로도 (d) 주자 정보를 statsapi 로 추가해 proxy 검증.

---

## E. 11/26 17시 — Notion 산출물 계약 대조 후 보완 (사용자 승인)
- 대조 기준: Notion [데이터 준비와 품질 점검], [03 · Feature·alignment·timing 처리 점검], 인수인계 표 "Feature/alignment".
- 보완 (새 파일, v6 결과 묶음): frame 단위 C9 + time map, lineage · 해시, run metadata, 관절 × 구간 × 경기 측정 품질, 투구별 이상 신호,
  구종 매핑, 정렬 후보 B (DTW) · C (실제 시간) 와 비교. 자세히 `docs/fmpt_contract_additions_20261126_ko.md`.
- 🟡 **B14 (분석 담당 판단, 성능 보기 전)**: 주 궤적 정렬을 A (선형) 로 유지할지. 전처리 권고 = A 주, B · C 민감도.
  근거: B 는 안정성 0.062 (A 0.100) 이지만 투구 간 차이 0.45 → 0.21 로 지우고, 21.8% 가 band 경계, reference 가 train 구성에 의존.
- 남은 한계: 보정(affine) 전후 비교 못 함 (affine 미사용), camera view 별 품질 못 봄, 영상 무작위 눈 검수 못 함.
- 🟡 **B15 (분석 담당 판단, 성능 보기 전)**: 카메라 보정. 11/26 17:40 비교 결과 보정(S · S_trainT)이 경기 간 차이를 줄이지 못했고
  (split-half 기준 미달) transductive 라서 전처리 권고 = 보정 없음 주, S_trainT 는 민감도 (`features/sensitivity_affine_S_trainT/`).

---

## F. 11/26 저녁 — Notion 첨부 실행 지침 대조 후 반영 → v7 (D-018 · D-019)
- ✅ **D-018 구종 conflict 격리**: statsapi 공식 구종과 다른 5투구 (FF→SI 4, ST→SL 1) 모든 세트 제외. 근거: 실행 지침 T01 3번 "conflict 는 격리".
- ✅ **D-019 coverage 규칙**: 지침 제안값 그대로 (연속 결측 · 보간 ≤ 2 frame, 유효 phase ≥ 80%), train 메인 통과율 98.2%. 메인 38투구 제외.
- ✅ U 정의를 지침대로 (32 phase 위 요약) 행렬로 제공. bank 의 frame 요약(summ_*) 은 대안으로 유지 — 어느 쪽을 쓸지는 RQ3 담당 (B16).
- 🟡 **T02 영상 판독 미완 (사람 필요)**: 도구 · 표본 준비 완료. 판독 결과에 따라 FS 기준(60 / 282 ms, 발목 높이)을 다시 볼 수 있음 — 단 판독은 train 경기만, 성능 보기 전.
- 참고: AI 가 본 3투구에서 자동 FS 가 눈으로 본 착지보다 2–4 frame 늦어 보였음 (신뢰 낮음). 사람 판독에서 같은 경향이 나오면 FS 정의 · 기준 재검토 후보 (B17).
- ✅ **T02 영상 판독 완료 (18:17)**: 메인 ±2 frame 95% (20/21), QC 로 뺀 투구 24/26 이 실제 오류 → FS 처리 방침 유지. B17 (자동 FS 가 늦다) 은 메인에서 중앙값 1 frame 으로 기준 안 — 재검토 불필요. 한계: 1인 · 메인 n=21 (SL 7) · 발 안 보임 41%. 이중 판독은 선택 과제.
