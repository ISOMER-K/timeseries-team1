# FMPT · Darvish RQ3 모델링 · validation 계획

작성 2026-12-01 · 소유 팀원 창민 (RQ3 담당) · Agent Claude (Opus) · 작업 ID CM-Claude-FMPT-RQ3-20261201
상태: **제안 (팀 확정 전)**. 학습·평가는 아직 실행하지 않았다.

## 0. 요약

- 모델은 **L2 로지스틱 회귀 하나**로 고정한다. 입력을 한 칸씩 늘리는 사다리로 "자세 1장 → 자세 2장 → 궤적 → 실제 시간"의 추가 가치를 비교한다.
- 주 비교는 **FF vs ST (sweeper; SL class)** 이고, **FF vs SL (slider, 2019–23 same-season)** 은 재현 확인용이다.
- 주 지표는 **ROC-AUC**이고, Balanced Accuracy와 Macro-F1을 함께 보고한다. 불확실성은 경기 단위 paired bootstrap으로 낸다.
- 분할은 **train에서 선택 → 고정 validation에서 확인 → test 1회**로 한다. train+val을 합친 k-fold는 쓰지 않는다.
- 발표용 그림은 최대 5장이다: 사다리 막대, 단계 간 Δ, 시점별 AUC 곡선, confusion matrix와 계수, 민감도 표.

## 1. 근거

| 근거 | 출처 | 반영 |
|---|---|---|
| FML RQ3에서 TCN·GRU가 경기 상황 LR보다 낮았다 (Cole BA 0.08–0.11 vs 상황 LR 0.118) | `analysis/rq3_modeling/reports/three_pitcher_comparison/README.md` | 투구 약 1,000개 규모에서는 딥러닝 이득이 없었다. 해석 가능한 LR 하나만 쓴다 |
| "단순 데이터에 딥러닝은 overkill이고 블랙박스다. 알고리즘 선택은 trade-off" | 교수님 10-01 강의 | 모델 선택의 근거로 쓴다 |
| "precision은 가져오지 마라. F1이나 AUC-ROC/PR을 써라" | 교수님 12-01 강의 (최종 발표 관련) | 주 지표를 AUC로 한다 |
| 90% 이상이면 too good to be true. CV 밖 feature 선택은 누수. 튜닝은 test와 분리 | 교수님 12-01 강의 | train에서만 선택하고 test는 1회만 본다. 점수가 지나치게 높으면 누수·교란부터 점검한다 |
| 윈도우 크기는 대상 동작 길이에 맞춘다 | 교수님 11-10 강의 | PKH→FS 이벤트 구간을 32 phase로 나눈 것이 곧 동작 맞춤 윈도우다 |
| 문제 설득이 80–90%. AI가 1시간에 끝낼 수준을 넘어야 한다 | 교수님 10-27 강의 | 차별점은 모델 수가 아니라 설계다: 정보 단계 사다리, delivery 교란 통제, 경기 단위 재현 |
| 모델링은 2–3지선다로, 조합은 중간에서 줄이고, 피처는 간단명료하게 | 카톡 11-26 동후·준호, 11-27 창민 | 주 조건 1개로 가고 나머지는 validation 민감도로만 본다 |
| delivery(quick/slow)가 구종과 약하게 섞여 있다. "모션 때문인지 delivery 때문인지 단계별로 검증하자" | Notion D-017 B13, 카톡 11-26 동후 | pose-only와 pose+context를 분리하고, slow-only 민감도를 본다 |
| RQ2: 중반 던지는 쪽 어깨 각도가 FF보다 ST에서 −2.44°, SL에서 −3.41°. PKH→FS 시간 차이는 없다 | 카톡 11-28 지혜 (train 경기) | V4에서 독립 확인한다. P4(timing)의 이득은 작을 것으로 사전에 예상해 둔다 |
| 설계 §8: M0a/M0b/M1–M5, LR과 작은 tree ensemble, paired game bootstrap | Notion 「연구 설계와 실험 방법」 | 설계를 그대로 따르고 칸 수만 줄인다 |

### 1.1 결정별 이유

| 결정 | 이유 | 근거 자료 |
|---|---|---|
| 모델 1개 (L2 LR) | 중간발표에서 RQ3 모델 29개를 비교했는데, 부록 슬라이드 18–30이 표로 가득 찼고 결론이 흐려졌다. Test에서도 딥러닝(TCN·GRU·CNN)은 상황 LR보다 낮았다. 단순한 데이터에 딥러닝은 overkill이라는 교수님 말씀과도 맞는다 | 중간발표 슬라이드 11, 22–30, `three_pitcher_comparison`, 교수님 10-01, 카톡 11-26 ~ 11-27 |
| 입력 사다리 (ablation) | RQ의 본질이 "어떤 정보가 예측에 기여하나"다. 중간발표에서 교수님 질의는 근거와 ablation을 요구했다 (PHQ 팀에 ablation 권고, feature 근거 요구). Notion 설계 §8의 M0–M5 구조를 그대로 따른다 | 중간발표 Q&A 정리, Notion §8 |
| ROC-AUC 주 지표 | 교수님이 최종 발표 지표로 precision 대신 F1·AUC를 명시했다. 이진 분류이고 임계값 없이 비교할 수 있다 | 교수님 12-01 |
| 경기 단위 split, train 선택 → val 확인 → test 1회 | 교수님 12-01 누수 경고, Notion §2·§5의 test 재선택 금지, FML E7 재채점 정리 경험, RQ2가 train 경기만 사용 | 교수님 12-01, Notion §2·§5, `analysis/rq3_modeling/README.md` |
| FF–ST 주, FF–SL 재현 | 표본이 가장 크고, 시즌 혼재가 없고, pitch tipping 동기(창민)가 있다. SL은 시즌 혼재 때문에 same-season만 쓴다 | Notion D-021, 카톡 11-24 · 11-27 창민 |
| delivery 점검 | quick/slow가 구종과 섞여 있다. 모션 때문인지 delivery 때문인지 분리해야 한다 | Notion D-017 B13, 카톡 11-26 동후 6번 |
| RQ2 독립 확인 (V4)과 시점별 곡선 | RQ1·2·3을 하나로 잇는다. "RQ끼리 연관돼야 한다"는 피드백과 맞는다. 어깨 각도는 동후님이 "주요 피처가 될 수 있다"고 했다 | 카톡 11-28 지혜·동후, 10-29 피드백 |
| 사전 해석 규칙 | 개선이 없어도 타당한 실험과 해석이면 결과로 인정한다. 90% 이상이면 의심한다 | 교수님 12-01, 중간발표 평가 관점 |

### 1.2 참고한 자료와 확인 범위

| 자료 | 위치 | 사용한 내용 | 확인하지 않은 것 |
|---|---|---|---|
| Notion FMPT · AI CONTEXT | 홈, 결정 D-001 ~ D-021, 연구 설계와 실험 방법, 코드 구현 현황과 인수인계, AI 협업 규칙, AI 공용 작업 로그 | 연구 질문, M0–M5 설계, 데이터 수량, QC, split, v9 구성 | 대화 맥락 백업 페이지, 팀 작업 DB 개별 task, 첨부 md 4개 원문 |
| 카카오톡 | `~/Downloads/KakaoTalk_Chat_시계열 팀프로젝트_2026-12-01-17-21-09.csv` | 11/20 이후 25자 이상 메시지 전부, 그 이전은 키워드 검색 | 첨부 파일과 이미지 (CSV에 저장되지 않음) |
| 강의 녹음 전사 | `~/Documents/LLM-Wiki/topics/timeseries/output/transcripts/` 11개 (Sonnet 서브에이전트가 요약) | 교수님의 분석·모델링·평가·발표 가이드 | 전사는 영어 ASR이다. 10-29 피드백은 교수님 불참으로 TA·박사과정 발언이다 |
| 중간발표 슬라이드 | `~/Downloads/Team01_Intermediate_revison 4.pptx` (30장) | FML RQ3 결과 구성 (LR, 29개 모델 부록, test 표) | 슬라이드 이미지 안의 그림 |
| 중간발표 전체 팀 교정본 | `~/Downloads/Corrected_Presentations_and_Evaluation.md` | 교수님 질의 경향 (근거, ablation, 직관적 설명), 평가 관점 4항목 | 평가 관점의 가중치가 공식 채점표인지는 확인하지 못했다 |
| GitHub | `jhkim23/timeseries-team1`, 원격 브랜치 cm · jihye · kdh · yjh · main | 3투수 RQ3 결과, 기존 `src/` 재사용 후보. 모든 브랜치의 최신 커밋이 11/19 이전이라 FMPT 결과는 없다 | – |
| Google Drive | 공유 폴더 `1AtmWT1Zo5K2e-prub1EO589OFEngvcAr` | 파일 목록: `fmpt_darvish (sl포함).zip` (v9 추정), `fmpt_darvish.zip` (v6/v7) | zip 내용 (아직 내려받지 않음) |
| 원격 PC | `dlckdals@100.97.159.108` | 추출 원본 데이터셋 위치 (`timeseriesdataset/output/…darvish…`) | 전처리 전달본 (원격에는 없음) |
| 로컬 ChatGPT/TimeSeries | `~/Documents/ChatGPT/TimeSeries` | 폴더 구조만 확인 (추출·403 진단 문서) | 내용은 RQ3와 무관해 읽지 않았다 |
| 미확인 | `~/Downloads/FMPT_Research_Idea*.pdf`, 제안 발표 pptx, 지혜님 Darvish RQ1/RQ2 원본 결과 | Notion 설계에 같은 내용이 반영돼 있다고 보고 생략했다 | 필요하면 추가로 확인한다 |

## 2. 데이터

- **입력**: Drive 공유 폴더의 `fmpt_darvish (sl포함).zip` (714MB, 11/27 17:01 KST 업로드). `yu_darvish_fmpt_v9_final`로 추정하며 압축 해제 후 확인한다. Notion 근거는 D-021과 인수인계 11/27 15:40 절이다.
- **FF vs ST**: `ff_vs_st/`, `include_main` 세트. 메인 FF 950 · ST 578, test 136/96 (v7 기준).
- **FF vs SL**: `ff_vs_sl/`, `include_main_same_season` 세트 (FF 409 · SL 448). 민감도로 `include_sens_plant`를 함께 본다.
- **split**: `Yu_Darvish_FF_ST_game_stratified_v2`에서 과거 FML test 15경기를 뺀 것. 경기 단위.
- **입력 열**: `model_input_allowlist.csv`의 열만 쓴다. QC 열(`d_fs_br_ms`, `fs_method`, `qc_*`)은 BR 이후 정보이므로 쓰지 않는다.
- **GitHub 확인 (12-01)**: 모든 원격 브랜치의 최신 커밋이 11/19 이전이다. FMPT 결과는 GitHub에 없다.

## 3. 모델 사다리

모든 칸은 `StandardScaler → LogisticRegression(L2, class_weight="balanced")`로 학습한다.

| 칸 | Notion ID | 입력 | 차원 | 질문 |
|---|---|---|---|---|
| B0 | M0a | 학습 구종 비율 | 0 | 우연 수준 |
| B1 | M0b | 투구 전 상황 (볼·스트라이크, 아웃, 주자, 이닝, 타자 좌우, 점수) | ~12 | 상황만으로 맞히는 정도 |
| P1 | M1 | FS 자세 (C9) | 9 | 자세 1장 |
| P2 | M2 | PKH + FS 자세 | 18 | 자세 2장 |
| P3 | M4 | P2 + 32-phase 궤적 | 315 | 움직임 모양(시계열)의 추가 가치 |
| P4 | M5 | P3 + 실제 PKH→FS 시간 | 316 | 실제 timing의 추가 가치 |
| P4+B1 | – | P4 + 상황 | ~328 | 모션과 상황이 서로 보완하는지 |

- **M3(delta)을 뺀 이유**: delta = FS − PKH는 M2의 선형결합이라 LR에서는 정보가 같다.
- **비선형 점검**: P4에서 HistGradientBoosting을 1회 돌려 부록에 둔다.

## 4. Validation 계획

원칙: **선택은 train에서, 확인은 고정 validation에서, test는 잠근 뒤 1회.** validation 결과로 바꿀 수 있는 것은 V3의 feature bank 하나뿐이다.

| 단계 | 내용 | 데이터 | 산출물 |
|---|---|---|---|
| V0 데이터 점검 | schema·수량, 경기 중복 0, allowlist 준수, QC 열 미사용, FF가 두 비교에서 같은 투구인지, FF–SL same-season의 split별 수량 | 메타데이터 (성능 미열람) | 점검표 |
| V1 C 튜닝 | 칸별로 C ∈ logspace(−3, 2, 11) 중 GroupKFold(5) 평균 AUC가 최대인 값 | train 경기만 | 칸별 C |
| V2 사다리 미리보기 | train으로 학습해 val에서 AUC·BA·F1과 경기 bootstrap CI를 계산 (FF–ST, FF–SL) | train → val | 칸별 표 |
| V3 bank 선택 | P4 val AUC로 C9 vs A8 비교. **차이 ≤ 0.01이면 C9** | train → val | 확정 bank |
| V4 RQ2 독립 확인 | (a) "중반" = 32 phase 중 가운데 1/3 (11–22)로 **val을 보기 전에 고정**한다. train 경기에서 두 구종이 각각 2개 이상인 경기로 어깨 차이를 재계산해 −2.44° / −3.41°가 재현되는지 확인한다. 크게 다르면 지혜님께 정확한 범위를 확인한다. (b) 중반 `throw_shoulder_angle`과 착지 전 `throw_elbow_angle` 각각으로 1-feature LR을 만들어 val AUC를 낸다. val 경기에서도 차이 방향이 유지되는지 본다 | train → val | "RQ2 단서가 새 경기에서도 통하나" |
| V5 시점별 AUC 곡선 | phase τ = 1…32마다 C9 9개로 LR을 학습해 val AUC를 계산 | train → val | 곡선 그림 |
| V6 민감도 (각 1회) | DTW, PKH→BR 통구간, affine S_trainT, SL `include_sens_plant`, slow delivery만, FF–ST 2019–23 제한, P4 HistGradientBoosting | train → val | 민감도 표 |
| V7 잠금 | bank, 칸별 C, 칸 목록, 지표, bootstrap seed, 최종 학습 범위를 JSON으로 저장하고 SHA-256을 기록 | – | 잠금 파일 |

- V2 결과를 보고 칸을 추가하거나 빼지 않는다.
- V4에서 재현이 안 돼도 그대로 보고한다.
- **최종 모델 학습**: test 직전에 train+val로 다시 학습한다. C는 V1 값을 쓴다. RQ2 선택은 train만 썼으므로 test 독립성은 유지된다.
- validation이 약 25경기라 V3 선택이 흔들릴 수 있다. 그래서 동률 규칙(0.01)을 미리 고정해 둔다.

## 5. Test와 평가

- 잠근 설정으로 test를 1회 실행한다.
- **지표**: AUC(주), BA, Macro-F1(임계값 0.5), log loss, confusion matrix, 경기별 AUC (양 구종이 있는 경기만). precision 단독 보고는 하지 않는다.
- **단계 간 비교**: 인접 칸 ΔAUC를 같은 test 투구에서 계산하고, 경기 단위 paired bootstrap 2,000회로 95% CI를 낸다.
- **CI 해석**: FF–ST test는 232투구라 점추정은 안정적이다. 다만 재표집 단위가 경기(약 25개)라 투구를 독립으로 볼 때보다 CI가 넓다. 인접 칸 차이가 작으면 0을 포함할 수 있다.
- **delivery 점검**: P4를 slow delivery 투구만으로 다시 평가한다.
- **한계**: 평가는 "같은 투수의 새 경기"까지다. 미래 시즌 일반화는 주장하지 않는다. 시즌과 fps가 겹쳐 있어 둘의 효과를 분리할 수 없다.

## 6. 사전 해석 규칙

| 결과 | 결론 |
|---|---|
| P1·P2 > B1이고 CI가 0을 넘는다 | FS 이전 2D 자세에 구종 단서가 있다 |
| P3 > P2 | 연속 궤적(시계열 모양)이 key pose보다 정보를 더한다 |
| P4 ≈ P3 | 실제 timing의 추가 가치는 없다 (RQ2와 일치) |
| AUC > 0.9 | 누수·delivery 교란을 먼저 점검한 뒤에만 보고한다 |
| 전부 ≈ 0.5 | 이 관측·표본 조건에서는 단서가 확인되지 않는다. 실패도 결과다 |

## 7. 실행과 분업

1. zip을 `~/Downloads`에 받아 압축 해제한다 → V0.
2. V1–V7 → test → 그림.
3. 코어 파이프라인과 판단은 Opus(본 세션)가 맡는다. 그림·표 정리는 Sonnet 서브에이전트, 누수·코드 교차 리뷰는 Codex CLI가 맡는다. 기존 `analysis/rq3_modeling/src/leakage.py`, `split.py`, `evaluation.py`를 재사용한다.
