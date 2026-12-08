# Final 발표 키트 — 팀 전체 구성 + 창민 파트 (12/12)

갱신: 2026-12-08. 12/08 카톡 대화를 반영해 다시 구성했다.
- 전체 발표는 약 5분이다.
- 결과는 약 2분으로 짧게 하고, Findings에 2–3분을 쓴다.
- 중간발표 피드백(목표 구체화, 시계열의 추가 가치, 시각화 늘리기)에도 답한다.

수치는 모두 `multi_v3/` CSV와 README에서 가져왔다. 그림 글자는 영어이고 제목은 가운데 정렬이다.

**그림 위치**
- 본 발표 그림: `ppt_figures/main/`
- 부록 그림: `ppt_figures/appendix/`
- 원본: `figures/`

**일정 (카톡 합의)**
- 창민은 12일 전까지 자기 파트를 완성해서 보낸다.
- 12일에 동후님이 통합하고, 피드백이 오면 제출 전에 고친다.

---

## 0. 역할 분배 (제안 — 팀 확인 필요)

카톡 12/08 14:32–14:41에서 정한 흐름을 그대로 따랐다.
- 발표 순서: 피처 엔지니어링 → 지혜님 통계 → 창민 모델링 결과 → Findings
- 동후님 역할은 카톡에 명시되지 않았다. 통합 담당이라서 시작과 마무리를 맡는 것으로 **추정**했다.

| 순서 | 파트 | 슬라이드 | 시간 | 담당 | 창민이 넘길 자료 |
|---|---|---|---|---|---|
| 1 | 도입: 중간발표 이후 바뀐 점, 목표·평가 기준 | 1 | 0:20 | **동후** | 목표 문장 한 줄 (아래 0.1) |
| 2 | 데이터·전처리·최종 피처 (FML과 달라진 점) | 1 | 0:30 | **준호** | 피처 설명 문장 (아래 0.2) |
| 3 | 통계 분석 (RQ1·RQ2): 구종별 궤적 차이 | 1 | 0:30 | **지혜** | — |
| 4 | 모델링 결과 R1: 자세 vs 상황 | 1 | 0:30 | **창민** | — |
| 5 | 모델링 결과 R2: 무엇이 정보를 더하나 | 1 | 0:30 | **창민** | — |
| 6 | Findings F1: 상황 성능의 정체는 볼카운트 | 1 | 0:35 | **지혜** (발표) | `F1_for_jihye_G5_count_ablation.png` + 문장 |
| 7 | Findings F2: 같은 슬라이더, 다른 투수 | 1 | 0:35 | **창민** | — |
| 8 | Findings F3: 직구끼리는 몸으로 구분되지 않는다 | 1 | 0:35 | **창민** | — |
| 9 | Findings F4: 주자·세트포지션·와인드업 | 1 | 0:35 | **준호** (발표) | `F4_for_junho_G15_runners.png` + 문장 |
| 10 | 결론·Future work | 1 | 0:20 | **동후** | 결론 3줄 (아래 0.3) |

**합계:** 10장, 약 5분.

**창민이 만드는 슬라이드:** R1, R2, F2, F3 (4장)과 부록. F1·F4는 그림과 문장만 넘긴다.

**Findings 각 장의 형식 (동후님 제안)**
- 관찰
- 데이터로 확인한 것
- 어디까지 설명되나
- 더 검증할 것 (future work)

### 0.1 동후님께: 목표·평가 기준 문장 (중간발표 피드백 1)
> Target: pitch type of the same pitcher (binary pairs). Metric: ROC-AUC on held-out games (0.5 = chance). Success: pose beats a context-only model (count, runners, outs, inning, batter side, score).

### 0.2 준호님께: 피처 설명 문장
동후님 질문("모션 모델과 아닌 모델의 차이 = raw motion 시계열 + 관절각 같은 geometric 데이터 유무?")에 대한 정확한 답이다.
- **상황 모델(B1):** 자세 정보가 전혀 없다. 볼카운트, 아웃, 주자, 이닝, 타자 좌우, 점수 차만 쓴다.
- **모션 모델(P1–P4):** 2D 포즈에서 계산한 **geometric 피처 8개**를 쓴다.
  - 투구 팔꿈치 각도, 투구 어깨 각도, 앞 무릎 각도
  - 몸통 기울기
  - 몸 기준 투구 손목 x·y
  - 어깨 폭
  - 손목–골반 거리
- 이 8개를 다음 형태로 넣는다 (총 281개).
  - 다리 최고점·앞발 착지 두 시점의 값
  - 그 사이 **32구간 시계열**
  - 동작 시간
- **관절 좌표(x, y) 자체를 그대로 넣지는 않는다.** 손목 위치만 몸 기준 좌표로 들어간다. 그래서 "raw motion 시계열"보다는 **"관절각 등 geometric 피처의 시계열"**이 정확한 표현이다.
- 경기마다 평균 자세를 빼서 카메라·구장 차이를 지운다 (경기 단위 정규화).

### 0.3 동후님께: 결론 3줄
1. Pre-release 2D pose predicts pitch type in unseen games (up to AUC 0.90), better than game context in 4 of 6 pairs.
2. The time series (movement trajectory) adds information beyond single frames; timing alone does not.
3. Findings point to pitcher strategy (count, runners) and to what 2D body pose cannot see (grip, wrist) — next: more pitchers, hand keypoints, real-time normalisation.

---

## 1. 창민 슬라이드 (R1, R2, F2, F3)

헤드라인은 슬라이드 맨 위 제목에 그대로 쓴다. 주장형 문장이다. 그림 제목은 데이터만 설명한다.

### R1. Pose vs context
- **Headline:** Pre-release pose beats game context in 4 of 6 pitch pairs
- **그림:** `main/R1_K1_headline.png`
- **Bullets (EN):**
  - Darvish four-seam vs sweeper: pose **0.90** vs context 0.55
  - Pose above chance in 5 of 6 pairs (0.76–0.90)
  - Exception: Cueto four-seam vs sinker (→ Finding 3)
- **Script (≈30 s):**
  > "Grey is a model that only knows the game situation; blue uses only the pitcher's pose before release. In four of six pitch pairs, pose is clearly better. The best is Darvish's four-seam versus sweeper, 0.90 against 0.55. The one exception, four-seam versus sinker, is one of our findings."

### R2. What the time series adds (피드백 2에 대한 답)
- **Headline:** The movement time series adds information; timing alone does not
- **그림:** `main/R2_K2_input_ladder.png`
- **Bullets (EN):**
  - Single frame → full trajectory: **+0.05 to +0.14** in 5 pairs
  - Adding duration: ≈ 0
  - Timing-only and season-only models stay near chance (0.42–0.60, appendix)
  - Complex models (LightGBM, MiniRocket, LSTM) do not beat logistic regression
- **Script (≈30 s):**
  > "This answers the main feedback from the midterm: what does the time series add? Adding the movement path between the two key poses gives the biggest jump. Adding how long the motion takes adds nothing, and a timing-only model is at chance. A simple logistic regression was as good as deep models."

### F2. Same slider, two pitchers (동후님이 요청한 선수 간 비교)
- **Headline:** Same pitch, different strategy: Darvish's slider depends on the count, Cueto's does not
- **그림:** `main/F2_F4_slider_two_pitchers.png`
- **Bullets (EN):**
  - **Observation:** context predicts Darvish's slider (0.67) but not Cueto's (0.53)
  - **Data:** Darvish throws the slider 76% when behind and 26% when ahead. Cueto's share is flat (47–59%).
  - **Explains:** context is a pitcher's *strategy*, not a universal signal; pose works for both (0.77, 0.82)
  - **Next:** more pitchers per pitch type; does pose variability also differ by pitcher?
- **Script (≈35 s):**
  > "Both pitchers throw sliders, but they use them differently. Darvish throws his slider when he is behind in the count, three times more than when ahead. Cueto's slider does not depend on the count. That is why context helps for Darvish but not for Cueto, while the pose model works for both."
- **Note (말로만, 부록):** the same-pitch pose variability is larger for Cueto (game-normalised spread 0.24 vs 0.15 for sliders). Different joints and camera make this a rough comparison.

### F3. Fastballs do not separate by body motion
- **Headline:** Four-seam vs sinker: no body-motion signal, but a clear count strategy
- **그림:**
  - 왼쪽 큰 그림: `main/F3a_K3_cueto_ff_si_no_signal.png`
  - 오른쪽 작은 그림: `main/F3b_G11_cueto_count_ff_si.png`
- **Bullets (EN):**
  - **Observation:** pose fails only for Cueto four-seam vs sinker (0.61)
  - **Data:** only 4 of 281 features exceed AUC 0.6; the pose model is no better than shuffled labels (p = 0.24), while his other pairs are (p ≈ 0.01)
  - **Explains:** both are fastballs with the same arm action; the difference is likely grip and wrist, which 12 body joints do not capture
  - **Strategy:** sinker 59% at 0-0, four-seam 94% at 2-2 → context wins (0.74)
  - **Next:** hand and finger keypoints, higher-frame-rate video near release
- **Script (≈35 s):**
  > "Four-seam versus sinker is the one pair where pose fails. No single body feature separates them, and the model is as good as random labels. Both are fastballs, so the body moves the same way. The difference is probably in the grip and wrist, which our body joints cannot see. But Cueto has a clear plan: sinkers early in the count, four-seamers to finish."

### F1·F4 자료 (지혜님·준호님께 보낼 것)
- **F1 (지혜님):** `main/F1_for_jihye_G5_count_ablation.png`
  - 지혜님 히트맵·상관 그림과 함께 쓴다.
  - 보낼 문장: "Context-only AUC comes almost entirely from the ball-strike count: full context ≈ count only > context without count (validation)."
- **F4 (준호님):** `main/F4_for_junho_G15_runners.png`
  - 준호님 와인드업 분포 그림과 함께 쓴다.
  - 보낼 문장: "The same pose inputs detect whether runners are on base with AUC 0.90–0.97 (set position changes the motion), yet pitch-type AUC is the same or higher with bases empty."
  - 와인드업 쪽: train에 와인드업이 많아 모델이 와인드업 동작에 맞춰졌을 가능성이 있다. 아직 검증하지 않았으므로 future work로 둔다.

**창민 파트 합계:** 4장, 약 2분 10초.

---

## 2. Appendix (질문 대비)

각 슬라이드에는 헤드라인 한 줄과 그림 하나만 넣는다. 아래 표는 예상 질문 순서다.

| # | 그림 (`ppt_figures/appendix/`) | Headline (EN) | 이 질문이 나오면 |
|---|---|---|---|
| A01 | (표) 아래 표 2-1 | Data by pitch pair | "데이터가 얼마나 되나?" |
| A02 | `A02_G1_ladder_all.png` | Full input ladder for all six pairs | "칸마다 수치는?" |
| A03 | `A03_G2_before_after.png` | Game normalisation improves AUC without hurting any pair | "정규화가 정말 필요한가?" |
| A04 | `A04_G9_models.png` | Complex models do not beat logistic regression | "딥러닝은?" |
| A05 | `A05_G14_learning_curve.png` | More data adds only +0.03–0.06 | "데이터가 적어서 아닌가? 0.8을 못 넘는 이유는?" |
| — | (본문 F4로 이동) | | |
| — | (본문 F1로 이동) | | |
| A08 | `A08_G3_baselines.png` | Timing or season alone cannot predict pitch type | "시간·시즌 차이 아닌가?" |
| A09 | `A09_G8_phase_curve.png` | Pitch information is spread over the whole motion | "언제부터 갈리나?" |
| A10 | `A10_C0_difference_size_all_pairs.png` | How large are the pose differences? | "자세 차이 자체는 얼마나?" |
| A11 | `A11_C1_cueto_mean_pose_strip.png`, `A11_C1_darvish_mean_pose_strip.png` | Mean pose by pitch type | "실제로 어떻게 다른가?" |
| A12 | `A12_G10_cueto_ff_si_evidence.png` | Full four-seam vs sinker diagnosis | "FF–SI를 더 자세히" |
| A13 | `A13_G13_sensitivity.png` | Sensitivity checks (feature set, DTW, window, cohort) | "다른 설정이면?" |
| A14 | `A14_G6_trajectories_*.png` | Joint-angle trajectories | "어느 관절?" |
| A15 | `A15_G7_effect_size.png` | Effect size by joint × phase | "어느 관절·시점?" |
| A16 | `A16_G4_prev_pitch_delta.png` | Previous pitch adds nothing | "직전 구종을 쓰면?" |
| A17 | `A17_C3_cueto_same_game.png`, `A17_C3_darvish_same_game.png` | Example pitches from one game | "예시를 보여달라" |

시간이 부족하면 A01–A05만 만든다. A08–A17은 질문이 나오면 그림 파일을 바로 연다.

---

## 3. 예상 질문과 답 (EN, 한두 문장)

- **Is the sample too small?**
  > "Learning curves add only 0.03–0.06 from 40% to 100% of the data, and four-seam vs sinker stays at chance even when matched in size to a pair that works (A05)."
- **Why not deep learning?**
  > "LSTM and MiniRocket did not beat logistic regression except one pair; with 300–1,300 pitches a simple model is enough (A04)."
- **Set position with runners on?**
  > "Pose does detect runners, but using only bases-empty pitches gives the same or higher AUC (F4)."
- **Is the context model just class imbalance?**
  > "No. AUC is insensitive to class ratio, and 1:1 downsampling (Darvish FF–SL) gives the same result. Context works because pitch choice depends on the count (F1)."
- **Why below 0.8 for some pairs?**
  > "0.8 was not a pre-set threshold. Darvish FF–SL has a small test set (dev CV 0.88); the breaking-ball pairs have a moderate signal (A05)."
- **Does the model learn the camera?**
  > "Raw pose can predict the season with AUC 0.999, which is why we normalise per game. After normalisation, the game average alone gives only 0.54–0.59."
- **Generalise to other pitchers?**
  > "Not tested. We train per pitcher; our claim is new games of the same pitcher."
- **Is this pre-registered?**
  > "Yes for the four new pairs and model comparisons (plans hashed before testing). Darvish normalisation was added after the first test and is labelled post hoc."

---

## 4. 작업 순서 (창민, 1시간 — 12일 전까지 완성해서 전달)
| 시간 | 할 일 | 나(Claude)에게 할 질문 |
|---|---|---|
| 0–5분 | 팀 템플릿을 열고 R1·R2·F2·F3 + 부록 A01–A05의 빈 틀을 만든다 | — |
| 5–25분 | R1·R2: 그림을 넣고 헤드라인·bullet을 붙인다 | "bullet 더 짧게" |
| 25–40분 | F2·F3: 그림을 넣고 Findings 형식(관찰 → 데이터 → 설명 → 다음)으로 정리한다 | "F3 두 그림 배치 어떻게?" |
| 40–50분 | 부록 A01–A05를 만든다 | "A01 표 영어로 만들어줘" |
| 50–55분 | 지혜님(F1)·준호님(F4)·동후님(0.1–0.3)께 그림과 문장을 보낸다 | "카톡 메시지 써줘" |
| 55–60분 | 대본을 읽으며 시간을 잰다 (창민 파트 2분 10초) | "대본 줄여줘" / "예상 질문 연습" |

## 5. 표기 원칙
| 결과 | 표기 |
|---|---|
| 새 4개 비교의 사다리, 추가 모델 | 사전 등록 (`PLAN.md`, `PLAN_models2.md`, test 1회) |
| 다르빗슈 FF–ST·FF–SL 정규화와 새 split | 사후 등록 |
| 진단, 학습곡선, 주자 점검, 자세 차이, 민감도, FF–SI 순열 검정 | 탐색적 (train+val만) |

"Confirmed / proven"이라는 말은 쓰지 않는다. "We found / suggests"라고 쓴다.

---

## 6. 수치 표 (부록·질문 대비)


**표 2-1 데이터**
| 비교 | 학습(train) | 검증 | test | test 경기 |
|---|---|---|---|---|
| Darvish FF vs ST | 1,044 | 252 | 232 | 25 |
| Darvish FF vs SL (2019–23) | 613 | 124 | 120 | 16 |
| Darvish ST vs SL (2019–23) | 522 | 101 | 105 | 16 |
| Cueto FF vs SL | 291 | 57 | 62 | 20 |
| Cueto FF vs SI | 238 | 53 | 48 | 20 |
| Cueto SL vs SI | 245 | 58 | 50 | 20 |

- split: 경기 단위로 나누고, 시즌 × **비교하는 모든 구종**으로 층화했다(`../splits/SPLIT_CRITERIA.md`). val과 test에 각 15%.

**표 3-1 사다리**
| 칸 | 입력 |
|---|---|
| B0 | 구종 비율 (우연) |
| B1 | 상황 (볼카운트, 아웃, 주자, 이닝, 타자 좌우, 점수 차) |
| P1 | 착지(FS) 자세 |
| P2 | 다리 최고점 + 착지 자세 |
| P3 | + 32구간 궤적 |
| P4 | + 걸린 시간 |
| P4+B1 | 자세 + 상황 |

**표 4-1 핵심 결과 (정규화, test AUC [95% CI])**
| 비교 | B1 상황 | P4 자세 | P4 − B1 | 판정 |
|---|---|---|---|---|
| Darvish FF vs ST | 0.55 | **0.90** [0.85, 0.95] | +0.35* | 통과 |
| Darvish FF vs SL | 0.67 | 0.77 [0.64, 0.89] | +0.10 | P4 > 0.5, 상황 대비 이득은 확인 못 함 |
| Darvish ST vs SL | 0.58 | 0.76 [0.68, 0.83] | +0.19* | 통과 |
| Cueto FF vs SL | 0.53 | 0.82 [0.74, 0.90] | +0.29* | 통과 |
| Cueto FF vs SI | **0.74** | 0.61 [0.47, 0.77] | −0.13 | 미통과 |
| Cueto SL vs SI | 0.59 | 0.78 [0.67, 0.91] | +0.19* | 통과 |

- 사전 규칙: P4 CI 하한 > 0.5, P4 − B1 > 0.
- \*: 경기 단위 bootstrap 95% CI가 0을 넘음.

**표 5-1 칸 사이 차이 (test)**
| 비교 | P2 − P1 | P3 − P2 (궤적) | P4 − P3 (시간) | P3 − M7 (순서) |
|---|---|---|---|---|
| Darvish FF vs ST | — | +0.12* | +0.00 | +0.07* |
| Darvish ST vs SL | +0.10* | +0.09 | +0.00 | +0.08 |
| Cueto FF vs SL | +0.05 | +0.14 | +0.08* | −0.02 |
| Cueto SL vs SI | +0.10* | +0.13 | +0.00 | +0.04 |

**표 10-1 0.8 미만 원인**
| 비교 | test | 개발 CV | 데이터 40% → 100% | 원인 |
|---|---|---|---|---|
| Darvish FF vs SL | 0.77 | 0.88 | 0.84 → 0.88 | test가 작음 (16경기, 120구) |
| Darvish ST vs SL | 0.76 | 0.67 | 0.63 → 0.67 | 신호가 중간 크기 (변화구끼리) |
| Cueto SL vs SI | 0.78 | 0.77 | 0.74 → 0.77 | 신호가 중간 크기 |
| Cueto FF vs SI | 0.61 | 0.56 | 0.52 → 0.56 | 자세 차이 없음 |

