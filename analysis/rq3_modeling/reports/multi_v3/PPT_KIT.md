# RQ3 발표 키트 — 짧은 발표용 (12/12)

작성: 2026-12-08 (짧은 발표용으로 다시 구성). 수치는 모두 `multi_v3/` CSV와 README에서 가져왔다.

**그림 위치**
- 본 발표: `ppt_figures/main/`
- 부록: `ppt_figures/appendix/`

모두 링크이고 원본은 `figures/`에 있다. 그림 글자는 영어, 제목은 가운데 정렬이다.

**발표 시간 가정**
- 본 슬라이드 5장(표지 제외), 약 5분으로 잡았다.
- 3분이면 S2의 그림을 빼고, S4 설명을 한 문장으로 줄인다.
- RQ3가 팀 발표의 한 부분이면 S2–S6만 쓴다.

---

## 0. 핵심 주장 3개

발표에서 남겨야 할 메시지는 이 3개뿐이다. 나머지는 모두 부록으로 보낸다.

1. **동작만으로 구종을 맞힌다.**
   - 공을 놓기 전 2D 자세만으로, 처음 보는 경기의 구종을 맞힌다.
   - 6개 조합 중 4개에서 상황 정보(볼카운트·주자 등)보다 유의하게 높다.
   - 최고는 다르빗슈 FF vs ST로, 자세 0.90 vs 상황 0.55다.
2. **정보는 동작의 흐름에 있다.**
   - 자세 두 장 → 궤적: 5개 조합에서 +0.05–0.14
   - 시간(동작 길이) 추가: 거의 0
   - 방송 영상이라 경기 단위 정규화가 필요하다 (FF–ST 0.84 → 0.90).
3. **동작이 같으면 실패한다.**
   - 쿠에토 포심 vs 싱커는 같은 직구 계열이라 몸 관절 자세 차이가 없다.
   - 특징 281개 중 0.6을 넘는 것이 4개, 순열 검정 p = 0.24다.
   - 이때는 상황(볼카운트)이 이긴다.

단순한 로지스틱 회귀가 LightGBM·LSTM과 같거나 낫다. 이 점은 결론 슬라이드에 한 줄로만 넣는다.

---

## 1. 본 발표 슬라이드

헤드라인은 슬라이드 맨 위 제목에 그대로 쓴다. 주장형 문장이다. 그림 제목은 데이터만 설명하므로 헤드라인과 겹치지 않는다.

### S1. 표지
- **Title:** Can the Body Tip the Pitch? Predicting Pitch Type from Pre-release 2D Pose
- **Subtitle:** RQ3 · Darvish & Cueto · broadcast video
- 팀원 이름, 날짜

### S2. Question & Approach
- **Headline:** Can we tell the pitch type before the ball is released?
- **그림:** 왼쪽에 투구 단계 모식도를 PPT 도형으로 그린다.
  - Peak knee height → Foot strike → (Release)
  - 앞의 두 점 사이 구간만 "What we use"로 강조한다.
  - 시간이 남으면 `main/S2_optional_C3_darvish_same_game.png`의 한 줄을 잘라 넣는다.
- **Bullets (EN):**
  - Data: broadcast video → 2D body pose (12 joints), 2 pitchers, 6 pitch-type pairs
  - Window: peak knee height → foot strike (before release)
  - Model: logistic regression; add inputs step by step
  - Test: held-out games only, evaluated once (ROC-AUC, 0.5 = chance)
  - Pose is centred on each game's average pose (removes camera/stadium differences)
- **Script (≈50 s):**
  > "Our question is simple: can you tell which pitch is coming from the pitcher's body alone, before the ball is released? We used broadcast video of Darvish and Cueto and extracted 2D body pose. We only look at the window from peak knee height to foot strike. We train a simple logistic regression and test it on games the model has never seen, only once. One important step: because cameras differ from game to game, we subtract each game's average pose."

### S3. Main result
- **Headline:** Pre-release pose beats game context in 4 of 6 pitch pairs
- **그림:** `main/S3_K1_headline.png`
- **Bullets (EN):**
  - Best: Darvish four-seam vs sweeper — pose **0.90** vs context 0.55
  - Pose is above chance in 5 of 6 pairs (0.76–0.90)
  - Exception: Cueto four-seam vs sinker — context wins (0.74 vs 0.61)
- **Script (≈60 s):**
  > "Grey is a model that only knows the game situation: count, runners, outs, batter side. Blue is our pose model. For Darvish's four-seam versus sweeper, pose reaches 0.90, while context is barely above chance. In four of six pairs, pose is significantly better than context. The one clear exception is Cueto's four-seam versus sinker, which I'll come back to."

### S4. What carries the signal
- **Headline:** The movement trajectory adds information; timing does not
- **그림:** `main/S4_K2_input_ladder.png`
- **Bullets (EN):**
  - Two key poses → full trajectory: **+0.05 to +0.14** in 5 pairs
  - Adding movement duration: ≈ 0 (one exception, Cueto FF–SL)
  - Game normalisation matters: Darvish FF–ST 0.84 → 0.90, FF–SL 0.65 → 0.77
- **Script (≈50 s):**
  > "We added inputs one at a time. A single foot-strike pose is weak. Adding the full movement path between the two key poses gives the biggest jump, the shaded area. Adding how long the motion takes adds almost nothing. So the cue is in the shape of the movement, not its speed. And without per-game normalisation, the model partly learns the camera, not the pitcher."

### S5. When it fails
- **Headline:** When two pitches share the same motion, pose cannot separate them
- **그림:**
  - 왼쪽 큰 그림: `main/S5a_K3_cueto_ff_si_no_signal.png`
  - 오른쪽 작은 그림: `main/S5b_G11_cueto_count_ff_si.png`
  - 공간이 부족하면 G11은 부록 A07로 보내고 숫자만 말한다.
- **Bullets (EN):**
  - Cueto four-seam vs sinker: only 4 of 281 features exceed AUC 0.6
  - Pose model = shuffled labels (p = 0.24); other Cueto pairs p ≈ 0.01
  - Context wins because of pitch selection by count: sinker 59% at 0-0, four-seam 94% at 2-2
- **Script (≈60 s):**
  > "Why does four-seam versus sinker fail? Both are fastballs, and the body moves the same way. On the left, no single body feature separates them, and the full model is no better than random labels. Cueto's other pairs are clearly separable. The difference between a four-seam and a sinker is in the grip and wrist, which 2D body joints do not capture. Instead, Cueto chooses the pitch by count. He throws sinkers early in the count and four-seamers with two strikes, so context wins here."

### S6. Takeaways
- **Headline:** Takeaways
- **Bullets (EN):**
  1. Pre-release 2D pose predicts pitch type in unseen games (up to AUC 0.90)
  2. The signal is in the movement trajectory, not timing; per-game normalisation is essential
  3. It fails when pitches share the motion (four-seam vs sinker)
  4. A simple logistic regression matches LightGBM, MiniRocket and LSTM
- **Limitations (작은 글씨):** same pitcher, new games only · test sets are small (16–25 games) · 2D broadcast pose has no grip or wrist detail
- **Script (≈40 s):**
  > "To summarise: the body does tip the pitch, but only when the pitches are thrown with different motions. The information is in the trajectory, and a simple model is enough. Our results apply to new games of the same pitcher, and test sets are small, so confirming on more pitchers is the next step."

**합계:** 약 4분 20초. 표지와 전환을 넣으면 5분이다.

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
| A06 | `A06_G15_runners.png` | Results hold when only bases-empty pitches are used | "주자가 있으면 세트포지션이라 자세가 바뀌지 않나?" |
| A07 | `A07_G5_count_ablation.png` (+ 지혜님 볼카운트 그림) | Context strength comes from the ball-strike count | "상황 모델은 왜 강한가?" |
| A08 | `A08_G3_baselines.png` | Timing or season alone cannot predict pitch type | "시간·시즌 차이 아닌가?" |
| A09 | `A09_G8_phase_curve.png` | Pitch information is spread over the whole motion | "언제부터 갈리나?" |
| A10 | `A10_C0_difference_size_all_pairs.png` | How large are the pose differences? | "자세 차이 자체는 얼마나?" |
| A11 | `A11_C1_cueto_mean_pose_strip.png`, `A11_C1_darvish_mean_pose_strip.png` | Mean pose by pitch type | "실제로 어떻게 다른가?" |
| A12 | `A12_G10_cueto_ff_si_evidence.png` | Full four-seam vs sinker diagnosis | "FF–SI를 더 자세히" |
| A13 | `A13_G13_sensitivity.png` | Sensitivity checks (feature set, DTW, window, cohort) | "다른 설정이면?" |
| A14 | `A14_G6_trajectories_*.png` | Joint-angle trajectories | "어느 관절?" |
| A15 | `A15_G7_effect_size.png` | Effect size by joint × phase | "어느 관절·시점?" |
| A16 | `A16_G4_prev_pitch_delta.png` | Previous pitch adds nothing | "직전 구종을 쓰면?" |
| A17 | `A17_C3_cueto_same_game.png` | Example pitches from one game | "예시를 보여달라" |

시간이 부족하면 A01–A07만 만든다. A08–A17은 질문이 나오면 그림 파일을 바로 연다.

---

## 3. 예상 질문과 답 (EN, 한두 문장)

- **Is the sample too small?**
  > "Learning curves add only 0.03–0.06 from 40% to 100% of the data, and four-seam vs sinker stays at chance even when matched in size to a pair that works (A05)."
- **Why not deep learning?**
  > "LSTM and MiniRocket did not beat logistic regression except one pair; with 300–1,300 pitches a simple model is enough (A04)."
- **Set position with runners on?**
  > "Pose does detect runners, but using only bases-empty pitches gives the same or higher AUC (A06)."
- **Is the context model just class imbalance?**
  > "No. AUC is insensitive to class ratio, and 1:1 downsampling (Darvish FF–SL) gives the same result. Context works because pitch choice depends on the count (A07)."
- **Why below 0.8 for some pairs?**
  > "0.8 was not a pre-set threshold. Darvish FF–SL has a small test set (dev CV 0.88); the breaking-ball pairs have a moderate signal (A05)."
- **Does the model learn the camera?**
  > "Raw pose can predict the season with AUC 0.999, which is why we normalise per game. After normalisation, the game average alone gives only 0.54–0.59."
- **Generalise to other pitchers?**
  > "Not tested. We train per pitcher; our claim is new games of the same pitcher."
- **Is this pre-registered?**
  > "Yes for the four new pairs and model comparisons (plans hashed before testing). Darvish normalisation was added after the first test and is labelled post hoc."

---

## 4. 12일 작업 순서 (1시간)

| 시간 | 할 일 | 나(Claude)에게 할 질문 |
|---|---|---|
| 0–5분 | 팀 템플릿을 열고 슬라이드 6장 + 부록 7장의 빈 틀을 만든다 | — |
| 5–15분 | S2를 만든다. 투구 단계 모식도는 도형 3개와 화살표, 강조 박스로 그린다 | "S2 모식도 도형 배치 다시 알려줘" |
| 15–30분 | S3–S5에 그림을 넣고 헤드라인·bullet을 붙여넣는다 | "S5 두 그림 배치 어떻게?" / "bullet 더 짧게" |
| 30–35분 | S6 결론 | — |
| 35–50분 | 부록 A01–A07을 만든다. 그림 하나와 헤드라인 한 줄씩 | "A01 표 영어로 만들어줘" |
| 50–60분 | 대본을 읽으며 시간을 재고, 숫자를 이 문서와 대조한다 | "대본 4분으로 줄여줘" / "예상 질문 연습" |

**미리 받아둘 것:** 지혜님 볼카운트 그림 원본(A07). 한국어면 영어 라벨 버전을 요청한다.

---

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

