# Feature 검증 — 다중공선성, Granger causality, 측정 신뢰도

대상: 보정 없는 결과 `data/runs/gerrit_cole_v2/`, main FF 2022–23 (투구 1,622개, 경기 66개). 2026-11-07.
코드: `feature_validation.py` (실행: `python feature_validation.py config_gerrit_cole.yaml`, 약 1분).
결과: `data/runs/gerrit_cole_v2/feature_validation/` (표 7개, 그림 2개, 로그).

> **투구 위치(zone) label 은 쓰지 않았다.** RQ3 평가 경기를 먼저 떼어 놓기 전에 label 로 feature 를 고르면 평가가 낙관적으로 치우친다(설계 문서 원칙).
> "feature 가 투구 위치와 관련 있는가"는 경기 split 확정 뒤 학습 경기 안에서 한다. 이 문서는 label 없이 판단할 수 있는 것만 다룬다.

## 한눈에

| 검증 | 결과 |
|---|---|
| 다중공선성 | 요약 feature 259개 중 88개가 37개의 "거의 같은 값" 묶음(모든 쌍 \|rho\| ≥ 0.9)을 이룬다 → 대표만 남기면 208개. 대표끼리 VIF > 10 이 134개 → 필수 feature 는 두고 42개를 더 빼면 166개 (필수 아닌 것 최대 VIF 8.5, 필수 28개도 모두 ≤ 10) |
| Granger causality | 30fps 에서는 대부분 같은 frame 에서 함께 움직인다 (교차상관 최대 lag 0). 방향성이 뚜렷한 것은 골반 회전 → 어깨 회전 (`hip_dx → shoulder_dx`), 팔꿈치 각도 → 손목 속도 정도 |
| 측정 신뢰도 | 이벤트 시점 feature 72개 중 평활에 민감한 것 12개, 측정 잡음이 투구 간 차이의 절반을 넘는 것 10개 |
| 경기 영향 | 투구 간 차이 중 경기로 설명되는 비율(η²) 중앙값 0.2. 27개는 0.5 를 넘는다 (주로 준비 자세·windup 의 손목·팔꿈치 위치) |
| 선별 | 요약 feature 261개 → **필수 28** (투구폼 분석에 항상 포함, 그중 12개는 확인할 점 있음) + **core 111**, caution 69, redundant 51, exclude 2 (`feature_screening.csv`, `must_keep_features.csv`) |

## 1. 다중공선성

**방법**
- 요약 feature(투구당 1행) 중 meta·QC 를 뺀 261개. 상수 2개(`pelvis_x@pkh`, `pelvis_y@pkh` — 원점이 PKH 골반이라 정의상 0)를 빼고 259개.
- **Spearman 상관 행렬**: 각도·속도처럼 정규분포가 아니거나 비선형인 값이 많아 순위 상관을 썼다. 쌍마다 둘 다 값이 있는 투구로 계산.
- **중복 묶음**: 거리 1 − |rho| 로 계층 군집(complete linkage). 묶음 안 **모든 쌍이 |rho| ≥ 0.9** 가 되게 잘랐다.
  대표 = **필수 feature (4절)** → 결측이 적은 것 → 문헌 근거가 직접적인 것(direct > indirect > hypothesis) → 묶음 안에서 가장 중심(평균 |rho| 최대).
- **VIF**: 대표 중 coverage ≥ 0.8 인 208개로 계산 (Spearman 상관 행렬의 역행렬 대각). 필수 feature 는 빼지 않고, 나머지에서 VIF > 10 을 큰 것부터 하나씩 뺐다.

![요약 feature Spearman 상관 (계층 군집 순서)](figures/feature_spearman_heatmap.png)

![|rho| 분포와 중복 예시](figures/feature_multicollinearity_examples.png)

왼쪽: 33,411 쌍의 |rho| 분포 (log 축). 대부분 0.5 아래이고, 0.9(빨간 선)를 넘는 쌍은 0.3% 뿐이다. 오른쪽 3개: 중복 묶음 예시. `pelvis_x@fs` 와 PKH→FS 골반 이동량은 원점이 PKH 골반이라 정의상 같은 값(rho 1.00)이고, 나머지 둘은 거의 같은 순위를 주는 "사실상 중복"(rho 0.96)이다.


**결과**
- 전체 33,411 쌍 중 |rho| ≥ 0.9 는 0.3%, ≥ 0.7 은 2.3%, 중앙값 0.09 → 대부분은 서로 다른 정보다. 진한 블록은 같은 관절·같은 시점에서 나온 feature 들이다.
- 큰 중복 묶음 예 (대표 → 같은 값으로 볼 수 있는 것):

| 크기 | 대표 | 묶음 |
|---|---|---|
| 7 | `shoulder_dx@fs` | `hip_dx@fs`, `bc_throw_elbow_x@fs`, PKH→FS·FS→BR* 의 `shoulder_dx`/`hip_dx` 변화량 등 |
| 4 | `wrist_at_brproxy_y` (필수) | `bc_throw_wrist_y@br_proxy`, `wrist_rel_shoulder_y@br_proxy`, `bc_throw_wrist_y_arm_action_min` |
| 3 | `throw_elbow_angle_windup_sd` | 같은 feature 의 windup max, range |
| 3 | `proj_trunk_tilt_deg@pkh` | windup·stride 최소값 |
| 3 | `bc_throw_wrist_x@br_proxy` | `wrist_rel_shoulder_x@br_proxy`, `proj_throw_arm_deg@br_proxy` |

  전체 목록: `redundant_clusters.csv`. 중복은 대부분 (1) 같은 양을 다른 기준점으로 잰 것(`bc_*` vs `wrist_rel_shoulder_*`), (2) 이벤트 값과 그 phase 의 최소·최대, (3) SD 와 range 에서 나온다.
- VIF: 대표 208개 중 134개가 처음에 VIF > 10. 필수 feature 는 두고 큰 것부터 42개를 빼면 남은 166개 중 필수 아닌 것은 모두 VIF ≤ 8.5, 필수 28개도 모두 ≤ 10 이다. 빼는 순서: `vif_drop_order.csv` (처음 빠지는 것은 `bc_throw_wrist_x@br_proxy` 172, `shoulder_dx@fs` 69).
  **VIF 로 뺀 42개는 "다른 feature 들의 조합으로 거의 설명된다"는 뜻이지 쓸모없다는 뜻은 아니다.** 선형 모델·해석용 회귀에는 VIF 집합(`in_low_vif_set`), 트리·신경망 모델에는 대표 집합을 권장한다.

![VIF 분포와 제거 과정](figures/feature_vif.png)

왼쪽: 대표 208개의 처음 VIF (log10, 빨간 선 = VIF 10). 오른쪽: 필수가 아닌 것 중 큰 것부터 하나씩 뺄 때의 VIF. 42번째에서 10 아래로 내려간다.


## 2. Granger causality

**질문:** 한 시계열의 과거가 다른 시계열의 다음 값을 예측하는 데 도움이 되는가 — 근위(골반·몸통)에서 원위(팔·손목)로 가는 순서가 보이는가.

**방법**
- 시계열 feature(원래 시간축), PKH ~ BR* 구간 (투구당 약 27 frame), 구간 안 결측이 없는 투구만. 1차 차분(추세 제거), lag 1·2 frame.
- 미리 정한 8쌍, 두 방향 모두: 골반선→어깨선 각도, `hip_dx`→`shoulder_dx`, 앞무릎→골반선, 골반 이동→골반선, 어깨선→던지는 어깨, 어깨→팔꿈치, 팔꿈치→손목 속도, 몸통 기울기→손목 속도.
- 두 가지 검정: (a) 투구마다 F 검정 → 기각 비율, (b) 모든 투구를 투구 고정효과로 묶은 회귀의 **추가 설명력(partial R²)**.
- **기준선(surrogate)**: 원인 후보 시계열을 다른 투구의 것으로 바꿔 짝을 깬 뒤 같은 검정. 실제 관계가 없을 때 나오는 값이다.
- 평활 전 좌표(`features_ts_nosmooth.npz`)로도 반복 — 중심 창 평활이 앞뒤 frame 을 섞기 때문.

**결과 (lag 1, 추가 설명력: 정방향 / 역방향 / 기준선)**

| 쌍 | 평활 후 | 평활 전 | 판단 |
|---|---|---|---|
| `hip_dx → shoulder_dx` (골반 → 어깨 회전) | **0.20** / 0.05 / 0.01 | **0.06** / 0.005 / 0.02 | 방향성 있음 |
| `throw_elbow_angle → spd_throw_wrist` | **0.085** / 0.001 / 0.002 | **0.067** / 0.002 / 0.004 | 방향성 있음 (같은 관절을 공유해 기계적으로 묶인 부분 포함) |
| `proj_trunk_tilt_deg → spd_throw_wrist` | 0.15 / 0.07 / 0.08 | 0.17 / 0.001 / 0.07 | 기준선 대비 약함 |
| 골반선 → 어깨선, 어깨선 → 던지는 어깨, 어깨 → 팔꿈치 | ≤ 0.012 / ≈ 0 / ≤ 0.001 | ≤ 0.005 | 방향은 맞지만 아주 작음 |
| 앞무릎 → 골반선 | 0.003 / 0.011 | 0.004 / 0 | 없음 |
| 골반 이동 → 골반선 | 0.005 / 0 / 0.006 | 0.003 / 0.003 | 없음 |

![Granger 추가 설명력](figures/feature_granger_partial_r2.png)

파랑(정방향)이 회색(역방향)과 주황(짝을 섞은 기준선)보다 뚜렷하게 긴 것은 `hip_dx → shoulder_dx` 와 `throw_elbow_angle → spd_throw_wrist` 뿐이다 (평활 전후 모두). 몸통 기울기 → 손목 속도는 기준선도 커서 약하다.


- **투구별 F 검정의 기각 비율은 해석하면 안 된다.** 짝을 깬 기준선에서도 대부분 20% 이상(최대 56%)이 기각됐다 (우연이면 5%). 모든 투구가 비슷한 시간 모양으로 움직여서, 다른 투구의 시계열도 "예측에 도움"이 되기 때문이다. 그래서 판단은 고정효과 회귀의 추가 설명력을 기준선과 비교해 했다.

![투구별 F 검정 기각 비율: 실제 vs 기준선](figures/feature_granger_reject_rate.png)

- **차분 시계열의 교차상관은 대부분 lag 0 에서 가장 크다.** 30fps(33 ms) 에서는 골반→어깨→팔→손목 순서가 1~2 frame 안에 일어나서, 시간 순서를 frame 단위로 갈라 보기 어렵다 (예전에 kinematic sequence 판별이 안 됐던 것과 같은 이유).

![차분 시계열 교차상관](figures/feature_granger_xcorr.png)

- **결론:** Granger 결과는 feature 를 고르거나 빼는 근거로 쓰기에는 약하다. 근위→원위 방향은 회전 proxy(`hip_dx → shoulder_dx`)에서만 뚜렷하다. 이 결과는 실제 인과가 아니라 "예측상 선후"다.

## 3. 측정 신뢰도와 경기 영향

![경기 비중 분포와 이벤트 시점 feature 의 측정 신뢰도](figures/feature_reliability_overview.png)

**방법**
- **평활 민감도**: 이벤트 시점 값(`@pkh`, `@fs`, `@br_proxy`)의 평활 전후 차이 중앙값 ÷ 투구 간 SD. 0.3 을 넘으면 주의.
- **측정 잡음 비**: 준비 자세(onset 직전 0.25 s, 투수가 거의 정지) 안에서 1차 추세를 뺀 흔들림의 중앙값 ÷ 그 이벤트에서의 투구 간 SD. 0.5 를 넘으면 주의.
  준비 자세에도 실제 미세 동작(앞다리 준비 등)이 섞여 있어 **잡음을 크게 잡는 쪽(보수적)** 이다.
- **경기 비중 η²**: 투구 간 차이 중 `game_id` 로 설명되는 비율. 카메라·경기 조건이 섞인 정도를 본다. 우연 수준은 약 0.04 (경기 66개, 투구 1,622개). 0.5 를 넘으면 주의.

**결과**
- 평활 민감도 > 0.3: 12개. 가장 큰 것은 `throw_elbow_angle@br_proxy` (0.55), `bc_throw_elbow_x@br_proxy`, `lead_hip_angle@fs`, `hip_dx@br_proxy`, `lead_knee_angle@fs`.
  BR*·FS 처럼 빠르게 움직이는 순간의 한 frame 값이 평활에 크게 흔들린다.

![평활 민감도 예시](figures/feature_smoothing_examples.png)

왼쪽: 평활 민감도가 가장 작은 feature (점이 대각선 위). 오른쪽: 가장 큰 `throw_elbow_angle@br_proxy` — BR* 한 frame 의 팔꿈치 각도는 평활 전후로 크게 달라진다.

- 측정 잡음 비 > 0.5: 10개. `hip_dx@br_proxy`·`hip_dx@pkh` (≈2), `lead_knee_angle@br_proxy` (1.8), `lead_knee_angle@pkh` (1.1).
  골반 너비 방향 값(`hip_dx`)은 화면에서 작아 잡음 비율이 크고, PKH 앞무릎 각도는 투구 간 차이가 원래 아주 작다.
- 경기 비중 η²: 중앙값 약 0.2 (우연 수준의 5배). 0.5 를 넘는 27개는 주로 **PKH·windup 의 손목·팔꿈치 위치**
  (`wrist_rel_shoulder_y@pkh` 0.85, `bc_throw_wrist_y@pkh` 0.85, `bc_throw_elbow_x@pkh` 0.82). 경기마다 글러브 셋업·카메라가 달라지는 영향으로 보이며, 경기 간 비교에 쓰면 카메라 차이를 동작 차이로 잘못 읽을 수 있다.

![경기 영향 예시](figures/feature_game_effect_examples.png)

위: 경기 비중이 가장 큰 `wrist_rel_shoulder_y@pkh` (η² 0.85) — 경기마다 상자가 계단처럼 위로 올라가, 투구 간 차이 대부분이 "어느 경기냐"로 설명된다. 아래: 경기 비중이 작은 feature (η² 0.08) — 경기마다 상자가 거의 같은 높이다.


## 4. 선별 결과 (`feature_screening.csv`, `must_keep_features.csv`)

### 필수 feature (투구폼 분석에 항상 포함, 28개)

데이터 기준만으로 고르면 문헌에서 핵심으로 보는 feature(앞무릎·팔꿈치·stride 등)가 caution 으로 밀린다. 그래서 **투구폼 분석에 빠지면 안 되는 feature 를 먼저 정해 항상 포함**했다.
label·RQ 결과를 보기 전에 정한 목록이다 (2026-11-07 확정, 코드 `MUST_KEEP`). 필수 feature 는 중복 묶음에서 대표가 되고, VIF 단계에서도 빼지 않는다.
주의 조건에 걸리면 빼는 대신 **"확인할 점"** 으로 기록한다.

| 영역 | feature | 의미 | 확인할 점 |
|---|---|---|---|
| 템포 | `d_onset_pkh_ms`, `d_pkh_fs_ms`, `d_fs_br_ms`, `d_onset_br_ms` | windup·stride·arm action·전체 시간 | — |
| 다리 들기 | `lead_hip_angle@pkh` | 다리 들기 높이 | — |
| | `lead_knee_angle@pkh` | 다리 들기 자세 | 측정 잡음 비 1.13 |
| stride | `ankle_dist@fs`, `pelvis_x@fs` | stride 길이, 골반 전진 | 경기 비중 η² 0.68, 0.62 → 경기 안 비교 권장 |
| 앞다리 | `lead_knee_angle@fs` | 착지 때 앞무릎 | 평활 민감도 0.48, 측정 잡음 비 0.87 |
| | `lead_knee_angle@br_proxy` | release 때 앞무릎 버팀 | 평활 0.35, 잡음 비 1.77, BR* 한 frame 값 |
| 몸통 | `proj_trunk_tilt_deg@fs` | 착지 때 몸통 기울기 | — |
| | `proj_trunk_tilt_deg@br_proxy` | release 때 몸통 기울기 | BR* 한 frame 값 |
| 회전 | `proj_hip_line_deg@fs`, `proj_shoulder_line_deg@fs` | 착지 때 골반·어깨 방향 (분리) | — |
| | `proj_sep_lag_ms`, `tcross_shoulder_dx_ms` | 골반–어깨 회전 시차, 어깨 회전 시점 | — |
| 던지는 팔 | `throw_shoulder_angle@fs` | 착지 때 어깨 벌림 | — |
| | `throw_elbow_angle@fs` | 착지 때 팔꿈치 (arm cocking) | 평활 민감도 0.32 |
| | `throw_shoulder_angle@br_proxy` | release 때 arm slot | BR* 한 frame 값 |
| | `throw_elbow_angle@br_proxy` | release 때 팔꿈치 | 평활 민감도 0.55, BR* 한 frame 값 |
| 글러브 팔 | `glove_elbow_angle@fs` | 착지 때 글러브 팔 | — |
| release 위치 | `wrist_at_brproxy_x`, `wrist_at_brproxy_y` | release point 가로·높이 | BR* 한 frame 값 |
| 속도 | `s4_wrist_peak_speed`, `peak_spd_pelvis` | 손목·골반 최고 속도 | — |
| 운동 사슬 | `tpeak_spd_pelvis_ms`, `tpeak_spd_throw_elbow_ms` | 골반·팔꿈치 속도 peak 시점 | — |
| 일관성 | `cons_rmse_all_prerelease` | release 전 동작의 template 대비 차이 (RQ1) | template 의존 → RQ3 평가 전 학습 경기 template 으로 다시 계산 |

- 필수로 정하면서 바뀐 대표: `d_onset_br_ms` 가 `tmap_prerelease_ms` (rho 0.95) 대신, `wrist_at_brproxy_y` 가 `bc_throw_wrist_y@br_proxy` (0.94) 대신 대표가 됐다.
- 후보였다가 뺀 것: `tcross_hip_dx_ms` (골반 회전 시점) — 어깨 회전 시점과 rho 0.94 로 거의 같고, 골반–어깨 차이는 `proj_sep_lag_ms` 가 담는다.
- **확인할 점이 있는 12개는 빼지 않는다.** 결론을 낼 때 평활 전 버전, 경기 안 비교, BR* ±1 frame 값으로 결론이 같은지 함께 확인한다.

### 전체 등급

| 등급 | 수 | 기준 | 쓰는 법 |
|---|---:|---|---|
| **must_keep** | 28 | 위 필수 목록 | **항상 포함.** 확인할 점이 있으면 민감도 확인 |
| **core** | 111 | 중복 묶음의 대표이고, 주의 조건에 하나도 걸리지 않음 | 우선 후보 |
| **caution** | 69 | 대표이지만 하나 이상 해당: template 의존 `fit_scope = all_data` (26), 경기 비중 > 0.5 (25), BR* 한 frame 값 (16), 측정 잡음 비 > 0.5 (7), 평활 민감도 > 0.3 (7) | 쓸 수 있지만 민감도 분석 필요. template 의존 feature 는 RQ3 독립 평가 전에 학습 경기 template 으로 다시 계산 |
| **redundant** | 51 | 중복 묶음에서 대표가 아닌 것 | 대표(`representative` 열)로 대신 |
| **exclude** | 2 | 상수 (`pelvis_x@pkh`, `pelvis_y@pkh`) | 쓰지 않음 |

**권장 기본 입력: 필수 28 + core 111 = 139개.** caution 은 민감도 분석과 함께 추가한다.

![group 별 선별 등급](figures/feature_screening_by_group.png)

group 별 필수 / core / caution / redundant: 이벤트 시점 값 15 / 16 / 31 / 8, phase 요약 0 / 60 / 12 / 21, 이벤트 사이 변화량 0 / 30 / 0 / 18, 구간 시간 5 / 2 / 0 / 0,
속도 peak 3 / 3 / 0 / 1, release 위치 2 / 0 / 0 / 0, 회전 시점 2 / 0 / 0 / 1, 일관성 1 / 0 / 20 / 0, time map 0 / 0 / 6 / 2.

표의 열: `coverage`, `game_eta2`, `smooth_sens`, `noise_ratio`, `cluster`, `representative`, `vif_initial`, `vif_final`, `in_low_vif_set`, `tier`, `tier_reason`.
기준값은 코드 상단(`RHO_DUP`, `VIF_MAX`, `TIER`, `MUST_KEEP`)에 고정돼 있다. **기준값은 경험적으로 정한 것이라 RQ 담당자가 바꿀 수 있다.** 단, 필수 목록과 기준은 label 을 보기 전에 정해야 한다.

## 5. 하지 않은 것과 다음 단계

- **feature 와 투구 위치(zone)의 관련성**: label 이 필요하다. 경기 split 이 정해지면 학습 경기 안에서만, 경기 효과를 뺀 뒤 feature 별로 본다 (RQ2 담당과 중복되지 않게 "사전 점검" 범위로).
- **시계열 feature 자체의 다중공선성**: 이번에는 요약 feature 만 봤다. 시계열 96개는 같은 관절에서 나온 것이 많아(예: `bc_*` 좌표와 각도) 모델에 넣을 때 같은 방식으로 묶어 볼 수 있다.
- registry(`feature_dictionary.csv`)의 `qc_result`·`decision` 열에는 아직 옮기지 않았다 (기존 결과 파일 수정이라 확인 후 진행).
