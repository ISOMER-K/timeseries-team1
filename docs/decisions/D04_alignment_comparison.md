# D04. 정렬 방법 비교: DBA vs 이벤트 구간 선형 vs 전체 선형

| 항목 | 내용 |
|---|---|
| decision_id | D04 |
| 상태 | 비교 완료 — DBA 를 주 정렬로 유지, 두 대안은 민감도 분석용 (결과 파일 제공) |
| 결정자·날짜 | 전처리 담당, 2026-11-06 |
| 영향 | RQ1 정렬축 분산 해석, RQ2 동작 거리. 결과: `data/runs/gerrit_cole_v2/alignment_compare/` (`compare_alignment.py`) |

## 질문

설계 문서: 기준·정렬 방법을 **event alignment, 선형 시간 정규화와도 비교**하고, RQ1 의 주요 분산 패턴이 특정 정렬법에서만 나타나면 해석을 보류하라.

## 후보 (같은 template 축: 길이 77, 이벤트 onset 1 · PKH 11 · FS 35 · BR* 40)

| 방법 | 대응 방식 |
|---|---|
| dba | 단계 7 DBA path (D03) |
| piecewise | 투구의 onset·PKH·FS·BR* 를 template 의 같은 이벤트에 꼭짓점으로 맞추고 사이는 선형. 바깥은 1:1 |
| linear | onset ↔ onset, BR* ↔ BR* 두 점만 맞추고 사이 선형 (Dobos 식 시간 정규화). 바깥은 1:1 |

## 자료

main_FF_2022_23 중 `dtw_ok` 이면서 onset·FS 가 타당한 **1,486개** (세 방법 모두 같은 투구). feature 8개:
throw_elbow_angle, lead_knee_angle, throw_shoulder_angle, proj_trunk_tilt_deg, bc_throw_wrist_x/y, shoulder_dx, spd_throw_wrist.

## 판단 기준

SD 가 작은 정렬이 좋은 정렬은 아니다 (정렬은 겹치게 만드는 과정). 그래서 다음을 본다.
1. 이벤트가 template 의 같은 지점으로 대응되는가
2. release 이전 phase 의 분산 **순위**가 방법에 따라 바뀌는가
3. 시점별 SD 곡선의 모양이 비슷한가 (상관)

## 결과

**① 이벤트 대응 (template frame 오차)**

| 방법 | PKH ±2 이내 | FS ±2 이내 | BR* ±2 이내 |
|---|---|---|---|
| dba | 99.7% | 94.3% | 99.2% |
| piecewise | 100% (꼭짓점) | 100% | 100% |
| linear | **55.2%** (중앙값 2, p90 4 frame) | 90.6% | 100% |

전체 선형은 PKH 를 제대로 맞추지 못한다 (onset→PKH 와 PKH→BR* 비율이 투구마다 다름).

**② release 이전 phase 분산 순위:** 8개 중 **6개 feature 에서 세 방법 모두 같은 순위.**
- 같음: throw_elbow_angle, throw_shoulder_angle, proj_trunk_tilt_deg, bc_throw_wrist_x (arm_action > stride > windup),
  lead_knee_angle (stride > windup > arm_action), shoulder_dx (arm_action > windup > stride)
- 다름: bc_throw_wrist_y (linear 만 stride > arm_action), spd_throw_wrist (dba 만 windup > stride; 두 phase 값이 0.61~0.66 으로 거의 같음)

**③ SD 곡선 상관 (release 이전, DBA 대비):** piecewise 0.61~0.89, linear 0.51~0.88.
throw_elbow_angle 0.84/0.83, spd_throw_wrist 0.89/0.88 처럼 팔 feature 는 높고, lead_knee_angle 0.61/0.51, proj_trunk_tilt 0.66/0.55 는 낮다.

**④ SD 크기:** 대부분 DBA 가 가장 작다 (piecewise/dba 비 대체로 1.0~1.7). 예: throw_elbow_angle stride 8.7° (dba) vs 14.6° (piecewise).
이벤트 사이에서 DBA 가 자세를 더 맞추기 때문이며, 그만큼 **DBA 정렬축 분산은 "보수적으로 작은" 추정**이다.

## 결정과 해석 지침

- **주 정렬 = DBA 유지.** 이벤트 대응이 piecewise 에 가깝고(꼭짓점 없이), 이벤트 사이도 자세 기준으로 맞춘다.
- **RQ1 보고 원칙:** phase 순위처럼 세 방법에서 같은 결론은 정렬법에 강건하다고 쓸 수 있다.
  bc_throw_wrist_y·spd_throw_wrist 의 phase 순위, lead knee·trunk 의 시점별 분산 곡선 모양은 정렬법에 민감하므로 해석을 보류하거나 함께 제시한다.
- 분산 크기 자체는 정렬법에 따라 최대 1.5~2배 다르다 → 크기 비교는 같은 정렬법 안에서만 한다.
- 대안 정렬 결과는 `compare_alignment.py` 로 재현한다 (piecewise·linear 정렬 배열 자체는 저장하지 않고 필요할 때 계산).

## 남은 불확실성

- 1,486개는 FS 가 타당한 투구로 제한했다 (piecewise 에 FS 가 필요). FS 가 불안정한 투구에서는 비교하지 않았다.
- game 단위 가중(RQ1 주 결과 방식)은 적용하지 않은 투구 단위 SD 다. RQ1 담당이 game 동일 비중으로 다시 볼 때 같은 비교를 반복하면 된다.
