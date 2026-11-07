# D04. 정렬 방법 비교: DBA vs 이벤트 구간 선형 vs 전체 선형

| 항목 | 내용 |
|---|---|
| decision_id | D04 |
| 상태 | 비교 완료 — DBA 를 주 정렬로 유지, 두 대안은 민감도 분석용 (결과 파일 제공) |
| 결정자·날짜 | 준호, 2026-11-06 / 2026-11-07 affine 보정 좌표로 다시 비교 (수치 갱신) |
| 영향 | RQ1 정렬축 분산 해석, RQ2 동작 거리. 결과: `data/runs/gerrit_cole_v2_affine/alignment_compare/` (`compare_alignment.py`) |

## 질문

설계 문서: 기준·정렬 방법을 **event alignment, 선형 시간 정규화와도 비교**하고, RQ1 의 주요 분산 패턴이 특정 정렬법에서만 나타나면 해석을 보류하라.

## 후보 (같은 template 축: 길이 77, 이벤트 onset 0 · PKH 11 · FS 35 · BR* 40)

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

## 결과 (affine 보정 좌표, 2026-11-07)

**① 이벤트 대응 (template frame 오차)**

| 방법 | PKH ±2 이내 | FS ±2 이내 | BR* ±2 이내 |
|---|---|---|---|
| dba | 99.5% | 94.3% | 99.1% |
| piecewise | 100% (꼭짓점) | 100% | 100% |
| linear | **79.2%** (중앙값 2, p90 3 frame) | 90.8% | 100% |

전체 선형은 PKH 를 제대로 맞추지 못한다 (onset→PKH 와 PKH→BR* 비율이 투구마다 다름).

**② release 이전 phase 분산 순위:** 8개 중 **6개 feature 에서 세 방법 모두 같은 순위.**
- 같음: throw_elbow_angle, throw_shoulder_angle, proj_trunk_tilt_deg, bc_throw_wrist_y, spd_throw_wrist (arm_action > stride > windup),
  shoulder_dx (arm_action > windup > stride)
- 다름: lead_knee_angle (piecewise 만 windup > stride > arm_action), bc_throw_wrist_x (dba 만 arm_action > windup > stride; windup 0.076 vs stride 0.075 로 거의 같음)

**③ SD 곡선 상관 (release 이전, DBA 대비, piecewise / linear):**
throw_shoulder_angle 0.92/0.93, spd_throw_wrist 0.88/0.95, throw_elbow_angle 0.77/0.79 처럼 팔 feature 는 높고,
lead_knee_angle 0.43/0.63, proj_trunk_tilt 0.67/0.54, shoulder_dx 0.62/0.81, bc_throw_wrist_x 0.65/0.79 는 낮다.

**④ SD 크기:** 대부분 DBA 가 가장 작다 (piecewise/dba 비 대체로 0.9~1.6). 예: throw_elbow_angle stride 12.6° (dba) vs 17.7° (piecewise).
이벤트 사이에서 DBA 가 자세를 더 맞추기 때문이며, 그만큼 **DBA 정렬축 분산은 "보수적으로 작은" 추정**이다.

참고: 보정 전 좌표(2026-11-06 비교)에서도 8개 중 6개가 같은 순위였지만, 다른 2개는 bc_throw_wrist_y·spd_throw_wrist 였다.
**어떤 feature 의 phase 순위가 정렬법에 민감한지는 좌표 보정 여부에 따라서도 바뀐다** → phase 순위 결론은 보정 전 좌표로도 확인한다.

## 결정과 해석 지침

- **주 정렬 = DBA 유지.** 이벤트 대응이 piecewise 에 가깝고(꼭짓점 없이), 이벤트 사이도 자세 기준으로 맞춘다.
- **RQ1 보고 원칙:** phase 순위처럼 세 방법에서 같은 결론은 정렬법에 강건하다고 쓸 수 있다.
  lead_knee_angle·bc_throw_wrist_x 의 phase 순위, lead knee·trunk 의 시점별 분산 곡선 모양은 정렬법에 민감하므로 해석을 보류하거나 함께 제시한다.
- 분산 크기 자체는 정렬법에 따라 최대 1.5~2배 다르다 → 크기 비교는 같은 정렬법 안에서만 한다.
- 대안 정렬 결과는 `compare_alignment.py` 로 재현한다 (piecewise·linear 정렬 배열 자체는 저장하지 않고 필요할 때 계산).

## 남은 불확실성

- 1,486개는 FS 가 타당한 투구로 제한했다 (piecewise 에 FS 가 필요). FS 가 불안정한 투구에서는 비교하지 않았다.
- game 단위 가중(RQ1 주 결과 방식)은 적용하지 않은 투구 단위 SD 다. RQ1 담당이 game 동일 비중으로 다시 볼 때 같은 비교를 반복하면 된다.
