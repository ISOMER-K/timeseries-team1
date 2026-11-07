# D03. 시간 정렬 기준: 가장 짧은 투구 하나가 아닌 DBA 평균 template

| 항목 | 내용 |
|---|---|
| decision_id | D03 |
| 상태 | 결정 (정렬법 비교는 D04) |
| 결정자·날짜 | 준호, 2026-11-05 구현 / 2026-11-06 기록 / 2026-11-07 affine 보정 좌표로 다시 만듦 (수치 갱신) |
| 영향 | RQ1 정렬축 분석, RQ2 동작 거리, `features_aligned_dba.npz`, `cons_rmse_*`, `tmap_*`, `warp_*` |

## 질문

투구마다 진행 속도가 달라 같은 동작을 같은 지점에 맞춰야 한다. 설계 문서는 **"기준 투구를 짧다는 이유만으로 고르지 말라"**고 한다.
무엇에 맞출 것인가?

## 후보

| 후보 | 내용 |
|---|---|
| 짧은 클립 reference (예전 `s5_dtw.py`, 지금 `s5_ref_align.py`) | 4개 이벤트가 모두 타당한 클립 중 `frame_keep` 이 가장 짧은 클립 하나에 비대칭 subsequence DTW |
| **DBA template** (`s7_dba_align.py`) | member 투구들을 DTW 로 맞춰 평균한 "대표 동작"을 반복 갱신 (Petitjean et al. 2011, Kim et al. 2025) |
| event-piecewise / 선형 정규화 | D04 에서 비교 |

## DBA 구현 선택과 이유

- **member:** `main_FF_2022_23` (FF, 2022–23, ≈60fps 원본) 중 단계 5 정렬 성공(`ref_dtw_ok`) 투구 1,592개 (affine 보정 좌표 기준. 보정 전 좌표에서는 1,589개).
- **초기값:** 단계 5 경로(짧은 클립 기준)로 정렬한 member 좌표의 frame 별 평균.
- **평균 방식: 대칭 DTW 대응 평균** (끝점 고정, band 0.25). 비대칭 경로(template frame 마다 대상 frame 1개)로 평균하면 빠른 구간에서
  template 이 점점 느려지는 drift 가 생겼다 (arm_action warp ratio 0.57, 0-step 44%) → 대칭으로 바꿈 (warp ratio 0.85).
- **early stopping:** 반복할수록 peak 가 깎여 member 평균 정렬 비용이 다시 오른다 → 비용이 가장 낮았던 template 을 쓴다.

| 반복 | 입력 template | member 평균 정렬 비용 |
|---|---|---|
| 1 | 반복 0 (초기값) | 0.02108 |
| 2 | 반복 1 | 0.02077 |
| 3 | **반복 2** | **0.02065 (최소 → 선택)** |
| 4 | 반복 3 | 0.02066 |
| 5 | 반복 4 | 0.02075 → patience 2 로 종료 |

비용이 보정 전 좌표(최소 0.01257)보다 크다. affine 이 game 마다 좌표를 다르게 바꿔 투구 간 자세 차이(특히 PKH 이후)가 커졌기 때문이다 (D01 의 between 증가와 같은 현상).

- **template 이벤트 위치:** member 이벤트가 대응된 template frame 의 중앙값 → onset 0, PKH 11, FS 35, BR* 40 (길이 77). onset 이 template 첫 frame 이라 template 에는 pre_onset phase 가 없다.
- **최종 정렬:** 모든 클립(5,043)을 template 에 비대칭 subsequence DTW (시작·끝 자유, 전진 0~3, 0-step 연속 금지).
  `dtw_ok` = PKH·BR* 대응 오차 ≤ 0.17 s(5 frame) & 비용 ≤ 투수별 99 분위 → 4,926개 (main_FF 1,610 / 1,622).

## 결과: 짧은 클립 reference 대비

| 이벤트 | 방식 | 대응 오차 중앙값 (frame) | ±2 frame 이내 | 허용 오차(5) 이내 |
|---|---|---|---|---|
| PKH | 짧은 클립 | 1 | 91.3% | 98.0% |
| PKH | DBA | 0 | 95.3% | 98.4% |
| FS | 짧은 클립 | 1 | 88.3% | 98.9% |
| FS | DBA | 1 | 82.0% | 99.3% |
| BR* | 짧은 클립 | 0 | 95.7% | 98.7% |
| BR* | DBA | 0 | 97.1% | 99.1% |

## 채택과 이유

**DBA template.** 특정 투구 하나의 특이한 동작에 모두를 맞추지 않고, 이벤트 대응도 전반적으로 좋아졌다 (허용 오차 이내 비율 모두 상승).
FS 는 ±2 frame 비율만 조금 낮아졌다 (FS 자체가 가장 불안정한 이벤트 — 60fps 재검출에서도 p90 |Δ| 100 ms, D07).

## 한계 (반드시 함께 보고)

1. **template 길이(77 frame)는 짧은 클립에서 물려받았다.** 모양은 평균이지만 시간 칸 수는 짧은 클립 기준이다.
   → 설계 문서 요구는 "모양은 충족, 길이는 부분 충족". 길이 후보(중앙값 길이 등) 민감도는 확인하지 않았다.
2. **경로 artifact:** 비대칭 subsequence DTW 는 0-step(같은 대상 frame 반복)을 쓴다. 투구당 0-step 중앙값 26개 / 76 step (main_FF 27).
   그래서 frame 수 비율인 `warp_ratio_*` 는 1보다 작게 나오고 (windup 중앙값 0.82, arm_action 0.83, follow_through 0.57) 템포를 그대로 뜻하지 않는다
   → 템포는 원래 timestamp 기반 `d_*_ms` 를 주로, time map(`tmap_*_ms`, `warp_dev_*`)을 보조로 쓰고, `warp_ratio_*` 는 QC 로만 쓴다.
3. **fit_scope = all_data:** template member 에 평가 game 이 섞여 있다. RQ1 기술통계에는 괜찮지만 RQ3 독립 평가에는
   학습 game 만으로 다시 만든 template 이 필요하다 → `stage7.member_ids_file` 또는 `s7_dba_align.make_template()`, `rq3_inputs.py --template-ids`.
4. **전체 클립 사용:** 경로가 release 이후 frame 도 본다. 앞부분만 잘라 pre-release 입력으로 쓰지 않는다 (`rq3_inputs.py` 의 prefix DTW 사용).
5. 여러 초기값에 대한 민감도는 확인하지 않았다.

## 경로 품질 지표 (`dba_summary.csv` 에 추가, B3)

`path_zero_steps` (0-step 수), `path_max_step`, `path_maxstep_jumps` (3 frame 전진 수), `start_at_edge`, `end_at_edge`,
`*_ref_err` (이벤트 대응 오차), `dtw_cost`.
