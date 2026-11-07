# D07. 템포 정보와 시간 해상도, smoothing 민감도 variant

| 항목 | 내용 |
|---|---|
| decision_id | D07 |
| 상태 | 결정 (C3, C4, E1–E4). **2026-11-06 저녁 수정: 30fps 통일 원칙에 따라 `d_*_ms_native` 는 주 결과에서 뺌 (보조 설정으로만)** |
| 결정자·날짜 | 준호, 2026-11-06 (2026-11-07 affine 보정 좌표 기준으로 수치 갱신) |
| 영향 | RQ1 timing 분석, RQ3 temporal 입력. `d_*_ms`, `d_*_ms_native`, `tmap_*`, `warp_dev_*`, `warp_ratio_*`, `features_ts_nosmooth.npz` |

## 1. DTW 로 사라지는 템포를 어떻게 남기나

DTW 정렬축의 같은 칸에서는 자세만 비교된다. 템포는 따로 기록한다.

| 정보 | 열 / 파일 | 계산 | 역할 |
|---|---|---|---|
| 이벤트 구간 실제 길이 | `d_onset_pkh_ms`, `d_pkh_fs_ms`, `d_fs_br_ms`, `d_pkh_br_ms`, `d_onset_br_ms` | 정렬 전 timestamp 로 이벤트 사이 시간 | **주 템포 정보** (DTW 와 무관) |
| time map | `features_aligned_dba.npz` 의 `time_at_template` | 정렬 지점 k 마다 `timestamps_sec[path[k]]` (원래 클립 시계, 초) | 정렬 지점에 "실제로 언제" 도달했는지 |
| 구간별 대응 시간 | `tmap_<phase>_ms`, `tmap_prerelease_ms` | template phase 경계에 대응된 원래 시각의 차이 | 보조 템포 정보 |
| warp profile | `warp_dev_<phase>` | template 시작→BR* 의 time map 을 0~1 로 정규화 − 선형 진행, phase 평균 | 같은 총 길이 안에서 어느 구간이 빠르고 느렸는지 |
| frame 수 비율 | `warp_ratio_<phase>` | 대응된 원래 frame 수 / template frame 수 | **QC 용** (DTW 0-step artifact 포함, D03) |

time map 과 이벤트 duration 의 일치 정도 (main_FF, affine 보정 좌표의 DBA 경로):
- `tmap_prerelease_ms` vs `d_onset_br_ms`: 상관 **0.948** → 전체 템포는 잘 보존 (보정 전 좌표 0.956)
- `tmap_stride_ms` vs `d_pkh_fs_ms`: 0.771 (보정 전 0.659)
- `tmap_arm_action_ms` vs `d_fs_br_ms`: **−0.01** (보정 전 −0.04) → template arm_action 은 5 frame(≈167 ms) 뿐이라 DTW 가 거의 1:1 로 지나간다. 짧은 구간의 템포는 time map 으로 읽지 말 것

## 2. 시간 해상도: native 60fps 이벤트 (C3)

주 run 은 30fps 격자(33 ms)에서 이벤트를 잡는다. 원래 ≈60fps 인 클립은 보조 run(`config_gerrit_cole_native60.yaml`, 단계 1·2·4 만)에서
native fps 그대로 정제해 이벤트를 다시 잡고, 그 duration 을 `d_*_ms_native` 로 붙였다 (3,834 / 5,043 투구, 30fps 원본은 NaN).

main_FF (≈1,520~1,620개) 의 30fps vs 60fps:

| 구간 | 중앙값 차이 | 중앙값 \|차이\| | p90 \|차이\| | 상관 | 투구 간 SD 30fps → 60fps |
|---|---|---|---|---|---|
| onset→PKH | −0.1 ms | 16.7 | 33.4 | 0.975 | 74.5 → 72.8 |
| PKH→FS | −16.6 | 16.7 | 66.8 | 0.84 | 78.6 → 75.8 |
| FS→BR* | +16.6 | 16.7 | 66.8 | **0.38** | 46.3 → 36.1 |
| PKH→BR* | 0.0 | 16.7 | 33.3 | 0.937 | 64.0 → 62.4 |

- 차이는 대부분 반 frame(16.7 ms) 수준이다 = 해상도 효과.
- **FS→BR* (≈140 ms) 는 해상도에 매우 민감하다** (상관 0.38). 60fps 에서 투구 간 SD 가 22% 작다 → 30fps 값의 상당 부분이 양자화·FS 검출 잡음.
  FS 는 60fps 에서 평균 반 frame 일찍 잡힌다.
- **결정 (수정):** 팀이 정한 30fps 통일 원칙을 지키기 위해 주 결과(`features_scalar.csv`)에는 `d_*_ms_native` 를 넣지 않는다 (`stage8.native_events_run: null`).
  위 비교는 30fps timing 의 해상도 한계를 보여 주는 근거로 기록해 두고, 필요하면 `config_gerrit_cole_native60.yaml` 로 보조 run 을 돌려 붙일 수 있다.
  FS 가 들어간 짧은 구간(FS→BR*)은 탐색 결과로만 쓴다.

## 3. smoothing 민감도 variant (C4)

`features_ts_nosmooth.npz`: s2 의 Savitzky–Golay 평활화만 빼고(저신뢰 제거·spike 제거·짧은 공백 보간은 동일) 같은 정규화·같은 feature 를 계산했다.
main_FF 에서 평활 vs 비평활 차이 (affine 보정 좌표, 두 버전 모두 같은 game 변환 적용):

| feature | 중앙값 \|차이\| | p95 \|차이\| | 값의 SD |
|---|---|---|---|
| lead_knee_angle | 0.28° | 2.0° | 29.7° |
| bc_throw_wrist_y | 0.006 | 0.067 | 0.39 |
| throw_elbow_angle | 0.80° | 13.8° | 43.1° |
| spd_throw_wrist | 0.09 | 1.43 | 3.27 |
| angvel_throw_elbow | 15.7°/s | **284°/s** | 375°/s |

- 위치·각도는 평활의 영향이 작다. **미분 feature(속도·각속도), 특히 팔꿈치 각속도는 크게 달라진다** → 탐색적으로만 쓰고, 결론이 평활 여부에 따라 바뀌는지 확인할 것.
- 설계 문서대로 가속도·jerk 는 만들지 않았다.
- SG 평활은 중심 창(팔 5 frame)이라 cutoff 직전 ≈2 frame 의 값에 cutoff 이후 frame 이 섞인다 (RQ3 주의, D06).
