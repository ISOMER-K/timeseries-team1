# 이름·파일 대응표

설계 문서(`project_design*.md`, `AI_HANDOFF_project_design.md`)와 팀 repo 의 예전 코드는 해부학적 좌우 이름(`RS`, `LK` …)과
다른 파일 이름을 쓴다. 이 프로젝트 코드는 **역할(role) 이름**을 쓴다. 이 문서로 서로 바꿔 읽는다.

> **분석 범위: 우투수(Gerrit Cole)만.** 아래 대응은 모두 우투수 기준이다. (코드에는 좌투수 x 반전 기능이 남아 있지만 이번 분석 범위 밖이고 문서화하지 않는다.)

## 1. 관절 이름 (우투수)

| 설계 문서 약어 | COCO-17 이름 | 우리 role 이름 | 뜻 |
|---|---|---|---|
| `RS` | right_shoulder | `throw_shoulder` | 던지는 팔 어깨 |
| `RE` | right_elbow | `throw_elbow` | 던지는 팔 팔꿈치 |
| `RW` | right_wrist | `throw_wrist` | 던지는 팔 손목 |
| `LS` | left_shoulder | `glove_shoulder` | 글러브 팔 어깨 |
| `LE` | left_elbow | `glove_elbow` | |
| `LW` | left_wrist | `glove_wrist` | |
| `RH` | right_hip | `back_hip` | 뒷다리(축발) 쪽 hip |
| `RK` | right_knee | `back_knee` | |
| `RA` | right_ankle | `back_ankle` | |
| `LH` | left_hip | `lead_hip` | 앞다리(내딛는 발) 쪽 hip |
| `LK` | left_knee | `lead_knee` | |
| `LA` | left_ankle | `lead_ankle` | |

배열 안 관절 순서 = `skeletons.ROLE_JOINTS` (`pose.npz` 의 `joint_names`).

## 2. Osawa et al. 2025 Table 1 ↔ 우리 feature

- **원정의 variant** (`osawa_*`): 매 frame `d(throw_shoulder, back_hip)` (= 원 논문 `rt_trunk_dist`) 로 나눈 값. 문헌 재현·비교용.
- **고정 scale 버전** (우리 이름): 준비 자세 torso 길이로 한 번 나눈 좌표에서 계산. 주 분석 기본 (D02).
- 각도(O07–O14)와 ratio(O15)는 scale 과 무관하므로 원정의와 값이 같다 → variant 를 따로 두지 않는다.

| ID | Osawa 이름 | 원정의 variant | 고정 scale 버전 |
|---|---|---|---|
| O01 | norm_rt_forearm_dist | `osawa_norm_rt_forearm_dist` | `throw_forearm_len` |
| O02 | norm_rt_uparm_dist | `osawa_norm_rt_uparm_dist` | `throw_upperarm_len` |
| O03 | norm_rt_hip_dist | `osawa_norm_rt_hip_dist` (**정의상 항상 1** → 구현 검증용, 모델 입력 제외) | `throw_trunk_side_len` |
| O04 | norm_rt_knee_dist | `osawa_norm_rt_knee_dist` | `back_thigh_len` |
| O05 | norm_lt_hip_dist | `osawa_norm_lt_hip_dist` | `glove_trunk_side_len` |
| O06 | norm_lt_knee_dist | `osawa_norm_lt_knee_dist` | `lead_thigh_len` |
| O07 | rt_elbow_angle | (같음) | `throw_elbow_angle` |
| O08 | rt_shoulder_angle | (같음) | `throw_shoulder_angle` |
| O09 | lt_elbow_angle | (같음) | `glove_elbow_angle` |
| O10 | lt_shoulder_angle | (같음) | `glove_shoulder_angle` |
| O11 | rt_hip_angle | (같음) | `back_hip_angle` |
| O12 | rt_knee_angle | (같음) | `back_knee_angle` |
| O13 | lt_hip_angle | (같음) | `lead_hip_angle` |
| O14 | lt_knee_angle | (같음) | `lead_knee_angle` |
| O15 | shoulder_hip_ratio | (같음) | `shoulder_hip_width_ratio` |
| O16 | norm_rt_elbow_size | `osawa_norm_rt_elbow_size` | `throw_elbow_area` |
| O17 | norm_rt_shoulder_size | `osawa_norm_rt_shoulder_size` | `throw_shoulder_area` |
| O18 | norm_rt_trunk_size | `osawa_norm_rt_trunk_size` | `back_trunk_area` |
| O19 | norm_lt_trunk_size | `osawa_norm_lt_trunk_size` | `lead_trunk_area` |
| O20 | norm_rt_hip_size | `osawa_norm_rt_hip_size` | `back_hip_area` |
| O21 | norm_rt_knee_size | `osawa_norm_rt_knee_size` | `back_knee_area` |
| O22 | norm_lt_hip_size | `osawa_norm_lt_hip_size` | `lead_hip_area` |
| O23 | norm_lt_knee_size | `osawa_norm_lt_knee_size` | `lead_knee_area` |

`feature_dictionary.csv` 의 `osawa_id` 열에도 같은 대응이 들어 있다.

## 3. AI handoff 후보 ID ↔ 우리 feature

| 후보 ID | 내용 | 우리 구현 |
|---|---|---|
| G01 keypoint_xy | 12관절 정규화 좌표 | `pose.npz` 의 `A` (PKH 골반 원점, game 단위 affine 보정. 보정 전은 `A_uncal`) + `bc_<joint>_x/y` (매 frame 골반 원점) + `pelvis_x/y` |
| G02 bone_vector | 뼈 벡터 | 길이(`*_len`)만 있음. 벡터 성분은 `A` 에서 바로 계산 가능 (미구현, 좌표와 중복) |
| G03 center_and_trunk | 어깨·골반 중심, 몸통 벡터 | `pelvis_x/y`, `proj_trunk_tilt_deg`, `trunk_len` |
| G04 throwing_wrist_relative | 손목의 어깨·골반 대비 위치 | `wrist_rel_shoulder_x/y`, `throw_wrist_shoulder_dist`, `bc_throw_wrist_x/y`, `throw_wrist_pelvis_dist` |
| G05 lead_foot_relative | 앞발 위치, stride proxy | `bc_lead_ankle_x/y`, `ankle_dist` |
| G06 projected_orientation | 화면상 방향각 | `proj_shoulder_line_deg`, `proj_hip_line_deg`, `proj_throw_arm_deg` (frame 마다 고정 창으로 접음, 중심 250/275/0°), `proj_trunk_tilt_deg` |
| G07 bilateral_asymmetry | 좌우 차이 | 미구현 (나중 후보) |
| G08 signed_area | 부호 있는 면적 | 미구현 (나중 후보). 지금 area 는 절댓값 |
| T01 event_pose | 이벤트 시점 값 | `<feature>@pkh`, `@fs`, `@br_proxy` |
| T02 event_delta | 이벤트 사이 변화량 | `delta_pkh_to_fs_<feature>`, `delta_fs_to_br_proxy_<feature>` |
| T03 phase_summary | 구간 요약 | `<feature>_<phase>_mean/min/max/sd/range`, `throw_wrist_path_len_<phase>` |
| T04 event_duration | 실제 duration | `d_*_ms` (30fps 격자). 60fps 원본 해상도 `d_*_ms_native` 는 보조 설정으로만 (주 결과에는 없음) |
| T05 phase_time_ratio | 구간 시간 비율 | 미구현 (나중 후보, `d_*_ms` 로 바로 계산 가능) |
| T06 time_map | 정렬 지점별 실제 시각 | `features_aligned_dba.npz` 의 `time_at_template`, 요약 `tmap_<phase>_ms`, `tmap_prerelease_ms` |
| T07 warp_profile | 국소 빠름·느림 | `warp_dev_<phase>` (+ QC 용 `warp_ratio_<phase>`) |
| T08 joint_coordination | 관절 간 협응 | RQ1 담당자에게 넘김 (가설을 먼저 정해야 함). 관련 timing: `tcross_*`, `proj_sep_lag_ms`, `tpeak_*` |
| Q01 quality_covariates | 품질 공변량 | `conf_mean_*`, `interp_frac_*`, `stance_jitter_mean`, `bonelen_cv_*` |
| Q02 dtw_diagnostics | 정렬 진단 | `dba_summary.csv` 의 `dtw_cost`, `*_ref_err`, `path_zero_steps`, `path_max_step`, `path_maxstep_jumps`, `start/end_at_edge` |

## 4. 이번 버전(v2)에서 바뀐 feature 이름

| 예전 이름 (v1, 삭제된 `data/runs/gerrit_cole`) | 새 이름 (v2, `data/runs/gerrit_cole_v2_affine`) | 이유 |
|---|---|---|
| `trunk_tilt_deg` | `proj_trunk_tilt_deg` | 3D trunk tilt 가 아닌 2D 투영 proxy |
| `angvel_trunk_tilt` | `angvel_proj_trunk_tilt` | 위와 같음 |
| `<feature>@br` | `<feature>@br_proxy` | BR* 는 실제 ball release 가 아닌 손목 속도 proxy |
| `release_throw_wrist_x/y` | `wrist_at_brproxy_x/y` | release point 측정값이 아님 |
| `sep_lag_ms` | `proj_sep_lag_ms` | 3D hip–shoulder separation 이 아님 |
| (원래 시계열 순서) | `lead_shank_len`, `back_shank_len` 이 DISTS 에 추가되어 열 순서가 바뀜 | 이름으로 접근할 것 (`feature_names`) |

`s4_events.csv` 의 `br_idx`, `t_br`, `d_fs_br_ms` 등은 호환을 위해 이름을 유지하고, `br_definition = throw_wrist_speed_peak_proxy` 열로 proxy 임을 표시한다.

## 5. 팀 repo 예전 코드 ↔ 이 프로젝트 파일

| 팀 repo (`preprocess/`, AI handoff 가 설명하는 코드) | 이 프로젝트 | 비고 |
|---|---|---|
| `input_data.py`, manifest | `io_adapters.py`, `prepare_inputs.py`, `data/raw/manifest_ids.csv` | |
| `selection.py` | `s1_select.py` | |
| `s2_clean.py` | `s2_clean.py` | |
| `s3_events.py` | `s4_events.py` | 이벤트를 정규화보다 먼저 실행 (원점·L 이 이벤트에 의존) |
| `s4_normalize.py` (S/M/SH/MH affine) | `s3_normalize.py` (game 단위 affine S 적용 + split-half 검증, D01) | 예전 코드는 검증 후 `none` 을 골랐다. 이 프로젝트는 팀 계획대로 S 를 적용 |
| `s5_dtw.py` (가장 짧은 클립 reference) | `s5_ref_align.py` (초기값) + `s7_dba_align.py` (DBA template, 주 정렬) | D03 |
| — | `s6_quality.py` | noise floor, phase 별 confidence |
| — | `s8_features.py`, `rq3_inputs.py` | feature bank, RQ3 입력 |
| `pose_io.py`, `pose_30fps.npz` | `ts_common.load_pose`, `pose.npz` | `pose_compact.npz` 는 `export_compact.py` |
| `s5_dtw_path.npz` | `alignment_dba/dba_path.npz` | path[k] = pose 배열 행 번호 (frame_keep 밖 포함 전체 배열 기준) |
| `s4_method_choice.json` | `s3_method_score.json`, `s3_validation.csv`, `s3_game_calibration.csv`, `docs/decisions/D01_affine_game_level.md` | |
| `analysis/plot_single_pitch_angles.py` 등 | `features/features_check.png`, `alignment_compare/` | |

AI handoff §5 의 절차(`tau[k] = timestamps_sec[path[k]]`)는 우리 파일에서 이렇게 읽는다:
`pose.npz` 의 `timestamps_sec` + `dba_path.npz` 의 `path` → 이미 계산해 둔 값이 `features_aligned_dba.npz` 의 `time_at_template`.
