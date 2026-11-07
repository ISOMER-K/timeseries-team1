# Gerrit Cole 2D pose 전처리 + feature engineering 결과 (30fps 통일, v2, 경기 단위 affine 보정, 2026-11-07)

결과 폴더 `data/runs/gerrit_cole_v2_affine/` 의 설명이다 (이 문서 안의 경로는 그 폴더 기준). `bash preprocessing/run_all.sh` 로 **단계 1(영상 선별)부터 빈 폴더에서 한 번에** 만든 결과다. 중간 결과(정제 frame, 정규화 좌표, 정렬)를 지우지 않고 모두 남겼다.
처음 전처리 묶음(`GerritCole_preprocessed_30fps`)과 같은 단계를 거치되, 설계 문서와 비교해 정리한 보완점(A–E)을 반영했다.
연구 맥락: `docs/handoff_human_ko.md` 6절, 결정 기록: `docs/decisions/D01–D07`, 이름 대응: `docs/mapping_tables.md`.

## 처음 묶음과 달라진 점

| 항목 | 처음 묶음 (2026-10) | 이번 (v2) |
|---|---|---|
| 경기 구분 | 날짜 | `game_pk` (날짜와 1:1 확인, 227경기). 투구 ID `pitch_uid` 연결 |
| 구종 | v1 manifest | candidate_manifest 기준으로 4개 수정 (FF→SI 3, SI→FF 1) |
| 분석 대상 | 5,036 | 5,043 (slow_motion 규칙을 이벤트 기반으로 옮김) |
| 좌표 저장 | 0.001 torso 반올림 압축 | `pose.npz` 원래 정밀도(float32) + 공유용 `pose_compact.npz` |
| 카메라 보정 | 검증 후 "보정 없음" | **경기 단위 affine S 적용** (`A` = 보정 좌표, `A_uncal` 함께 저장). split-half 검증 기준은 여전히 미달 (D01) |
| 시간 정렬 | 가장 짧은 투구 1개 기준 DTW | DBA 평균 template (짧은 투구 정렬은 초기값으로만, D03) + 정렬법 비교 (D04) |
| 이벤트 이름 | `br` (릴리스) | BR* = 손목 속도 proxy 로 명시 (`br_definition`, feature 이름 `@br_proxy`) |
| feature | 없음 | 시계열 96개 + mask, 요약 295열, registry 391행, RQ3 입력 |
| label | 없음 | `data/labels/labels_context.csv` (13-zone·판정·볼카운트, feature 와 분리) |
| 검증 | 단계별 그림 | 계보 왕복 검증 11항목 통과, 직전 버전과 회귀 비교 |

## 폴더 구조

| 위치 | 단계 | 내용 |
|---|---|---|
| `s1_selection.csv`, `s1_log.txt` | 1 영상 선별 | 6,131개 영상 전부의 유지/제외, 제외 사유(`exclude_reasons`), 선별 지표, 분석 세트, `pitch_uid`, `game_id`(= game_pk) |
| `clean/<video_id>.npz` (5,389개) | 2 프레임 정제 | 영상별 정제 결과 (아래 표) |
| `s2_summary.csv`, `s2_log.txt` | 2 | 영상별 정제 통계 (재표집 방식, 남긴 비율, 저신뢰·이상치·보간 비율) |
| `s4_events.csv`, `s4_interval_ranges.csv`, `s4_log.txt` | 4 이벤트 | 이벤트 onset·PKH·FS·BR* 행 번호·원본 프레임·시각, 구간 시간, 시즌별 타당 범위, 사용 여부 플래그 |
| `pose.npz`, `s3_summary.csv`, `s3_log.txt` | 3 정규화 | **정규화 좌표 전체** (5,043 투구, 원래 정밀도). 보정 좌표 `A` + 보정 전 `A_uncal`. 원점·scale·출처·보정 적용 여부 |
| `s3_game_calibration.csv` | 3 | 경기(분석 세트 × game_pk)별 affine: 적용 여부, 투구 수, 특이값, 비등방성, determinant, 3×2 행렬 (226행, 적용 204) |
| `s3_validation.csv`, `s3_method_score.json` | 3 | 보정 방식 4가지(S/SH/M/MH) split-half 검증표와 점수 (D01). 모두 기준 미달 |
| `pose_compact.npz` | 3 | 위 좌표(`A`)의 공유용 압축본 (28.9MB, 오차 ≤ 0.0005 torso, `affine`·`affine_applied` 포함, `A_uncal` 은 역변환으로 복원). `export_compact.load_pose_compact` |
| `s5_ref_align/` | 5 기준 정렬 | 가장 짧은 투구 기준 DTW (DBA 초기값·member 선정용) |
| `quality/` | 6 품질 | 준비 자세 흔들림(측정 잡음 추정), phase 별 confidence |
| `alignment_dba/` | 7 DBA 정렬 | template(`templates.npz`), 투구별 경로(`dba_path.npz`), 정렬 요약·경로 품질(`dba_summary.csv`), 비교, 그림 |
| `features/` | 8 feature | 아래 표 |
| `features/rq3_inputs/all_data/` | RQ3 입력 | cutoff(FS, BR*) 별 S/U/T/Q + prefix DTW. 사전 `rq3_inputs_dictionary.csv` |
| `lineage_check/` | 검증 | 계보 왕복 검증 (32 투구, 16 경기, 11 항목 모두 통과) |
| `alignment_compare/` | 검증 | 정렬법 비교 (DBA / 이벤트 구간 선형 / 전체 선형) |

## `clean/<video_id>.npz` (단계 2, 영상별)

| 키 | 모양 | 뜻 |
|---|---|---|
| `xy` | (T,12,2) | 정제 좌표, **픽셀**, y 아래쪽 + (저신뢰 제거·튀는 점 제거·짧은 공백 보간·Savitzky–Golay 평활화 후) |
| `xy_unsmoothed` | (T,12,2) | 평활화 직전 좌표 (평활화 민감도 비교용) |
| `xy_raw` | (T,12,2) | 30fps 재표집만 한 원본 좌표 |
| `sc` | (T,12) | keypoint confidence |
| `valid`, `interpolated` | (T,12) | 좌표 있음 / 보간값 |
| `removed_reason` | (T,12) | 0 정상, 1 추적 끊김, 2 저신뢰(<0.3), 3 튀는 점, 4 원본 결측 (`reason_codes`) |
| `frame_keep` | (T,) | 투구 구간으로 선택한 연속 프레임 |
| `timestamps_sec`, `frame_indices` | (T,) | 원본 영상 시각(초), 원본 프레임 번호 (60fps 원본은 2프레임마다 1개) |
| `fps`, `fps_native`, `resample_method`, `torso_px`, `throws`, `joint_names` | | |

## `pose.npz` (단계 3) — `ts_common.load_pose("pose.npz")`

| 키 | 모양 | 뜻 |
|---|---|---|
| `A` | (T,12,2) | 정규화 좌표. 원점 = PKH 프레임 골반 중심, 단위 = 준비 자세 몸통 길이 L, **y 위쪽 +**, 그 다음 **경기 단위 affine** (`A = [A_uncal, 1] @ affine`) |
| `A_uncal` | (T,12,2) | 보정 전 좌표 (affine 적용 직전). 민감도 비교용 |
| `valid`, `interpolated`, `removed_reason`, `frame_keep`, `timestamps_sec`, `frame_indices` | | clean 과 같음 |
| `kp_conf` | (T,12) | confidence (float16) |
| `fps`, `origin_px`, `L_px`, `mirrored` | 투구별 | 픽셀 복원: `x_px = A_uncal_x·L_px + origin_px[0]`, `y_px = origin_px[1] − A_uncal_y·L_px` (`ts_common.normalize_px` 가 반대 방향) |
| `affine` (3,2), `affine_applied` | 투구별 | 그 투구가 속한 경기의 변환. 보정 안 된 경기(22개, 452 투구)는 단위행렬 + `False` |
| `affine_method`, `coord_stream` | | `S`, `A` |

관절 순서 (role 이름, 우투수): `glove_shoulder(왼어깨), throw_shoulder(오른어깨), glove_elbow, throw_elbow, glove_wrist, throw_wrist, lead_hip(왼), back_hip(오른), lead_knee, back_knee, lead_ankle, back_ankle` — 처음 묶음의 순서와 같다.

## `features/` (단계 8)

| 파일 | 내용 |
|---|---|
| `features_ts.npz` | 시계열 feature 96개, **원래 시간축** (투구별 이어 붙임) + `valid_mask`, `interp_mask`, `timestamps_sec`, `frame_indices`, `phase`, `rel_br`, `kp_conf`. `ts_common.load_features_ts` |
| `features_ts_nosmooth.npz` | 같은 feature 를 평활화 전 좌표로 계산 (같은 경기 affine 적용, 민감도 비교용) |
| `features_aligned_dba.npz` | DBA 정렬축(77 지점) feature + **`time_at_template`** (각 정렬 지점에 실제 도달한 시각 = time map). `ts_common.load_aligned` |
| `features_release_window.npz` | BR* 직전 1.2초(37 frame) (N, 37, 96) |
| `features_scalar.csv` | **투구당 1행 295열**: meta, 이벤트 구간 시간 `d_*_ms`, 이벤트 시점 값 `@pkh/@fs/@br_proxy`, 이벤트 사이 변화량, phase 요약(평균·최소·최대·SD·범위), 속도 peak·시각, 회전 timing proxy, template 대비 RMSE, time map 요약 `tmap_*`·`warp_dev_*`, 품질 |
| `feature_dictionary.csv` | registry 391행 × 27열: 정의, 관절, 단위, 근거, 좌표계, `available_at`, `alignment_scope`, `fit_scope`, mask 규칙, Osawa ID, 결과 열(비워 둠) |

## 읽기

```python
import sys; sys.path.insert(0, "<프로젝트 폴더>/preprocessing")   # 코드 폴더를 import 경로에
import numpy as np, pandas as pd
import ts_common as tc
pose = tc.load_pose("pose.npz")                                   # {video_id: {"A", "kp_conf", "timestamps_sec", ...}}
ev = pd.read_csv("s4_events.csv").set_index("video_id")
X, names, extra = tc.load_features_ts("features/features_ts.npz")
al, names = tc.load_aligned("features/features_aligned_dba.npz")  # {pitcher_id: (video_ids, (n, 77, 96))}
sc = pd.read_csv("features/features_scalar.csv")
c = np.load("clean/play-00002aeb-449a-41ec-a36d-e7d7e4c0498f.npz")   # 정제 단계 결과 (픽셀)
```

## 알아둘 점

- **모든 값은 30fps** (60fps 원본은 2프레임마다 1개) → 이벤트 시각 정밀도 ±33 ms. FS→BR* 같은 짧은 구간은 해상도에 민감 (D07).
- **카메라 보정 = 경기 단위 affine S.** 하지만 split-half 검증에서 보정에 안 쓴 시점의 경기 간 차이가 +45% 커졌다 (D01). "camera 차이를 제거했다"고 쓰지 말고,
  경기 간 결론은 `A_uncal` 로도 확인하며, 경기 안 비교·경기 단위 요약을 함께 쓴다. `affine_applied = False` 인 452 투구는 보정 전 좌표다.
- 좌표 feature 의 `fit_scope = per_game affine S (transductive)`: 평가 경기 투구도 변환 추정에 쓰였다 (RQ3 주의, D06).
- BR* 는 손목 속도 proxy. 이벤트는 전체 영상을 보고 찾았으므로 RQ3 는 회고적 pre-release 설정.
- `fit_scope = all_data` (template 대비 RMSE, time map, RQ3 `P_*`) 은 평가 경기가 template 에 섞여 있다. split 이 정해지면 `rq3_inputs.py --template-ids`.
- label(`data/labels/labels_context.csv`)은 `video_id` 로 붙이고, zone·판정에서 나온 값을 feature 로 쓰지 않는다.
- 다시 만들기: `bash preprocessing/run_all.sh` (약 5분, 이 폴더를 덮어씀).
