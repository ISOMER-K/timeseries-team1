# FMPT 에이전트 실행 지침

작성일: 2026-11-22 · 갱신일: 2026-11-24 · 소유 팀원: 김동후 · Agent: Codex · 작업 ID: KDH-Codex-FMPT-plan-20261122

이 문서는 **구현해야 할 작업 계약**이다. 아래의 `fmpt/`, `results/fmpt/`, protocol·CSV·NPZ·script 이름은 별도 표시가 없으면 **새로 만들 것을 제안하는 경로**다. 현재 코드에 존재하거나 실행된 것으로 해석하지 않는다. 연구 전체 흐름은 [연구 설명서](FMPT_research_guide_20261122.md), 검증된 기존 입력은 [자료·코드 확인 기록](FMPT_data_and_code_audit_20261122.md)을 읽는다.

## 0. 작업을 시작하는 agent의 규칙

1. 담당자가 지정한 task와 파일 변경 권한부터 확인한다. 이 문서를 읽는 것만으로 구현·commit·push 권한이 생기지 않는다. 사용자 지시 없이 다른 담당자의 파일·기존 FML 결과를 수정·삭제하거나 push하지 않는다.
2. `git status --short`, 현재 branch·HEAD를 확인하고 기존 변경을 보존한다. `cm`·`yjh`·`jihye`를 자동 merge하지 않는다. 필요한 함수의 버전을 고정해 별도 작업 범위에서 이식한다.
3. 각 작업은 실제 소유 팀원과 Agent를 함께 기록한다. 예: `염준호 / 실제 사용 도구명 / YJH-<agent>-FMPT-T02-날짜`. 수행자·검토자·수신 확인을 추정하지 않는다.
4. 입력의 존재, schema, 크기, SHA-256, 원본 경로와 source commit을 확인한다. 이전 agent의 “완료” 문장은 파일 검증을 대신하지 않는다.
5. 한 작업이 끝나면 산출물, 검증 명령·결과, 미실행·실패, 다음 첫 작업을 기록한다. Notion에는 한 작업의 상태를 갱신하고 긴 로그는 로컬 산출물로 남긴다. 자동 동기화·알림이 있다고 가정하지 않는다.
6. 한국어 Markdown·JSON·CSV는 UTF-8로 쓴다. 외부 문서는 MarkItDown을 우선 사용하고 원본은 보존한다. 이미 신뢰 가능한 plain text는 불필요하게 재변환하지 않는다.

## 1. 고정 방향과 아직 잠글 항목

**사용자가 확인한 방향:** 2026-11-24부터 FF–SL 우선 비교. 직구 계열과 변화구 계열부터 비교하려는 선택이며 pose 차이·성능은 검증 대상이다. SL 확보·전처리 현황을 먼저 audit하고 부족분을 추출한 뒤 pilot을 진행한다. 11/29 1차 결과와 로컬 문서 + Notion 요약은 유지한다. 이전 FF–SI 우선안은 대체됐다. 기존 결정: FS→BR 제외, FML null 검정 반복을 core로 삼지 않음.

SL과 ST는 원천 label·시즌별 정의를 확인하고 임의 합치지 않는다. SL metadata·영상·pose·QC 후 수량은 이번 변경 시점에 미확인이다. 기존 SI의 수량을 SL 수량으로 전용하지 않는다.

**실행 기본안:** 투수별 FF=0/SL=1, retrospective PKH→FS, C9 geometry, linear phase 32점, M0a/M0b/M1–M5/U, LR와 작은 tree ensemble, BA 주 지표, game split·paired uncertainty. 아래 수치·검수 기준은 이번 계획의 제안값이며 T00–T03에서 train/development 자료로 채택·수정 이유를 기록한 뒤 잠근다. Test 성능을 보고 조정하지 않는다.

| 결정 | 제안값 | 잠그는 시점 |
| --- | --- | --- |
| 주 pilot 투수 | FF/SL 확보·QC 후 minority 수와 mixed-game support가 가장 큰 적격 투수; 현재 미정 | T01·T02 완료 후, 예측 성능 열람 전 |
| FS 검수 | development의 무작위 60투구/투수 + 별도 위험 표본 최대20 | T02 표본 추출 전 |
| FS 허용 오차·수용 기준 | 수동 판독 가능 사례의 ±2개 30fps frame 이내 90% 이상, class별 차이 10%p 이하를 작업용 기준으로 제안 | T02 검수 전; GT 정확도 보장이 아님 |
| 주 cohort 최소 support | class별 QC 통과 200투구, mixed game 40개 이상을 pilot 운영 기준으로 제안 | T01 집계 직후, 모델 실행 전 |
| Test 보고 조건 | 두 class 각각 30투구 이상, mixed test game 8개 이상을 권장 | T03 잠금 전; 미달 시 탐색 결과로 표시 |
| Split | game hash train60/validation20/test20 | T03; 결과를 보고 seed·비율 재탐색 금지 |
| RQ2 family | C9 × 3 phase × 잠근 주 분석 투수 전체; Holm .05 | T00·T05 착수 전 |
| 핵심 model contrast | M4−M3, M5−M4 | T06 전; 실제 순서 기여와 구분 |

이 최소 수량은 power analysis 결과가 아니다. 미달 자료를 버리라는 뜻도 아니다. RQ1 기술통계·개발 pilot으로 사용하고 한계를 표시한다. threshold를 바꾸면 당시 확보 수량·정밀도·일정과 영향 범위를 함께 남긴다. 자료가 적다는 이유로 test를 train으로 옮겨 다시 나누지 않는다.

### 제안하는 protocol의 필수 항목

아래는 실행 프로그램이 이미 지원하는 config가 아니라 구현자가 만들 `experiment_protocol.yaml`의 계약 예시다.

```yaml
protocol_id: fmpt_ff_sl_v1
status: draft_until_T00_T03_lock
task: within_pitcher_pitch_type
labels: {FF: 0, SL: 1}
window: PKH_to_FS
setting: retrospective
excluded_window: FS_to_BR
phase_grid_points: 32
alignment_main: linear_event_phase
geometry_bank: C9_v1
split_unit: game_pk
split_salt: fmpt_ff_sl_v1
split_percent: {train: 60, validation: 20, test: 20}
main_metric: balanced_accuracy
main_contrasts: [M4_minus_M3, M5_minus_M4]
rq2_adjustment: Holm
model_seed: 42
bootstrap_seed: 20261122
bootstrap_repetitions: 2000
permutation_seed: 20261122
permutation_repetitions: 4999
test_access: predictions_saved_before_truth
```

본문과 로그는 팀원이 이해할 수 있는 한국어로 작성하고, 학술 용어와 코드 식별자는 원어를 유지한다.

## 2. 입력과 출력의 공통 schema

### 투구와 split

`cohort_manifest.csv`는 **고유 pitch당 1행**이며 다음을 가진다.

| 열 | 내용 |
| --- | --- |
| `pitch_uid`, `selected_video_id`, `all_video_ids` | 고유 투구와 대표 영상·중복 자산 연결 |
| `pitcher_mlbam_id`, `pitcher_name`, `game_pk`, `game_date`, `season` | 실제 game 식별; 날짜 proxy는 별도 열로 보존 |
| `play_id`, `at_bat_number`, `pitch_number`, `identity_source`, `identity_status` | exact join 근거와 충돌·불명 표시 |
| `pitch_type_source`, `pitch_type`, `class_id`, `label_status` | 원본 label과 FF/SL mapping; conflict는 격리 |
| `source_fps`, `analysis_fps`, `camera_view`, `delivery_mode` | 관측·전처리 조건; 미확인은 unknown |
| `raw_path`, `pose_path`, `events_path`, `feature_path` | 복원 가능한 파일 연결 |
| `pkh_frame`, `fs_frame`, `pkh_time_s`, `fs_time_s`, `fs_method`, `event_status` | frame과 timestamp를 모두 저장 |
| `qc_status`, `exclusion_reasons`, `prior_exposure_status` | 포함·제외·과거 test/설계 노출 근거 |

`split_manifest.csv`는 같은 UID·video·game 연결과 split, hash bucket, protocol ID, 고정 시각, 제외 이유를 가진다. `exposure_registry.csv`에는 FML E7·superseded pilot·후속 test·수동/분석 열람 이력을 출처별로 기록한다. 확인되지 않은 이력은 unknown으로 둔다. 알고 있는 기존 test 경기는 새 FMPT 최종 test 후보에서 제외하고 development로만 쓰거나 별도 격리한다. 제외·development 배정 규칙도 protocol에 남긴다. 대상이 바뀌었다는 이유만으로 평가 독립성이 복구됐다고 가정하지 않는다. 1차 연구 전체는 탐색적 pilot으로 보고한다.

### Feature bank

`bank.npz`의 권장 배열은 다음과 같다. 파일 포맷을 달리하면 동일 계약을 만족하는 reader와 작은 사용 예시를 제공한다. Pickled object array를 피한다.

| 키 | shape / 단위 |
| --- | --- |
| `pitch_uid` | N개 문자열; manifest와 일대일 |
| `geometry_names` | 아래 C9의 정확한 순서 |
| `geometry_phase` | N×32×9, PKH=0·FS=1 상대 phase |
| `geometry_valid`, `geometry_interpolated` | N×32×9 boolean; 보간이 쓴 원래 관절 mask를 전파 |
| `geometry_pkh`, `geometry_fs` | N×9, 각 event의 실제 관측값 |
| `duration_ms` | N, 원래 timestamp의 FS−PKH |
| `phase_grid` | 32, 0부터1 |
| `raw_frame_index` / 별도 time map | 원래 구간과 재표본화 대응; variable length는 offset 배열 사용 가능 |

정답·context·QC 진단·원래 길이는 bank와 연결하되, predictor 행렬은 allowlist로 별도 만든다. Train/validation/test별 UID 목록과 각 입력 행렬의 UID 순서를 보존한다. `geometry_phase`에 NaN이 있으면 학습에서만 fit한 imputer가 처리하며 test에서 imputer를 재학습하지 않는다.

`feature_registry.csv` 필수 열: `feature_id, source_name, definition, joints, unit, coordinate_system, time_axis, calculation_window, available_at, future_dependency, valid_rule, interpolation_rule, fit_scope, predictor_allowed, exclusion_reason, source_version`.

## 3. C9와 입력 시점의 정확한 정의

새 C9 순서는 다음과 같다. `s8_features.py`의 angle 정의와 role joint 이름을 재사용한다. Throw/glove는 투구하는 팔·반대 팔, lead/back은 앞다리·뒷다리다.

| 순서 | 기존 구현 이름 | 정의와 단위 |
| --- | --- | --- |
| 1 | `throw_elbow_angle` | throw shoulder–elbow–wrist의 elbow 내각, degree |
| 2 | `glove_elbow_angle` | glove shoulder–elbow–wrist의 elbow 내각, degree |
| 3 | `throw_shoulder_angle` | throw elbow–shoulder–back hip의 shoulder 내각, degree |
| 4 | `glove_shoulder_angle` | glove elbow–shoulder–lead hip의 shoulder 내각, degree |
| 5 | `back_hip_angle` | throw shoulder–back hip–back knee의 hip 내각, degree |
| 6 | `lead_hip_angle` | glove shoulder–lead hip–lead knee의 hip 내각, degree |
| 7 | `back_knee_angle` | back hip–knee–ankle의 knee 내각, degree |
| 8 | `lead_knee_angle` | lead hip–knee–ankle의 knee 내각, degree |
| 9 | `throw_wrist_pelvis_dist` | throw wrist와 같은 frame의 양 hip 중심 거리 / 투구별 고정 stance torso scale |

모두 2D projected 값이다. 실제 anatomical angle·3D rotation으로 부르지 않는다. 0에 가까운 벡터, 불안정한 scale, 필요한 관절 결측은 invalid다. 상수 O03, 중복 scale variant, BR* event 값은 core에 넣지 않는다. 이 목록은 과거 팀의 9개 feature와 동일하다고 검증된 목록이 아니다. 과거 9개와의 mapping은 audit에 따로 남긴다.

**M1의 single pose 정의에 유의한다.** PKH pelvis를 원점으로 한 FS 절대좌표는 PKH 정보를 이미 포함한다. Core C9는 frame-local angle·distance를 쓰고, M1에 PKH 대비 pelvis 이동이나 onset·전체 구간 요약을 섞지 않는다. Stance의 고정 scale을 쓰는 거리에는 이전 calibration 정보가 쓰였다는 사실을 모든 조건에 공통으로 기록한다. Raw-coordinate 확장을 하면 각 frame pelvis-centered 좌표를 쓰고 PKH 고정 원점 좌표와 구분한다.

Core의 C9는 **temporal smoothing 전의 좌표에서 frame별로 계산**한다. PKH/FS snapshot은 해당 관측 frame의 필요한 관절만 사용하고 invalid이면 NaN으로 남겨 train-fitted imputer가 처리한다. Endpoint를 주변 frame으로 채워 single-pose라고 부르지 않는다. `features_ts_nosmooth.npz`가 실제로 이 계약을 만족하는지 먼저 검사하고, 아니면 원본·평활화 전 정규화 좌표에서 재생성한다. M4의 resampling은 같은 unsmoothed framewise bank를 사용하고 phase 양 끝은 snapshot과 정확히 맞춘다. 여러 frame을 쓰는 smoothed event 값은 별도 sensitivity 조건이다.

**M1–M4·U에서 actual timing을 숨겨 넣지 않는다.** Velocity·angular velocity·time map·원래 frame 수·duration·padding 길이·event confidence는 core predictor에 넣지 않는다. M4의 32개 phase점은 모든 투구에 동일하다. QC mask는 imputation·coverage 검증에 쓰고 주 모델의 추가 channel로 넣지 않는다. 결측 패턴의 구종 연관성은 별도 QC-only 진단으로 보고한다.

### 처리 범위와 정렬

1. 자동 PKH/FS 경계는 full-clip에서 찾을 수 있으므로 retrospective로 명시한다. 이후 predictor 계산에는 FS 이후 frame·전체 release window·BR* 값을 사용하지 않는다.
2. Centered smoothing·interpolation이 FS 이후 값에 의존했으면 raw/clean 좌표를 FS에서 자른 뒤 허용 prefix 안에서 재계산한다. 끝단 padding·미분·gap fill의 실제 범위를 registry에 남긴다. 현재 features_scalar를 잘라 열만 고르는 것으로 해결됐다고 보지 않는다.
3. Stance scale·PKH 원점 등 calibration의 구간을 기록한다. PKH 이후나 test 집합 전체에서 scale 통계를 fit하지 않는다. Core는 camera affine none으로 시작하며 camera 보정 성공을 주장하지 않는다. 새 test game 전체의 pose로 보정한다면 transductive 설정으로 별도 표시한다.
4. PKH→FS를 τ=(t−t_PKH)/(t_FS−t_PKH)로 바꿔 32점 linear resampling한다. 연속 유효 구간 안에서만 보간하고 긴 결측을 가로질러 만들지 않는다. 허용 gap·coverage는 train 품질 분포와 검수에서 잠근다. 제안 시작값은 원래30fps 축의 gap≤2frame, feature별 유효 phase≥80%이며 채택 이유와 class별 제외율을 보고한다.
5. DTW는 선택 sensitivity다. Training-only·label-independent 공통 template으로 PKH→FS prefix를 다시 정렬한다. 구종별 정답 template이나 `all_data` template, PKH→BR* 전체 path의 prefix는 금지다. M4의 main linear alignment와 다른 cohort가 되면 계산법 차이와 표본 차이를 분리한다.

## 4. Task별 실행 계약

모든 제안 산출물은 `results/fmpt/<protocol_id>/<run_id>/` 아래에 두고 실행 manifest로 묶는다. 코드 위치는 담당자가 실제 repo 구조에 맞춰 정하되 FML 결과 경로를 덮어쓰지 않는다. 날짜별 산출물 이름을 여러 문서에 따로 복제하지 말고 아래 task 기록을 기준으로 연결한다.

### T00 — Protocol과 작업 범위 고정

담당 제안: 동후. 입력: 이 문서, 연구 설명서, 기존 Notion 설계·결정, T01의 기본 수량. 출력: `experiment_protocol.yaml`, `decision_log.md`, `artifact_index.csv`.

- Confirmed / proposed / verified / unverified를 구별한다. 역할 수락 여부, 사용할 source commit, primary·secondary 투수, version·seed·target mapping을 기록한다.
- 아래 T01–T03 결과에 따라 QC·support·split을 확정하고 lock hash를 남긴다. RQ2 feature/phase family, 주 metric, M4−M3·M5−M4 contrast는 관계·성능을 보기 전에 고정한다.
- 기존 Notion 초안의 RQ2 FDR 예시 대신 이번 primary 소수 family는 Holm을 제안한다. 이는 분석 선택이며 과거 FML p값을 다시 계산하라는 지시가 아니다.
- 완료: 모든 열린 항목에 결정권자·판단 자료·잠금 시점이 있고, test를 열기 위한 checklist가 정의됨.

### T01 — Identity·label·cohort audit

담당 제안: 준호. 입력: Drive의 각 선수 raw/labels/pose/events/features, `cm`의 exact join 코드와 input audit. T00의 기본 target은 FF/SL다.

1. 큰 NPZ를 모두 재추출하기 전에 manifest와 실제 파일 목록으로 asset을 매핑한다. 절대 경로가 다른 컴퓨터를 가리키면 명시적 root map을 만들고 missing file과 구분한다. Ohtani label audit의 “파일 0개” 같은 기록을 실제 공유 폴더의 전량 결측으로 단정하지 않는다.
2. Play ID·투수·날짜·pitch identity로 공식 자료와 연결한다. `cm` runner의 source-row pointer·identity check를 읽고 사용할 수 있는 부분을 이식한다. 임시 경로를 복사해 실행하지 않는다. Ambiguous/multiple/conflicting match를 quarantine하고 nearest-time 추정 join을 주 자료로 쓰지 않는다.
3. FF/SL 원본 code와 공식 pitch type이 충돌하면 양쪽을 보존하고 검토 상태를 둔다. 수정·누락·제외 수량을 기록한다. 속도·spin으로 정답을 임의 추정하지 않는다.
4. 고유 pitch 단위로 중복 asset을 정리한다. Representative selection은 사전 정의한 camera·coverage·tracking QC 우선순위와 고정 tie-break로 수행한다.
5. 선수×구종×game×season×source FPS×view×QC 전후 수량, mixed game 수, 한 class만 있는 game 수, 결측 context를 집계한다. FML의 FF-only·2022/23·FPS filter를 FMPT에 무심코 재사용하지 않는다.
6. Cole·Ohtani·Darvish의 FF/SL metadata·영상·pose·전처리·QC 수량을 단계별로 확인한다. 기존 자료 확인 기록의 FF/SI 수량은 과거 source 증거로 보존하며 SL 수량으로 간주하지 않는다. SL/ST를 분리하고 SL 미확보분은 T09에 즉시 넘긴다. 주 투수는 FF/SL support와 품질로 선택하며 과거 SI 수량이나 예측 점수로 정하지 않는다.

출력: `cohort_manifest.csv`, `identity_audit.csv`, `cohort_counts.csv`, `asset_map.csv`, `source_manifest.json`.

완료: 모든 포함 투구가 verified identity와 non-null `game_pk`·FF/SL을 갖고, 원본→최종 수량이 제외 이유와 맞으며, file·label·duplicate·QC를 구분할 수 있음. 원본 CSV 재확보가 필요하면 exact request·시즌·hash를 남긴다. 최종 test를 보호하기 위한 aggregate support 확인만 수행하고 motion–label 관계나 모델 점수는 아직 보지 않는다.

### T02 — FS·pose 품질 검수와 입력 범위 점검

담당 제안: 준호. 의존: T01 기본 연결 + T03의 preliminary game 분할. 출력: `event_review.csv`, `qc_rules.yaml`, `event_qc_report.md`, `availability_audit.csv`.

- Development에서 seed 고정 무작위60/투수를 뽑되 FF/SL·검출 method·game을 가로지른다. 가능한 경우 class별30, 최소6game을 확보한다. 균등 층화 sample의 비율을 전체 실패율로 일반화하지 않는다. 위험 flag 표본 최대20은 별도 집계한다.
- 원영상 또는 동기화된 overlay에서 lead foot contact/plant를 판독한다. `review_frame`, 원래 timestamp, 자동 FS 차이, 판독 가능/모호/잘못된 사람 추적, 검토자, 근거 경로를 기록한다. 구종 label과 모델 결과는 가리고 판독한다. 두 검토자의 가능한20사례 이중 확인은 권장 사항이다.
- 위 제안 허용 기준과 class별 검수 오차를 확인한다. 판독 모호 사례는 분모에서 숨기지 말고 비율을 별도로 제시한다. 자동 FS가 인간 판독과 어느 정도 맞았다는 결과와 전체 keypoint GT accuracy를 구분한다.
- 현재 `ankle_plant`/`ankle_speed`의 실패를 재현하고, rule 수정이 필요하면 새 run ID에만 적용한다. Cole의 정상 사례를 regression 점검하되 FML 모델·통계 재실행은 하지 않는다. 임계값 sweep의 최고 정상률만으로 결정하지 않는다.
- `d_fs_br_ms>250`은 위험 진단으로 남길 수 있다. 이를 main exclusion의 유일한 기준이나 predictor로 쓰지 않는다. 실제 FS 판독과 class·camera별 영향을 확인한다. FS→BR feature를 연구에 추가하지 않는다.
- Pose coverage·보간·bone-length jump·tracking switch·scene cut를 점검하고, QC를 강화했을 때 FF/SL·game support가 어떻게 달라지는지 기록한다.
- Test 입력 QC는 잠긴 label-blind 규칙으로 적용한다. 사람이 test 입력을 검수한다면 정해진 rubric·label 비공개로 수행하고 모델 선택에 되먹이지 않는다. Test에서 detector를 수정하게 되면 version을 바꾸고 평가 범위와 노출을 다시 기록한다.

완료: FS 오류의 영향과 처리 방침이 명확하고, 허용한 입력에서 FS 이후 frame 의존성이 점검됐으며, 주 분석 가능한 구간·표본 수가 정해짐. 원영상 접근·manual event 판독이 안 되면 그 한계를 명시하고 FS 신뢰성을 검증 완료로 표시하지 않는다.

### T03 — Game split·과거 노출 이력과 잠금

담당 제안: 창민. T01 기본 manifest가 있어야 하고 T02의 검수 표본을 고르기 전에 preliminary split을 만든다. QC로 투구가 빠져도 기존 game 배정은 유지한다.

```text
digest = SHA256("fmpt_ff_sl_v1:<pitcher_mlbam_id>:<game_pk>")
bucket = integer(digest의 앞 16진수 16자리) mod 100
0..59 = train, 60..79 = validation, 80..99 = test
```

문자열 encoding은 UTF-8, 정수 변환은 unsigned hexadecimal이다. 같은 game을 pooled 확장에서 여러 투수로 연결한다면 pitcher ID를 뺀 공통 game grouping으로 새 protocol을 별도로 만든다. 이번 투수별 실험에 pooled 설정을 조용히 섞지 않는다.

- 과거 E7·제외 pilot·후속 FML test·이미 관계/예측을 본 경기 목록을 source와 함께 모은다. Known exposed game은 새로운 final test 후보에서 제외하는 고정 규칙을 먼저 적용한다. Unknown 이력은 독립성이 확인됐다고 쓰지 않는다.
- `game_pk`, `pitch_uid`, 모든 asset ID의 split 교집합을 검사한다. 모델별 test UID 목록도 정확히 같아야 한다.
- Class·mixed game 수와 season/view/FPS 분포를 확인한다. Test support가 계획보다 적어도 다른 hash seed로 좋은 분할을 찾지 않는다. 필요하면 평가 보류·exploratory 표시·새 추가 수집 protocol 중 하나를 기록한다.
- Development validation은 game-disjoint다. Inner grouped CV를 쓰면 imputer·scaler·reference도 각 inner train에서 fit한다. 표본이 적을 때 단일 고정 validation으로 단순화하고 이유를 적는다.

출력: `split_manifest.csv`, `split_support.csv`, `exposure_registry.csv`, `split_lock.json`, `split_checks.json`.

완료: split·asset 교집합 0, exclusion/exposure 목록 추적, hash·잠금 시각·파일hash 저장, label/model 접근 규칙 명시. 이전 FML의 70/15/15 split과 FMPT의 새60/20/20 제안을 혼용하지 않는다.

### T04 — C9 bank와 M1–M5·U 행렬 생성

담당 제안: 준호. 의존: T02 QC·입력 경계, T03 split. 출력: `bank.npz`, `feature_registry.csv`, `feature_coverage.csv`, `representation_manifest.json`, 모델별 `X`·UID·schema.

| 조건 | C9 기준 predictor 수 | 규칙 |
| --- | ---: | --- |
| M1 | 9 | FS C9 |
| M2 | 18 | PKH9 + FS9 |
| M3 | 27 | M2 + (FS−PKH)9 |
| M4 | 315 | M3 27 + 32×9 phase값 288; flatten 순서는 phase-major |
| M5 | 316 | M4 + duration_ms 1 |
| U | 63 | M3 27 + 9×(mean, sample SD, min, max)36; 같은32phase 사용 |

위 차원은 결측 flag·context를 추가하지 않은 제안 입력 차원이다. 실제 변환·선택을 추가하면 별도 조건 ID와 차원을 기록한다. M4와 M5에 source frame count나 interpolation ratio를 몰래 추가하지 않는다.

- 30fps 표현을 공통으로 쓰되 native30·native60의 경로와 재표본화를 기록한다. 기존 FML의 source FPS>45 조건을 자동 상속하지 않는다. Source FPS가 구종과 강하게 섞이면 동일 FPS subset을 sensitivity로 비교하거나 cohort 범위를 좁힌다.
- Core 비교용 cohort는 사전 identity·event·공통 C9 coverage 규칙으로 한 번 정하고 전 조건이 같은 UID를 쓴다. 조건별 결측을 보고 유리한 complete-case 집합을 따로 고르지 않는다. Native60에서30fps event frame을 고르는 규칙도 고정하고, 관측 FS frame을 여러 frame의 평균으로 바꾸면 static의 정보 범위가 달라졌다고 기록한다.
- Event 값과 phase endpoints의 일치, duration timestamp 계산, source→clean→event→feature의 최소32사례 왕복 추적(가능한 class×game·선수 포함), mask 전파를 검사한다.
- M2/M3 delta equality, M3⊂M4⊂M5의 열 포함 관계, train/validation/test 같은 bank·UID, predictor allowlist를 검사한다.
- Median imputation과 scaling은 T06에서 train에 fit한다. 이 단계에서 전체 cohort mean/std로 바꾸지 않는다. 완전결측 train열은 그 사실과 처리 규칙을 기록하며 test를 보고 살리지 않는다.

완료: 다른 agent가 bank·schema만으로 모든 행렬을 만들 수 있고, 동작값·actual timing·QC 정보가 구분되며, FS 이후·정답 유래 열이 core에서 0개임.

### T05 — Training-only RQ1·RQ2

담당 제안: 지혜. 의존: T03 고정 split, T04 bank. T02의 실패 사례를 읽고 자동 FS를 ground truth로 취급하지 않는다.

**RQ1:** 구종별 C9의 mean·sample SD·IQR·유효 N을 phase별로 구한다. Game별 값을 먼저 계산해 game 동일 가중 결과를 주로 보여주고 pitch 수 가중 결과를 sensitivity로 남긴다. 단위가 다른 feature의 raw variance를 합치지 않는다. 두 class가 있는 game에서는 paired class-mean 차이를, 모든 game에서는 class별 분포를 별도로 보여준다. PKH→FS duration도 ms로 따로 비교한다.

**RQ2 primary family:** C9 × 상대 phase 3구간(0≤τ<1/3, 1/3≤τ<2/3, 2/3≤τ≤1)의 평균을 사전 통계량으로 삼는다. 각 phase에서 유효점 평균을 계산하고 coverage 규칙을 동일 적용한다. 구간 경계를 결과를 보고 바꾸지 않는다.

1. 두 class가 각각2투구 이상 있는 train game을 해당 within-game 비교의 대상 game으로 둔다. 그 미만인 game의 제외 수와 class support를 남긴다. 이것은 RQ3 전체 cohort 제외 규칙이 아니다.
2. 각 game의 FF−SL 평균 차이를 구해 game 동일 가중 평균·median·방향 일치 비율을 보고한다. Degree·torso 단위의 raw difference를 기본으로 두고 train 전체의 label-independent scale로 표준화한 값은 보조로 낸다.
3. Game bootstrap 2,000회로 효과 CI를 계산한다. Permutation은 game 안에서 pitch 단위 class label을 바꾸되 class 수를 보존하고 4,999회, p=(1+#|T_perm|≥|T_obs|)/(1+B)를 쓴다. Frame이나 반복 pitch pair를 독립 표본으로 세지 않는다.
4. Game 안에서도 view·delivery·count와 class가 완전히 엮이면 exchangeability가 성립하지 않을 수 있다. 충분한 support가 있는 사전 strata 안의 permutation을 sensitivity로 수행하고, 불가능하면 해당 confounding과 분석 불가 수를 보고한다. 무리하게 잘게 나눠 유효 permutation이 없는 검정을 만들지 않는다.
5. 잠근 주 분석 투수 전체의 27개씩을 하나의 Holm family로 묶는다. 유효 검정 수와 NA 이유를 남기고 결과를 본 뒤 family를 쪼개지 않는다. Secondary 투수·duration·추가 feature는 별도 exploratory family로 표시한다. 원 p값·보정 p값·효과·CI를 함께 제공한다.
6. 기본 QC/엄격 QC, smoothing 대안, FPS/view/season 공통 support에서 방향·크기가 유지되는지 확인한다. 표본을 고정한 계산법 비교와 QC로 표본이 달라진 비교를 분리한다. No class overlap이면 그 stratum의 효과는 추정 불가다.

출력: `rq1_curves.csv`, `rq1_game_summaries.csv`, `rq2_effects.csv`, `rq2_family_manifest.json`, `qc_sensitivity.csv`, 그림, `rq12_handoff.md`.

완료: train-only 증거, game·class support, correction family, 효과 방향·불확실성, null·실패까지 연결됨. 유의한 feature만 전달하지 않고 사전 family 전체를 전달한다. 전체 cohort 설명 그림은 최종 평가 후 별도 표시로만 추가한다.

### T06 — Baseline·ablation과 validation 선택

담당 제안: 창민. T03 split과 T04 bank가 필요하다. T05가 끝나기 전에도 fixed C9 모델 구현·baseline 준비를 진행할 수 있다.

- 환경: Python·numpy·scikit-learn 등 실제 version을 기록하고 설치 가능성을 확인한다. 작은 tree ensemble의 기본 제안은 `HistGradientBoostingClassifier`이며 미지원이면 가능한 동일 계열과 grid를 protocol에 기록한다. XGBoost 설치를 선행 필수로 만들지 않는다.
- LR grid: `C ∈ {0.01,0.1,1,10,100}`, `class_weight ∈ {None,balanced}`. Train median imputation + StandardScaler를 pipeline에 넣는다. 수렴 상태·max_iter·solver·시간을 남긴다.
- Tree grid: `max_iter ∈ {100,200}`, `max_leaf_nodes ∈ {7,15}`, `l2_regularization ∈ {1,10}`, learning_rate=.05를 시작안으로 한다. 자동 early stopping이 pitch-level random validation을 만들지 않도록 끄고, 외부 game validation으로 선택한다. 각 입력 조건의 tuning budget을 동일하게 유지한다.
- 각 조건·각 모델은 validation BA로 선택하고 동률이면 log loss, 이후 사전 순서의 작은 모델을 택한다. Test 점수로 family·epoch·seed·threshold를 고르지 않는다. Binary probability threshold=.5를 기본으로 고정하며 바꾸면 train/validation에서만 근거를 남긴다.
- M0a는 train class frequency의 확률·majority decision이다. M0b는 실제 pre-pitch count·inning·outs·base occupancy·score·batter stance 등 확보한 항목의 LR이다. 현재 원본 count 결측을 임의 숫자로 채워 context가 있다고 만들지 않는다. Missing category와 train imputation을 명시한다.
- Pose-only M1–M5·U가 core다. Pose가 context보다 추가 가치가 있는지 보려면 validation에서 미리 선택한 M4/M5를 M0b에 더한 context+pose 조건을 별도로 잠근다. 같은 전처리·class weights·budget과 같은 test UID로 M0b 대비 차이를 보고한다.
- QC-only 입력(coverage·missingness·FPS 등)은 shortcut 진단으로 별도 실행할 수 있으나 좋은 점수를 core pose evidence로 포함하지 않는다. ID·game/date·label·zone·구속·spin·결과·pitch 이후 count는 predictor 금지다.
- 주 contrast는 각 model family 안의 M4−M3·M5−M4다. Family를 바꿔 얻은 gain과 입력을 추가해 얻은 gain을 혼동하지 않는다. M2−M1·M3−M2·M4−U는 보조 기술 비교다.

출력: `validation_metrics.csv`, `validation_predictions.csv`, `fit_lineage.csv`, `feature_allowlist.json`, `selected_models.json`, 학습/validation curve(실제 저장한 경우만), `model_lock.json`.

완료: fit·selection 범위와 bank ID가 추적되고, fixed C9 전 조건의 same UID·same split·similar budget이 확인되며, 최종 test 조건·확률 출력·지표 정의가 잠김. 딥러닝 비교는 그 뒤 여유가 있을 때만 한다.

### T07 — Test 1회 평가와 uncertainty

담당 제안: 창민, 검토 제안: 동후. 의존: T00–T06의 필요한 잠금·검사. 코드 준비와 실제 test truth 접근을 분리한다.

1. Test 전 체크: overlap0, identity verified, FS 처리 version 고정, 열 allowlist 통과, source/feature/model/split hash 저장, class support와 평가 가능 범위 명시, test-based 선택 없음.
2. Validation으로 고른 설정을 고정한 뒤 train+validation으로 imputer·scaler·공통 template·모델을 최종 refit할 수 있다. 이 경우 모든 조건이 같은 범위로 refit하고 scope를 정확히 기록한다. RQ1/RQ2는 기존 train-only 출력을 유지한다.
3. Test predictor로 UID·class0/1 확률·prediction을 먼저 저장하고 hash를 고정한다. 그 후 지정된 truth store와 exact UID로 join해 평가한다. `test_access_audit.csv`에 접근 순서·시각·상태를 남긴다. 이미 label이 코드에서 선로딩됐다면 target-free라고 쓰지 말고 실제 범위를 기록한다.
4. BA=½(recall_FF+recall_SL), Macro-F1은 고정 label [0,1]과 zero_division 규칙을 명시한다. BA는 두 class가 없는 평가 집합에서는 NA다. Confusion matrix는 고정2×2, log loss는 두 class 확률을 사용한다. Probability clipping과 epsilon을 기록한다.
5. Test game을 replacement로2,000회 뽑고 해당 game의 모든 투구를 같은 횟수만큼 포함해 pooled metric과 모델 간 paired delta를 계산한다. 모든 모델에 같은 draw를 쓴다. 2.5/97.5 percentile을 기술적95% CI로 제시한다. 한 class만 남은 BA draw는 NA로 기록하고 수·비율을 보고한다. 조용히 다시 뽑아 성공 draw만2,000개 만들지 않는다.
6. 주 결과는 pooled pitch-weighted BA이며 mixed game의 game-equal BA도 sensitivity로 제공한다. 단일 class game의 BA는 NA지만 pooled 분석의 투구는 유지한다. 두 지표의 대상 game 수 차이를 명시한다.
7. `M4−M3`, `M5−M4`와 context+pose−context의 paired delta CI를 보고한다. 여러 contrast CI를 동시 보장 구간이나 확증적 유의성으로 쓰지 않는다. 검정까지 추가하면 family·보정을 사전 정의한다. Seed42 결과를 주로 두고 development에서만 추가 seed 진단을 한다.
8. Test 이후 모델·QC·feature를 바꾸려면 새 version과 exploratory 상태 또는 새로운 독립 평가가 필요하다. Test를 반복 열어 최고 조건을 골라 같은 최종 표에 넣지 않는다.

출력: `test_predictions_target_free.csv`, `test_metrics.csv`, `confusion_matrices.csv`, `paired_deltas.csv`, `game_metrics.csv`, `bootstrap_audit.json`, `test_access_audit.csv`, `run_manifest.json`.

완료: 잠근 조건의 단일 평가와 저장 결과의 재현 경로가 있고, NA·실패·미평가를0점으로 바꾸지 않았으며, 결과 해석이 해당 투수·pair·window·관측 조건에 한정됨.

### T08 — 설명 보고서·발표 근거와 공유

담당 제안: 동후, 분석 그림: 지혜·창민. 결과 수치 재계산 없이 저장한 CSV를 읽는 보고서 builder를 권장한다.

출력: `first_results.md`, `claims.csv`, `figures/`, `tables/`, `handoff.md`.

- `claims.csv`: `claim_id, claim_text, source_artifact, source_locator, run_id, split_id, cohort_scope, evidence_status, limitation, presentation_use`.
- Figure 제안: 원본→QC→최종 cohort flow, FF/SL C9 궤적, game별 효과 forest/dot plot, duration 분포, M0–M5/U BA와 paired gain, QC sensitivity. 오류막대가 SD인지 game CI인지 표시한다.
- FML 전환 설명에는 팀 보고와 이번 직접 확인을 구분하고 기존 cross-player 검정을 다시 수행하지 않는다. FMPT 결과는 숫자가 생긴 이후에만 채운다.
- Notion에는 현재 요약·최신 문서 위치·핵심 결정·미완료·다음 행동만 남긴다. 파일은 버전이 고정된 attachment/검증된 repository 링크로 연결한다. 로컬 파일을 아직 push하지 않았는데 존재하지 않는 GitHub URL을 만들지 않는다.
- Handoff에는 소유 팀원·실제 Agent·작업 ID·상태·변경 범위·입력/출력 hash·검증·실패·다음 첫 명령 또는 구체적 행동을 남긴다. 사람용 보고서에 긴 agent 로그를 복사하지 않는다.

완료: 다른 팀원이 보고서로 전체 결론과 한계를 이해하고, 다른 agent가 입력·version·명령·미결정을 찾아 작업을 재개할 수 있음.

### T09 — SL 선행 확보와 후속 추가 추출 명세

담당 제안: 동후 결정, 준호 추출. SL 확보가 미확인이므로 T01 기본 audit 직후 필요한 SL 추출을 선행하고 T02 QC를 적용한다. T05–T06이나 FF–SI pilot 완료를 기다리지 않는다. 이후 남은 부족분은 후속 추출로 관리하고, 기존 자료·결과는 보존한다.

- `extraction_request.csv`: 투수ID·구종·season/game·play ID·현재 부족량·예상 QC 통과율·목표 유효수·우선순위·추출 사유·source URI.
- 현재 pair 부족분을 먼저 채우고, label·game·camera overlap이 충분한지 검사한다. 단순히 가장 많은 투구나 가장 높은 기존 점수를 가진 후보를 택하지 않는다.
- 다른 계열 pair 후보는 metadata support를 먼저 audit한다. 구종 정의 변경(SL/ST 등)이 season과 겹치는지 확인하고 임의 합치지 않는다.
- 새 test 후보는 기존 test 노출 이력과 중복되지 않게 설계한다. 새 protocol·수집 시점·고정 hash를 남긴다.

완료: 추출 agent가 대상과 우선순위·완료 수량을 해석할 수 있고, “추가 추출 가능”과 “유효 데이터 확보 완료”가 구분됨.

## 5. 병렬 진행 순서와 일정 차질 대응

```text
T00 초안 + T01 기본 identity
             ↓
T03 preliminary split ─→ T06 모델 코드 준비
             ↓
T02 development QC ─→ T04 bank ─→ T05 RQ1/RQ2
             ↓              └──→ T06 validation
T00 최종 잠금 + T03 lock             ↓
                               T07 test
                                  ↓
                               T08 보고서
T01의 SL 미확보분 → T09 선행 추출 → T02/T04
T02/T05/T06의 후속 부족분 ─────→ T09 추가 추출
```

SL 자료가 준비되지 않았으면 FF–SL RQ1–RQ3는 미실행으로 표시하고 확보 현황·추출 계획을 먼저 낸다. T01·T02가 실패해도 agent는 허용된 metadata audit·join 코드 검토·모델 인터페이스 작성·보고서 틀을 진행할 수 있다. Unknown을 임의 값으로 채워 실험을 완주하지 않는다. FS가 해결되지 않은 상태의 결과는 prototype/exploratory로 한정한다. 11/29까지 T07 조건이 충족되지 않으면 “최종 평가 미실행”을 명시하고 validation·품질 실패 원인·추가 추출 계획을 1차 결과로 낸다.

## 6. 담당 agent에게 그대로 전달할 요청문

```text
이번 담당 작업은 FMPT T[번호]다. docs/FMPT_research_guide_20261122.md,
docs/FMPT_agent_execution_plan_20261122.md의 해당 task,
docs/FMPT_data_and_code_audit_20261122.md와 직전 task handoff를 읽어라.
실제 입력·현재 branch·기존 변경을 확인한 뒤, 내가 허용한 작업 범위에서 구현·검증해라.
FF–SL 우선 및 SL 확보·선행 추출, retrospective PKH→FS, FS→BR 제외, game split 보호를 지켜라.
문서의 제안 파일을 기존 구현으로 오해하지 말고 필요한 script·config를 실제로 만들어라.
모델 점수나 test를 보고 QC·feature·split을 바꾸지 마라.
정해진 task 산출물과 검증 결과, 미실행·실패, 다음 담당자의 첫 작업을 handoff에 기록해라.
작업 로그에는 내 이름/실제 Agent/작업 ID를 남겨라.
다른 담당자 결과를 덮어쓰거나 별도 지시 없이 commit·push하지 마라.
연구 범위를 바꿔야 하는 문제는 사실·영향·대안과 함께 질문하고 독립 작업은 계속해라.
```

## 7. 완료 상태를 기록하는 양식

```text
소유 팀원 / Agent / 작업 ID / task:
상태: 계획 / 작업 중 / 검토 중 / 완료 / 부분 완료
실제 요청 범위와 변경 파일:
입력 위치·source commit·manifest hash:
산출물·schema·run ID·SHA-256:
실행 명령·환경·실제 검증 결과:
미실행 / 실패 / 제한 / decision log:
다음 담당자와 다음 첫 행동:
Notion 공유 기록 URL / 공유 완료 여부:
```

“문서 작성 완료”, “코드 구현 완료”, “실험 실행 완료”, “결과 검토 완료”는 별개다. 이 계획을 만든 시점에는 FMPT 모델·QC·test는 실행하지 않았다.
