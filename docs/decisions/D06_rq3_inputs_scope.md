# D06. RQ3 입력: 쓸 수 있는 입력은 모두 만들고, 범위(scope)를 표시해 넘긴다

| 항목 | 내용 |
|---|---|
| decision_id | D06 |
| 상태 | 결정 (사용자 결정: "feature 빼지 말고 쓸 수 있는 입력은 다 냅둬") |
| 결정자·날짜 | 준호, 2026-11-06 |
| 영향 | RQ3 (창민). `rq3_inputs.py`, `features/rq3_inputs/`, `feature_dictionary.csv` 의 범위 열 |

## 질문

RQ3 는 "release 이전 동작으로 최종 zone 을 예측할 수 있는가"이다. DTW 유래 feature(template 대비 이탈, time map, warp)는
(1) 전체 클립(release 이후 포함)으로 경로를 구했고 (2) template 에 평가 game 투구가 섞여 있다. 이런 feature 를 RQ3 입력에서 빼야 하는가?

## 결정

**빼지 않는다.** 선택은 RQ3 담당자가 한다. 전처리 쪽은
1. cutoff 이전 frame 만으로 만든 입력(S/U/T/Q)과 prefix DTW variant(P)를 **모두** 만들고,
2. 각 값이 어떤 정보로 계산됐는지를 열로 표시해, 다음 사람이 규칙에 맞는 값을 바로 골라낼 수 있게 한다.

## 만든 입력 (`python preprocessing/rq3_inputs.py config_gerrit_cole.yaml`)

`data/runs/gerrit_cole_v2_affine/features/rq3_inputs/<scope>/cutoff_<fs|br>/`

| 파일 | 수준 | 내용 | alignment_scope | fit_scope |
|---|---|---|---|---|
| `S.csv` | S static | cutoff frame 의 시계열 feature 전부 | none | none |
| `U.csv` | U 순서 없는 요약 | [관측 시작, cutoff] 의 mean·sd·min·max | none | none |
| `T.csv` | T temporal summary | cutoff 까지 끝난 이벤트 구간 duration, 변화량·기울기, 이벤트→cutoff 시간, 속도 peak 와 시각 | none | none |
| `Q.npz` | Q ordered sequence | cutoff 직전 1.2 s (37 frame) 시계열 + valid/interp mask + 상대 시각 | none | none |
| `P_prefix_dtw.csv` | P (variant) | template·투구를 둘 다 cutoff 까지 잘라 다시 DTW → prefix time map, warp profile, template RMSE, 정렬 QC | prefix | all_data 또는 training_only |

전체 클립 feature (`features_scalar.csv` 의 `cons_rmse_*`, `tmap_*`, `warp_*` 등)도 그대로 둔다. `feature_dictionary.csv` 에서
`alignment_scope = full`, `fit_scope = all_data (template)` 로 표시돼 있다.

## 반드시 알아야 할 범위

| 항목 | 상태 | RQ3 에서의 의미 |
|---|---|---|
| 이벤트(onset·PKH·FS·BR*) 위치 | 전체 클립으로 검출 | **retrospective pre-release** 설정. online 예측 성능이라고 부르지 않는다 |
| 정규화 원점·scale | PKH 골반, 준비 자세 torso | cutoff 가 FS·BR* 이면 cutoff 이전 정보 |
| 경기 단위 affine (D01) | 각 game 의 준비 자세 평균 → 분석 세트 template, 모든 game 사용 (`fit_scope = per_game affine S (transductive)`) | 준비 자세는 투구 시작 전 정보라 cutoff 는 넘지 않는다. 다만 평가 game 의 다른 투구와 평가 game 이 섞인 template 을 쓰므로 엄격한 독립 평가에는 학습 game 만으로 template 을 만드는 보정이 필요하다 (미구현). 민감도는 `A_uncal`(보정 전) 로 확인 |
| P 의 template | 기본 = 단계 7 template (all_data) | 평가 game 이 member 에 포함 → **독립 평가에는 `--template-ids <학습 game 목록>` 으로 다시 만든 `training_only` 결과를 쓸 것** |
| 전체 클립 DTW feature | full | release 이후 frame 정보가 섞임 → 독립 평가 입력으로 부적합. 탐색·RQ1·RQ2 용 |
| `d_fs_br_ms` 등 | cutoff 이후 이벤트가 끝점이면 사용 불가 | cutoff = FS 면 FS→BR* duration 은 쓸 수 없음 (`T.csv` 는 자동으로 제외) |
| 평활화 | Savitzky–Golay (중심 창) | 창 반폭(≈2 frame) 만큼 cutoff 이후 frame 이 cutoff 근처 값에 섞인다. 민감하면 `features_ts_nosmooth.npz` 로 비교 |

## 남은 할 일 (RQ3 담당)

- split 이 정해지면 학습 game 목록 CSV(`game_id` 열 = game_pk)를 만들어 `python preprocessing/rq3_inputs.py config_gerrit_cole.yaml --template-ids <csv>` 실행.
- cutoff 후보(`rq3.cutoffs`)와 sequence 길이(`rq3.sequence_sec`), 요약 feature 목록(`rq3.summary_feats`)은 config 에서 바꿀 수 있다.
- scaling·imputation·feature selection 은 모델 쪽에서 학습 fold 안에서 한다 (이 파일들은 투구 단위 값만 계산, 데이터 전체로 맞춘 값 없음 — P 의 template 제외).
