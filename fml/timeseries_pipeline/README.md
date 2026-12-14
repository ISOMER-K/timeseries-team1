# TimeSeries 공통 분석 실행 기반

이 패키지는 추출이 끝난 Keypoint NPZ와 manifest를 받아 입력 검사, 단계 실행, 실행 기록, 캐시, 게임 단위 분할 잠금을 관리합니다. 비디오 수집·Keypoint 추출, RQ1/RQ2 최종 분석, 신규 RQ3 학습/평가는 구현 범위가 아닙니다. 연결되지 않은 단계는 `blocked`로 기록하며 성공으로 표시하지 않습니다.

## 실행

저장소 루트에서 설정 파일을 선수·시즌·구종에 맞게 복사해 수정한 뒤 실행합니다. Split ratio와 seed는 템플릿에서 비어 있습니다. 실제 투수/game 수와 평가 설계를 확인한 뒤 팀이 동결해야 합니다.

```bash
cp configs/pipeline.template.json configs/my_cohort.json
python -m timeseries_pipeline run \
  --input data/extracted/picklebot_pose_dataset_compact \
  --config configs/my_cohort.json \
  --output runs/my_cohort_v1
```

`--dry-run`은 스키마와 Keypoint 파일을 읽고 실행 순서를 출력하지만 결과 폴더를 만들지 않습니다. 재실행은 같은 output에 `--resume`을 지정합니다. 실행 폴더는 최초 생성 뒤에만 resume할 수 있습니다. 유효한 단계별 캐시는 재사용하고, 입력·해당 단계 설정·선행 산출물·코드/어댑터 지문이 바뀐 단계와 후속 단계만 새 캐시 항목으로 생성합니다. 기존 캐시 파일은 덮어쓰지 않습니다.

```bash
python -m timeseries_pipeline run --input <manifest-or-directory> \
  --config configs/my_cohort.json --output runs/my_cohort_v1 --resume
```

완료/차단 상태는 `latest_status.json`, 입력·설정·코드 provenance는 `attempts/<id>/provenance.json`, 단계별 상태는 `attempts/<id>/stage_status.json`, 실행 로그는 `run.log`, 단계 산출물은 `cache/<stage>/<fingerprint>/`에 저장됩니다. 통합 보고서는 `cache/integrated_report/<fingerprint>/integrated_report.md`와 `.json`입니다. 입력 스키마 오류도 attempt 보고서에 기록합니다. 비성공 실행은 CLI 종료 코드 2를 반환하지만, 차단 원인과 보고서는 저장됩니다.

## 입력 계약

입력은 `manifest.csv` 또는 `clip_manifest.csv` 한 개와 각 `keypoint_file`이 가리키는 NPZ입니다. 현재 필수 metadata는 `video_id`, `pitcher`, `date`, `pitch` 또는 `pitch_type`, `fps`, `keypoint_file`입니다. `season`이 없으면 날짜 연도에서 파생했다는 provenance 필드를 남깁니다. NPZ는 `(T,17,2)` `keypoints_xy`, `(T,17)` `keypoint_scores`, `(T,)` 단조 증가 `timestamps_sec`, `(T,)` 단조 증가 `frame_indices`, COCO-17 순서 `keypoint_names`를 포함해야 합니다. 좌표와 신뢰도 배열은 수치형이어야 하며, 기존 전처리와 같이 `NaN`을 결측 marker로 허용하고 downstream mask/interpolation 처리를 위해 보존합니다. `Inf` 좌표·신뢰도는 거부하며, timestamp와 frame index는 유한하고 단조 증가해야 합니다. 신뢰도 값에 임의의 범위 cutoff를 적용하지 않습니다. 원본 입력은 읽기 전용입니다. 내부 전처리 manifest에는 허용된 identity/quality 필드만 쓰고 알 수 없는 metadata 열은 원본에 그대로 둡니다. FPS는 양수인지 검사하지만 특정 FPS로 재표본화하지 않습니다.

기본 실행기는 NumPy와 Python 표준 라이브러리로 동작하며 CUDA를 요구하지 않습니다. Apple Silicon CPU에서 사용할 수 있습니다. PyTorch/MPS는 adapter가 필요할 때 선택적으로 사용할 수 있지만 공통 실행기 필수 의존성은 아닙니다.

`pitch_uid`와 `game_pk`가 없더라도 입력 스키마 검사는 완료될 수 있으나, 이를 `video_id`나 날짜로 조용히 대체하지 않습니다. `split_freeze`에서 둘 중 하나가 없거나 충돌하면 차단됩니다. 여러 video asset이 하나의 pitch에 연결되면 split은 pitch 단위로 만들고 모든 asset의 game 배정을 같이 유지합니다. 서로 다른 asset의 선수·시즌·구종·zone label이 충돌하면 해당 split은 차단됩니다.

## 단계와 adapter 계약

실행 순서는 `input_validation → preprocessing → feature_bank → split_freeze → RQ1 → train_target_access → RQ2 → validation_target_access → RQ3_selection → rq3_test_evaluation → integrated_report`입니다. `split_freeze`는 target 열을 읽지 않고 identity-only 분할 manifest를 고정합니다. RQ2 adapter가 연결된 경우에만 RQ1 이후 Train target 파일을 만듭니다. RQ2가 끝나고 RQ3 선택 adapter가 연결된 경우에만 Validation target 파일을 만듭니다. Test target 파일은 protocol/selection freeze와 별도 승인 기록을 통과한 새 Test adapter 실행 직전에만 만들며, 기본 설정에서는 읽거나 생성하지 않습니다. 단계 실패/차단 시 의존 단계는 실행되지 않습니다. 마지막 통합 보고서는 진단 문서로 생성될 수 있지만, 상위 단계가 차단된 실행을 성공으로 표현하지 않습니다.

Python adapter는 `StageAdapter.run(context) -> StageOutcome`을 구현하고 config의 `adapters.<stage>`에 `package.module:AdapterClass`로 등록합니다. adapter는 `context.allowed_inputs`에 있는 파일만 읽고 `context.output_dir` 아래에만 씁니다. 파일 산출물은 해당 디렉터리 기준 상대 경로로 반환합니다. Preprocessing은 target 없는 `preprocessing_manifest.csv`와 원시 pose 파일만 받습니다. Feature Bank에는 identity 전용 `pitch_identity.csv`, 안전 allowlist로 구성된 `pre_pitch_context.csv`, target 없는 전처리 산출물만 전달합니다. Feature Bank adapter는 `features.csv`와 `feature_registry.json`을 내보내야 합니다. Feature 표는 `pitch_uid`, `game_pk`를 포함하고 한 투구당 한 행이어야 합니다. Registry에는 정의·단위·관절·좌표계·mask·가용 시점·미래 frame 의존성을 기록합니다. Split 전에 feature 계산은 결정적 투구별 계산만 허용하고 scaler/imputer fit, cohort reference, DTW template, target/Test 기반 계산은 차단합니다. Target/zone/result/label 열이 feature에 섞이면 split gate가 차단합니다. Train/Validation/Test 접근은 다음 파일 계약으로 제한합니다.

- RQ1: split이 이미 고정된 뒤 label-free `train/validation/test_features.csv`, 각 identity-only ID manifest, `split_lock.json`, feature registry를 전달합니다. 이는 전체 코호트 동작의 설명적 요약을 허용합니다. Adapter는 `target_accessed=false`를 명시해야 하며, RQ3에 쓰는 RQ1-informed 후보는 Train 게임 또는 training fold에서 다시 계산했다고 기록해야 합니다. RQ1 산출물은 RQ3 adapter에 전달하지 않습니다.
- RQ2: `train_targets.csv`와 Train feature만 전달합니다. Validation/Test target은 아직 생성되지 않습니다.
- RQ3 선택: `train_targets.csv`, `validation_targets.csv` 및 Train/Validation feature만 전달합니다.
- Test 평가: `evaluation.enabled`, `protocol_frozen`, `selection_frozen`이 모두 true이고, 동결·승인 기록이 명시적으로 Test 접근을 승인한 경우에만 Test target 파일을 만든 뒤 adapter를 호출합니다. 기본 설정은 비활성이고 adapter도 연결되어 있지 않습니다. 기존 E7 Test 평가는 자동 재실행하지 않습니다.

adapter 등록만으로 연구 설계 적합성이 검증되는 것은 아닙니다. RQ1은 `data_scope`와 target 미접근 여부, RQ3 후보의 재계산 범위(`train`, `training_folds`, `not_used`)를 결과에 기록해야 합니다. RQ2 adapter는 target scope를 Train으로 기록해야 합니다. RQ3 adapter는 feature selection, learned transform 및 DTW template 적합 범위를 stage 결과에 남겨야 하며 runner가 Train/fold-only 기록을 확인합니다. RQ3 cutoff 입력은 전체 시계열 DTW 경로를 자르는 방식으로 만들지 않아야 합니다. 미래 frame을 사용하는 feature는 registry에 표시하고 online/real-time 적격으로 표시할 수 없습니다.

## 조사 결과와 현재 차단

설계 기준은 `origin/kdh`의 `project_design.md`, `project_design_detailed.md`, `team_execution_checklist.md`, `measurement_quality_and_evaluation_plan.md`, `AI_HANDOFF_project_design.md`에서 확인했습니다. remote 조회나 브랜치 checkout 없이 저장소의 기존 remote-tracking ref만 읽었습니다.

- 현재 `data/extracted/picklebot_pose_dataset_compact/clip_manifest.csv`는 성공 영상 100개, COCO-17 NPZ 형식입니다. `pitch_uid`, `game_pk`가 없습니다. 실행기 입력 검증은 가능하지만 연구용 game split은 불가능합니다.
- `data/preprocessed/GerritCole_30fps_v1/tables/manifest.csv`는 기존 완료본이며 `group_key_source=date_proxy`를 기록합니다. 이는 설계의 verified `game_pk` 기준과 다릅니다. 데이터와 결과는 이 실행기가 읽거나 변경하지 않습니다.
- `preprocess/run_pipeline.py`는 구형 처리기이며 우투수만 지원하고 30fps 정제를 고정하며 날짜 기반 그룹이 남아 있습니다. 새 generic preprocessing adapter가 설계 조건을 충족하지 않아 기본 연결을 차단했습니다.
- `analysis/run_analysis.py`는 완료된 Cole 전처리 자료를 받는 탐색/그림 CLI입니다. 현재 checkout의 `analysis/`에는 완료된 RQ1/RQ2 분석기 및 공유 feature bank가 없습니다. 이를 최종 연구 분석으로 포장하지 않습니다.
- RQ3 E0–E8은 별도 실험 산출물로 존재하지만 이 공통 실행기 adapter에 연결하지 않았습니다. 기존 Test fit/predict 재실행을 방지합니다.

## 팀 합의가 필요한 결정

1. `game_pk`가 없는 새 전달본에 대해 팀이 허용할 ID 복구 절차와 증거 형식. 날짜 proxy를 분할 key로 쓰지는 않습니다.
2. 다중 video asset이 한 pitch에 연결되는 경우 primary view를 고르는 규칙 또는 복수 view feature를 결합하는 단위.
3. 각 투수·시즌별 target FPS, 이벤트/QC cutoff와 처리 방식. config 기본값은 FPS를 정하지 않습니다.
4. 새 코호트의 evaluation protocol freeze/selection freeze 기록 형식과 Test 접근 승인 담당자.
5. RQ1/RQ2가 요구하는 공통 feature-bank 산출물 계약과 팀별 adapter 소유자.
6. cohort별 train/validation/test 비율, seed, 게임 수가 적거나 zone class가 한 split에 없는 경우의 처리 원칙. 현재 엔진은 label을 보지 않고 game 단위로 무작위 배정하며, stratification이나 비율을 자동 선택하지 않습니다.
7. 각 투수·시즌 전달본의 원 zone label source와 RQ3의 fixed 13-zone mapping. 이 실행기는 label 값을 분할 뒤에 scope별로 내보낼 뿐 mapping하지 않습니다.

## 검증

기본 unittest는 저장소 루트에서 `python -m unittest discover -s timeseries_pipeline/tests -v`로 실행합니다. schema 오류, NPZ 형상/시간, 좌표·score Inf 거부와 NaN 결측 보존, metadata conflict, game 단위 누수와 provenance, split 전 target 열 비노출, RQ1 label-free/Train-only 후보 범위, RQ2 Train-only 접근, pre-split learned fit/DTW template 차단, RQ3 fit-scope 감사, 실패 단계의 하위 차단, cache hit, 설정 및 held-out target 변경에 대한 선택적 재실행, Test 접근 gate를 확인합니다. 불변성 테스트는 synthetic run 전후 `data/preprocessed/GerritCole_30fps_v1/` 및 전체 `analysis/` 아래의 기존 파일을 SHA-256으로 비교합니다. 미연결 adapter로 실행한 실제 프로젝트 입력은 완료 결과가 아니라 `blocked` 진단 보고서를 생성합니다.
