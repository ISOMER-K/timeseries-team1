# RQ3 modeling pipeline

이 디렉터리는 Gerrit Cole FF 2022–2023 RQ3의 고정된 `game_pk` split을 사용합니다. split manifest를 다시 생성하거나 바꾸지 않습니다. 팀 설계 문서의 13개 Statcast raw zone `1–9, 11–14`를 그대로 보존하고, 모델 입력용 0–12 class index는 별도 `target` 열로 만듭니다.

## 현재 연구 상태

- Train 43 games / 1,040 pitches, validation 10 / 249, test 13 / 333을 그대로 사용합니다.
- RQ2에서 최종 feature allowlist와 cutoff를 넘기기 전까지 S/U/T/Q 실제 연구 run은 차단됩니다. `config.example.yaml`의 설정은 `pending_rq2`, 빈 feature 목록, `null` cutoff로 남아 있습니다.
- RQ3 입력 후보의 dictionary에는 이벤트 경계가 전체 영상에서 retrospective하게 검출되었다고 적혀 있습니다. 본 설정은 연구 설계에 따라 `retrospective_pre_release`입니다. 온라인 예측 결과로 해석하지 않습니다.
- DTW prefix template 후보는 `fit_scope=all_data`로 표시되어 있어 입력 누수 검사에서 거부됩니다. Train-only reference를 별도로 생성하고 승인할 때까지 쓰지 않습니다.
- 로컬 데이터 파일은 현재 확인됩니다. 기본 위치는 `$TIMESERIES_PROJECT_ROOT` 아래의 `features_scalar.csv`, `features_ts.npz`, `labels_context.csv`, `feature_dictionary.csv`, `rq3_inputs/all_data/`입니다.
- `labels_context.csv`에는 split feature table보다 많은 pitch label이 있습니다. Loader는 manifest의 1,622개 `pitch_uid`만 연결하며 label-only 행을 학습 표본처럼 채우지 않습니다.
- `docs/project_design.md`, `docs/project_design_detailed.md`, `docs/team_execution_checklist.md`는 전달된 `kdh` branch에서 확인했습니다. 이 checkout의 `docs/`에는 해당 세 파일이 없습니다.

## 설치 및 입력 확인

저장소 루트에서 실행합니다. 현재 `ts_env`에는 PyArrow/NumPy/Pandas/PyTorch가 있지만 PyYAML/Matplotlib/LightGBM은 없습니다. 아래 설치 명령은 RQ3 설정 파일과 그래프 실행에 필요한 PyYAML/Matplotlib를 추가합니다. Logistic Regression은 scikit-learn 없이 core dependency만으로 동작하도록 NumPy 기반으로 구현했습니다. LightGBM은 선택 설치가 필요합니다.

```bash
export TIMESERIES_WORKSPACE="/Users/changmin/Documents/ChatGPT/TimeSeries"
export TIMESERIES_PROJECT_ROOT="/Users/changmin/Downloads/TimeSeriesProject_v2"

./ts_env/bin/python -m pip install -r modeling/rq3/requirements.txt
./ts_env/bin/python -m modeling.rq3.cli validate --config modeling/rq3/config.example.yaml
```

`validate`는 CSV/NPZ 입력과 manifest의 `pitch_uid`, `video_id`, `game_pk`, raw zone 연결을 확인합니다. 모델을 학습하지 않으며 test 성능을 계산하지 않습니다. Missing file이나 불일치가 있으면 경로와 오류를 출력합니다.

선택 모델 의존성:

```bash
./ts_env/bin/python -m pip install -r modeling/rq3/requirements-lightgbm.txt
./ts_env/bin/python -m pip install -r modeling/rq3/requirements-gru.txt
```

## 개발용 smoke와 단위 테스트

Smoke는 연구 데이터를 읽지 않고 작은 합성 fixture에서 전처리, Frequency Prior, multinomial Logistic Regression, metric schema를 확인합니다. PyTorch가 있으면 CPU GRU도 실행하고, LightGBM이 있으면 작은 CPU fit을 추가합니다. 선택 dependency가 없으면 누락을 요약에 적습니다. 숫자 결과를 연구 결과로 사용하면 안 됩니다.

```bash
./ts_env/bin/python -m modeling.rq3.cli smoke
./ts_env/bin/python -m pytest -q modeling/rq3/tests
```

## 연구 run

Frequency Prior와 context-only baseline은 RQ2의 pose feature/cutoff 결정을 기다리지 않고 validation 기준으로 실행할 수 있습니다. 이 작업에서는 실제 연구 학습을 실행하지 않았습니다.

```bash
./ts_env/bin/python -m modeling.rq3.cli run \
  --config modeling/rq3/config.example.yaml \
  --family frequency_prior --model frequency_prior

./ts_env/bin/python -m modeling.rq3.cli run \
  --config modeling/rq3/config.example.yaml \
  --family context_only --model logistic
```

RQ2 이후에는 `config.example.yaml`을 복사해 local config를 만들고, 팀이 확정한 S/U/T feature 목록·cutoff 및 Q feature/window/interpolation 정의를 입력합니다. 각 feature는 사전 정보로 provenance 검사를 통과해야 합니다. 기본 명령은 train만 fit하고 validation만 평가합니다.

```bash
./ts_env/bin/python -m modeling.rq3.cli run --config modeling/rq3/config.local.yaml --family S --model logistic
./ts_env/bin/python -m modeling.rq3.cli run --config modeling/rq3/config.local.yaml --family S --model lightgbm
./ts_env/bin/python -m modeling.rq3.cli run --config modeling/rq3/config.local.yaml --family U --model logistic
./ts_env/bin/python -m modeling.rq3.cli run --config modeling/rq3/config.local.yaml --family T --model lightgbm
./ts_env/bin/python -m modeling.rq3.cli run --config modeling/rq3/config.local.yaml --family Q --model gru
```

`S/U/T/Q`에는 동일한 train/validation/test manifest와 공통 평가 함수가 적용됩니다. Validation은 model selection/early stopping에 사용할 수 있습니다. Test는 `study_decisions_finalized`와 `model_selection_frozen`을 모두 명시적으로 true로 바꾸기 전에는 실행할 수 없습니다. Cross-validation은 구현하지 않았습니다.

모든 후보와 설정을 고르고 freeze한 뒤에만 local config의 두 test gate를 true로 기록하고, 최종 test 평가를 명시적으로 실행합니다.

```bash
./ts_env/bin/python -m modeling.rq3.cli run \
  --config modeling/rq3/config.local.yaml \
  --family S --model logistic --evaluation-split test
```

이 최종 run에서도 early stopping/model selection에는 validation split만 쓰고 test는 마지막 metric 계산에만 씁니다.

각 실행은 `modeling/rq3/runs/<family>_<model>_<config-and-data-hash>/`에 resolved config, source SHA-256, seed/environment, 모델 artifact, prediction CSV, metrics JSON을 저장합니다. 지표는 Macro F1(고정 13-class macro 평균), Balanced Accuracy(평가 표본에 support가 있는 zone recall 평균), Log Loss, zone별 recall/support, raw-zone 순서의 13×13 confusion matrix입니다.

## Notebook과 시각화

`rq3_modeling_visualization.ipynb`는 fixed split pitch/game counts와 raw zone support를 표와 그래프로 확인하고, 연결된 로컬 feature data를 검사합니다. Validation run은 기본 꺼져 있습니다. 결과 artifact 경로를 지정하면 validation confusion matrix, zone별 recall, 모델별 metric 비교를 그립니다. Test 결과를 자동으로 읽거나 실행하지 않습니다.

```bash
jupyter lab modeling/rq3/rq3_modeling_visualization.ipynb
```

## RQ2 handoff checklist

1. S/U/T 그룹별 최종 feature allowlist와 사용할 `cutoff`를 지정합니다.
2. Q의 feature subset, time axis/window, interpolated value 포함 여부, mask channel 정책을 지정합니다.
3. Ambiguous feature provenance마다 `feature_approvals`에 RQ2 승인 상태, 해당 cutoff, 근거를 기록합니다.
4. Template/DTW 입력이 필요하면 평가 game을 제외한 train-only reference를 새 derived output으로 만들고, provenance를 확인합니다. 기존 all-data template은 거부됩니다.
5. 같은 validation split에서 후보를 고르고 모델/설정을 freeze한 후에만 test gate를 엽니다.

